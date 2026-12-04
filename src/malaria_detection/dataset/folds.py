"""Create and persist leakage-safe folds for classical model selection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sklearn.model_selection import StratifiedGroupKFold

from malaria_detection.config import load_config
from malaria_detection.dataset.manifest import (
    assert_partition_disjointness,
    fingerprint_manifest,
    fingerprint_split_assignments,
)

ManifestRow = Mapping[str, Any]
Config = Mapping[str, Any]

SUPPORTED_FOLD_ASSIGNMENT_SCHEMA_VERSION = 1
FOLD_ASSIGNMENT_FIELDS = (
    "relative_path",
    "label",
    "canonical_patient_id",
    "sha256",
    "leakage_group_id",
    "fold",
)
FOLD_ASSIGNMENT_METADATA_KEYS = frozenset(
    {
        "schema_version",
        "manifest_fingerprint",
        "split_fingerprint",
        "cross_validation_fingerprint",
        "content_fingerprint",
        "record_count",
        "fold_count",
        "fold_record_counts",
        "created_at_utc",
    }
)
REQUIRED_MANIFEST_FIELDS = frozenset(
    {
        "relative_path",
        "label",
        "canonical_patient_id",
        "sha256",
        "leakage_group_id",
        "partition",
        "manifest_fingerprint",
        "split_fingerprint",
    }
)
CV_IDENTITY_KEYS = (
    "data_scope",
    "strategy",
    "group_key",
    "folds",
    "shuffle",
    "random_seed",
)


@dataclass(frozen=True)
class FoldAssignments:
    """Validated row-to-fold assignments and their persisted metadata."""

    assignments: dict[str, int]
    metadata: dict[str, object]


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Fingerprint material must be JSON-compatible") from error


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _validate_sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256 fingerprint")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{name} must be a hexadecimal SHA-256 fingerprint") from error
    return value.lower()


def _cross_validation_identity(config: Config) -> dict[str, object]:
    missing_keys = set(CV_IDENTITY_KEYS) - set(config)
    if missing_keys:
        raise ValueError(
            "Cross-validation configuration is missing fold identity fields: "
            f"{sorted(missing_keys)}"
        )

    identity = {key: config[key] for key in CV_IDENTITY_KEYS}
    expected = {
        "data_scope": "training_partition",
        "strategy": "StratifiedGroupKFold",
        "group_key": "leakage_group_id",
        "folds": 5,
        "shuffle": True,
        "random_seed": 42,
    }
    if identity != expected:
        raise ValueError("Cross-validation configuration does not match the locked folds")
    return identity


def _validate_output_paths(assignments_path: Path, metadata_path: Path) -> None:
    resolved_assignments_path = assignments_path.resolve()
    resolved_metadata_path = metadata_path.resolve()
    paths_collide = (
        resolved_assignments_path == resolved_metadata_path
        or resolved_assignments_path in resolved_metadata_path.parents
        or resolved_metadata_path in resolved_assignments_path.parents
    )
    if not paths_collide and assignments_path.exists() and metadata_path.exists():
        paths_collide = assignments_path.samefile(metadata_path)
    if paths_collide:
        raise ValueError(
            "Fold assignments and metadata paths must be distinct and non-nested"
        )


def _validate_manifest_provenance(
    rows: Sequence[ManifestRow],
    expected_manifest_fingerprint: str,
    expected_split_fingerprint: str,
) -> tuple[str, str]:
    if not rows:
        raise ValueError("Fold assignment requires a non-empty dataset manifest")
    for row in rows:
        missing_fields = REQUIRED_MANIFEST_FIELDS - set(row)
        if missing_fields:
            raise ValueError(
                "Manifest row is missing fold-assignment fields: "
                f"{sorted(missing_fields)}"
            )

    expected_manifest_fingerprint = _validate_sha256(
        expected_manifest_fingerprint,
        "Expected manifest fingerprint",
    )
    expected_split_fingerprint = _validate_sha256(
        expected_split_fingerprint,
        "Expected split fingerprint",
    )
    actual_manifest_fingerprint = fingerprint_manifest(rows)
    declared_manifest_fingerprints = {
        str(row["manifest_fingerprint"]) for row in rows
    }
    if declared_manifest_fingerprints != {actual_manifest_fingerprint}:
        raise ValueError("Manifest rows do not share their recomputed fingerprint")
    if not hmac.compare_digest(
        actual_manifest_fingerprint,
        expected_manifest_fingerprint,
    ):
        raise ValueError("Manifest identity does not match the trusted fingerprint")

    split_assignments = {
        Path(str(row["relative_path"])): str(row["partition"])
        for row in rows
        if row["partition"] != "excluded"
    }
    actual_split_fingerprint = fingerprint_split_assignments(split_assignments)
    declared_split_fingerprints = {str(row["split_fingerprint"]) for row in rows}
    if declared_split_fingerprints != {actual_split_fingerprint}:
        raise ValueError("Manifest rows do not share their recomputed split fingerprint")
    if not hmac.compare_digest(
        actual_split_fingerprint,
        expected_split_fingerprint,
    ):
        raise ValueError("Manifest split does not match the trusted fingerprint")

    assert_partition_disjointness(rows)
    return actual_manifest_fingerprint, actual_split_fingerprint


def build_training_fold_assignments(
    rows: Sequence[ManifestRow],
    cross_validation_config: Config,
) -> dict[str, int]:
    """Assign every training manifest row to one locked grouped-CV fold."""
    cv_identity = _cross_validation_identity(cross_validation_config)
    folds = int(cv_identity["folds"])
    training_rows = [row for row in rows if row.get("partition") == "train"]
    if not training_rows:
        raise ValueError("Dataset manifest contains no training-partition rows")

    record_ids = [str(row["relative_path"]) for row in training_rows]
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("Training rows contain duplicate relative paths")

    labels = [int(row["label"]) for row in training_rows]
    if set(labels) != {0, 1}:
        raise ValueError("Training rows must contain both binary labels 0 and 1")
    groups = [str(row["leakage_group_id"]) for row in training_rows]
    distinct_group_count = len(set(groups))
    if distinct_group_count < folds:
        raise ValueError(
            "Training rows must contain at least "
            f"{folds} distinct leakage groups; found {distinct_group_count}"
        )

    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=42,
    )
    assignments: dict[str, int] = {}
    for fold_index, (_, validation_indices) in enumerate(
        splitter.split(record_ids, labels, groups)
    ):
        for row_index in validation_indices:
            assignments[record_ids[row_index]] = fold_index

    _validate_assignments(training_rows, assignments, folds)
    return assignments


def _validate_assignments(
    training_rows: Sequence[ManifestRow],
    assignments: Mapping[str, int],
    fold_count: int,
) -> None:
    record_ids = [str(row["relative_path"]) for row in training_rows]
    if set(assignments) != set(record_ids) or len(assignments) != len(record_ids):
        raise ValueError("Fold assignments must cover every training row exactly once")
    if set(assignments.values()) != set(range(fold_count)):
        raise ValueError("Fold assignment did not produce every configured fold")

    for identity_field in ("canonical_patient_id", "sha256", "leakage_group_id"):
        if any(identity_field not in row for row in training_rows):
            if identity_field == "leakage_group_id":
                raise ValueError("Training rows are missing leakage-group identities")
            continue
        folds_by_identity: dict[str, set[int]] = defaultdict(set)
        for row in training_rows:
            folds_by_identity[str(row[identity_field])].add(
                assignments[str(row["relative_path"])]
            )
        crossing_identities = [
            identity
            for identity, assigned_folds in folds_by_identity.items()
            if len(assigned_folds) > 1
        ]
        if crossing_identities:
            raise ValueError(
                f"Fold boundary crossed by {identity_field}: "
                f"{crossing_identities[0]!r}"
            )

    labels_by_fold: dict[int, set[int]] = defaultdict(set)
    for row in training_rows:
        labels_by_fold[assignments[str(row["relative_path"])]].add(
            int(row["label"])
        )
    invalid_folds = [
        fold for fold in range(fold_count) if labels_by_fold[fold] != {0, 1}
    ]
    if invalid_folds:
        raise ValueError(
            "Every validation fold must contain both binary labels; invalid fold "
            f"{invalid_folds[0]}"
        )


def _assignment_records(
    rows: Sequence[ManifestRow],
    assignments: Mapping[str, int],
) -> list[dict[str, object]]:
    return [
        {
            "relative_path": str(row["relative_path"]),
            "label": int(row["label"]),
            "canonical_patient_id": str(row["canonical_patient_id"]),
            "sha256": str(row["sha256"]),
            "leakage_group_id": str(row["leakage_group_id"]),
            "fold": assignments[str(row["relative_path"])],
        }
        for row in rows
        if row["partition"] == "train"
    ]


def write_fold_artifacts(
    assignments_path: Path,
    metadata_path: Path,
    manifest_rows: Sequence[ManifestRow],
    cross_validation_config: Config,
    *,
    expected_manifest_fingerprint: str,
    expected_split_fingerprint: str,
    created_at_utc: str | None = None,
) -> dict[str, object]:
    """Atomically persist one manifest-bound shared fold assignment pair."""
    _validate_output_paths(assignments_path, metadata_path)
    if assignments_path.exists() != metadata_path.exists():
        raise ValueError("Fold assignments and metadata must both exist or both be absent")

    manifest_fingerprint, split_fingerprint = _validate_manifest_provenance(
        manifest_rows,
        expected_manifest_fingerprint,
        expected_split_fingerprint,
    )
    cv_identity = _cross_validation_identity(cross_validation_config)
    assignments = build_training_fold_assignments(
        manifest_rows,
        cross_validation_config,
    )
    records = _assignment_records(manifest_rows, assignments)
    fold_record_counts = {
        str(fold): sum(record["fold"] == fold for record in records)
        for fold in range(int(cv_identity["folds"]))
    }
    if created_at_utc is None:
        created_at_utc = datetime.now(UTC).isoformat()
    elif not isinstance(created_at_utc, str) or not created_at_utc:
        raise ValueError("Fold-assignment creation time must be a non-empty string")

    metadata: dict[str, object] = {
        "schema_version": SUPPORTED_FOLD_ASSIGNMENT_SCHEMA_VERSION,
        "manifest_fingerprint": manifest_fingerprint,
        "split_fingerprint": split_fingerprint,
        "cross_validation_fingerprint": _sha256_json(cv_identity),
        "content_fingerprint": _sha256_json(records),
        "record_count": len(records),
        "fold_count": int(cv_identity["folds"]),
        "fold_record_counts": fold_record_counts,
        "created_at_utc": created_at_utc,
    }

    if assignments_path.exists():
        existing = load_fold_artifacts(
            assignments_path,
            metadata_path,
            expected_manifest_rows=manifest_rows,
            cross_validation_config=cross_validation_config,
            expected_manifest_fingerprint=manifest_fingerprint,
            expected_split_fingerprint=split_fingerprint,
        )
        if existing.assignments != assignments:
            raise ValueError("Refusing to replace a different sealed fold assignment")

    assignments_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    assignments_temporary_path: Path | None = None
    metadata_temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=assignments_path.parent,
            prefix=f".{assignments_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as assignments_file:
            assignments_temporary_path = Path(assignments_file.name)
            writer = csv.DictWriter(
                assignments_file,
                fieldnames=FOLD_ASSIGNMENT_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(records)

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=metadata_path.parent,
            prefix=f".{metadata_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as metadata_file:
            metadata_temporary_path = Path(metadata_file.name)
            metadata_file.write(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

        assignments_temporary_path.replace(assignments_path)
        metadata_temporary_path.replace(metadata_path)
    finally:
        for temporary_path in (
            assignments_temporary_path,
            metadata_temporary_path,
        ):
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    return metadata


def load_fold_artifacts(
    assignments_path: Path,
    metadata_path: Path,
    *,
    expected_manifest_rows: Sequence[ManifestRow],
    cross_validation_config: Config,
    expected_manifest_fingerprint: str,
    expected_split_fingerprint: str,
) -> FoldAssignments:
    """Load shared folds only when source, configuration, and content agree."""
    _validate_output_paths(assignments_path, metadata_path)
    if assignments_path.exists() != metadata_path.exists():
        raise ValueError("Fold assignments and metadata must both exist")
    if not assignments_path.exists():
        raise FileNotFoundError("Fold assignments and metadata do not exist")

    manifest_fingerprint, split_fingerprint = _validate_manifest_provenance(
        expected_manifest_rows,
        expected_manifest_fingerprint,
        expected_split_fingerprint,
    )
    cv_identity = _cross_validation_identity(cross_validation_config)

    metadata_object = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata_object, dict):
        raise TypeError("Fold-assignment metadata must be a JSON object")
    metadata: dict[str, object] = metadata_object
    if set(metadata) != FOLD_ASSIGNMENT_METADATA_KEYS:
        raise ValueError("Fold-assignment metadata keys are incompatible")
    if metadata["schema_version"] != SUPPORTED_FOLD_ASSIGNMENT_SCHEMA_VERSION:
        raise ValueError("Fold-assignment schema version is not supported")
    for key, actual, expected in (
        ("manifest", metadata["manifest_fingerprint"], manifest_fingerprint),
        ("split", metadata["split_fingerprint"], split_fingerprint),
        (
            "cross-validation",
            metadata["cross_validation_fingerprint"],
            _sha256_json(cv_identity),
        ),
    ):
        actual_fingerprint = _validate_sha256(actual, f"Stored {key} fingerprint")
        if not hmac.compare_digest(actual_fingerprint, expected):
            raise ValueError(f"Fold assignments are stale for the expected {key}")

    with assignments_path.open(newline="", encoding="utf-8") as assignments_file:
        reader = csv.DictReader(assignments_file)
        if tuple(reader.fieldnames or ()) != FOLD_ASSIGNMENT_FIELDS:
            raise ValueError("Fold-assignment CSV columns are incompatible")
        raw_records = list(reader)

    records: list[dict[str, object]] = []
    try:
        for record in raw_records:
            records.append(
                {
                    "relative_path": record["relative_path"],
                    "label": int(record["label"]),
                    "canonical_patient_id": record["canonical_patient_id"],
                    "sha256": record["sha256"],
                    "leakage_group_id": record["leakage_group_id"],
                    "fold": int(record["fold"]),
                }
            )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Fold-assignment CSV contains invalid values") from error

    expected_training_rows = [
        row for row in expected_manifest_rows if row["partition"] == "train"
    ]
    assignments = {
        str(record["relative_path"]): int(record["fold"]) for record in records
    }
    if len(assignments) != len(records):
        raise ValueError("Fold-assignment CSV contains duplicate relative paths")
    _validate_assignments(
        expected_training_rows,
        assignments,
        int(cv_identity["folds"]),
    )
    expected_identity_records = _assignment_records(
        expected_manifest_rows,
        assignments,
    )
    if records != expected_identity_records:
        raise ValueError("Fold-assignment rows do not match the expected manifest order")

    if metadata["record_count"] != len(records):
        raise ValueError("Fold-assignment record count does not match metadata")
    if metadata["fold_count"] != int(cv_identity["folds"]):
        raise ValueError("Fold-assignment fold count does not match configuration")
    expected_fold_record_counts = {
        str(fold): sum(record["fold"] == fold for record in records)
        for fold in range(int(cv_identity["folds"]))
    }
    if metadata["fold_record_counts"] != expected_fold_record_counts:
        raise ValueError("Fold record counts do not match metadata")
    stored_content_fingerprint = _validate_sha256(
        metadata["content_fingerprint"],
        "Stored fold content fingerprint",
    )
    if not hmac.compare_digest(stored_content_fingerprint, _sha256_json(records)):
        raise ValueError("Fold-assignment contents do not match their metadata")

    return FoldAssignments(assignments=assignments, metadata=metadata)


def generate_fold_artifacts(
    project_root: Path,
    config_path: Path,
) -> FoldAssignments:
    """Generate and reload the configured fold pair from the sealed manifest."""
    resolved_root = project_root.resolve()
    config = load_config(config_path)
    paths_config = config["paths"]
    manifest_path = resolved_root / str(paths_config["manifest_path"])
    manifest_metadata_path = manifest_path.with_suffix(".json")
    assignments_path = resolved_root / str(paths_config["fold_assignments_path"])
    fold_metadata_path = resolved_root / str(paths_config["fold_metadata_path"])

    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        manifest_rows = list(csv.DictReader(manifest_file))
    manifest_metadata_object = json.loads(
        manifest_metadata_path.read_text(encoding="utf-8")
    )
    if not isinstance(manifest_metadata_object, dict):
        raise TypeError("Manifest metadata must be a JSON object")
    expected_manifest_fingerprint = _validate_sha256(
        manifest_metadata_object.get("manifest_fingerprint"),
        "Manifest metadata fingerprint",
    )
    expected_split_fingerprint = _validate_sha256(
        manifest_metadata_object.get("split_fingerprint"),
        "Manifest metadata split fingerprint",
    )

    write_fold_artifacts(
        assignments_path,
        fold_metadata_path,
        manifest_rows,
        config["cross_validation"],
        expected_manifest_fingerprint=expected_manifest_fingerprint,
        expected_split_fingerprint=expected_split_fingerprint,
    )
    return load_fold_artifacts(
        assignments_path,
        fold_metadata_path,
        expected_manifest_rows=manifest_rows,
        cross_validation_config=config["cross_validation"],
        expected_manifest_fingerprint=expected_manifest_fingerprint,
        expected_split_fingerprint=expected_split_fingerprint,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the locked training-only grouped fold assignment."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pipeline.json"),
    )
    args = parser.parse_args()
    result = generate_fold_artifacts(args.project_root, args.config)
    print(
        json.dumps(
            {
                "record_count": result.metadata["record_count"],
                "fold_count": result.metadata["fold_count"],
                "fold_record_counts": result.metadata["fold_record_counts"],
                "content_fingerprint": result.metadata["content_fingerprint"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
