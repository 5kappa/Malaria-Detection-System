"""Audit the shared foreground mask using training-partition images only."""

import argparse
import csv
import hashlib
import hmac
import json
import platform
from collections import Counter
from collections.abc import Callable, Mapping
from importlib import metadata
from pathlib import Path
from typing import cast

import numpy as np

import malaria_detection
from malaria_detection.config import EXPECTED_CLASS_MAPPING, load_config
from malaria_detection.dataset.manifest import (
    fingerprint_manifest,
    fingerprint_split_assignments,
)
from malaria_detection.preprocessing import (
    create_foreground_mask,
    decode_image,
    preprocess_classical_image,
)

AUDIT_PARTITION = "train"
AUDIT_SCHEMA_VERSION = 4
REQUIRED_MANIFEST_COLUMNS = frozenset(
    {
        "relative_path",
        "class_name",
        "label",
        "canonical_patient_id",
        "sha256",
        "leakage_group_id",
        "width",
        "height",
        "partition",
        "manifest_fingerprint",
        "split_fingerprint",
    }
)

ImageReader = Callable[[Path], bytes]


def _sha256_raw_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_lf_normalized_text_file(path: Path) -> str:
    normalized_text = (
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def _summarize_rows(
    rows: list[tuple[str, str, float, float, bool]],
) -> dict[str, object]:
    coverage = np.asarray([row[2] for row in rows], dtype=np.float64)
    geometric_fraction = np.asarray([row[3] for row in rows], dtype=np.float64)
    coverage_delta = coverage - geometric_fraction

    def distribution(values: np.ndarray) -> dict[str, float]:
        return {
            "min": float(values.min()),
            "p01": float(np.quantile(values, 0.01)),
            "median": float(np.median(values)),
            "p99": float(np.quantile(values, 0.99)),
            "max": float(values.max()),
            "mean": float(values.mean()),
        }

    return {
        "images": len(rows),
        "patients": len({row[1] for row in rows}),
        "empty_masks": sum(not row[4] for row in rows),
        "coverage": distribution(coverage),
        "coverage_minus_geometric_fraction": distribution(coverage_delta),
    }


def audit_foreground_masks(
    manifest_path: Path,
    project_root: Path,
    shared_config: Mapping[str, object],
    classical_config: Mapping[str, object],
    expected_manifest_fingerprint: str,
    expected_split_fingerprint: str,
    *,
    image_reader: ImageReader = Path.read_bytes,
) -> dict[str, object]:
    """Return aggregate mask evidence without opening non-training images."""
    resolved_root = project_root.resolve()
    partition_row_counts: Counter[str] = Counter()
    image_reads_by_partition: Counter[str] = Counter()
    manifest_fingerprints: set[str] = set()
    split_fingerprints: set[str] = set()
    opened_relative_paths: list[str] = []
    records: list[tuple[str, str, float, float, bool]] = []

    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        fieldnames = frozenset(reader.fieldnames or ())
        missing_columns = REQUIRED_MANIFEST_COLUMNS - fieldnames
        if missing_columns:
            raise ValueError(
                "Dataset manifest is missing required foreground-audit columns: "
                f"{sorted(missing_columns)}"
            )

        rows = list(reader)

    for row in rows:
        partition = row["partition"]
        partition_row_counts[partition] += 1
        manifest_fingerprints.add(row["manifest_fingerprint"])
        split_fingerprints.add(row["split_fingerprint"])

    if len(manifest_fingerprints) != 1:
        raise ValueError("Dataset manifest contains inconsistent manifest fingerprints")
    if len(split_fingerprints) != 1:
        raise ValueError("Dataset manifest contains inconsistent split fingerprints")

    declared_manifest_fingerprint = next(iter(manifest_fingerprints))
    recomputed_manifest_fingerprint = fingerprint_manifest(rows)
    if recomputed_manifest_fingerprint != declared_manifest_fingerprint:
        raise ValueError(
            "Dataset manifest identity does not match its declared manifest fingerprint"
        )
    if not hmac.compare_digest(
        recomputed_manifest_fingerprint,
        expected_manifest_fingerprint,
    ):
        raise ValueError(
            "Dataset manifest identity does not match the trusted expected fingerprint"
        )

    relative_paths = [Path(row["relative_path"]) for row in rows]
    if len(set(relative_paths)) != len(relative_paths):
        raise ValueError("Dataset manifest contains duplicate relative paths")
    split_assignments = {
        Path(row["relative_path"]): row["partition"]
        for row in rows
        if row["partition"] != "excluded"
    }
    declared_split_fingerprint = next(iter(split_fingerprints))
    recomputed_split_fingerprint = fingerprint_split_assignments(split_assignments)
    if recomputed_split_fingerprint != declared_split_fingerprint:
        raise ValueError(
            "Dataset manifest assignments do not match the declared split fingerprint"
        )
    if not hmac.compare_digest(
        recomputed_split_fingerprint,
        expected_split_fingerprint,
    ):
        raise ValueError(
            "Dataset manifest split does not match the trusted expected fingerprint"
        )

    class_names_by_label = {
        label: class_name for class_name, label in EXPECTED_CLASS_MAPPING.items()
    }
    authenticated_class_names: dict[str, str] = {}
    for row in rows:
        relative_path = row["relative_path"]
        label = int(row["label"])
        try:
            authenticated_class_name = class_names_by_label[label]
        except KeyError as error:
            raise ValueError(
                f"Dataset manifest has an unsupported label for {relative_path}: {label}"
            ) from error
        if row["class_name"] != authenticated_class_name:
            raise ValueError(
                "Dataset manifest class name does not match its authenticated label: "
                f"{relative_path}"
            )
        authenticated_class_names[relative_path] = authenticated_class_name

    for row in rows:
        partition = row["partition"]

        if partition != AUDIT_PARTITION:
            continue

        relative_path = Path(row["relative_path"])
        image_path = (resolved_root / relative_path).resolve()
        if not image_path.is_relative_to(resolved_root):
            raise ValueError(
                f"Manifest image path escapes the project root: {relative_path}"
            )

        image_bytes = image_reader(image_path)
        image_reads_by_partition[partition] += 1
        actual_sha256 = hashlib.sha256(image_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha256, row["sha256"]):
            raise ValueError(
                f"Training image checksum does not match manifest: {relative_path}"
            )
        decoded_image = decode_image(image_bytes, shared_config)
        recorded_size = (int(row["width"]), int(row["height"]))
        if decoded_image.size != recorded_size:
            raise ValueError(
                "Training image dimensions do not match manifest: "
                f"{relative_path}"
            )
        opened_relative_paths.append(relative_path.as_posix())
        classical_image = preprocess_classical_image(
            decoded_image,
            shared_config,
            classical_config,
        )
        foreground_mask = create_foreground_mask(
            classical_image,
            classical_config,
        )
        width, height = decoded_image.size
        geometric_fraction = (width * height) / (max(width, height) ** 2)
        records.append(
            (
                authenticated_class_names[row["relative_path"]],
                row["canonical_patient_id"],
                float(foreground_mask.mean()),
                geometric_fraction,
                bool(foreground_mask.any()),
            )
        )

    if not records:
        raise ValueError("Dataset manifest contains no training-partition images")

    all_partitions = sorted(partition_row_counts)
    opened_path_fingerprint = hashlib.sha256(
        "\n".join(sorted(opened_relative_paths)).encode("utf-8")
    ).hexdigest()

    return {
        "partition": AUDIT_PARTITION,
        "partition_row_counts": dict(sorted(partition_row_counts.items())),
        "image_reads_by_partition": {
            partition: image_reads_by_partition[partition]
            for partition in all_partitions
        },
        "opened_relative_paths_sha256": opened_path_fingerprint,
        "manifest_fingerprint": declared_manifest_fingerprint,
        "expected_manifest_fingerprint": expected_manifest_fingerprint,
        "split_fingerprint": declared_split_fingerprint,
        "expected_split_fingerprint": expected_split_fingerprint,
        "manifest_fingerprint_recomputed": True,
        "split_fingerprint_recomputed": True,
        "training_image_sha256_verified": True,
        "training_image_dimensions_verified": True,
        "class_names_authenticated_by_label": True,
        "overall": _summarize_rows(records),
        "by_class": {
            class_name: _summarize_rows(
                [row for row in records if row[0] == class_name]
            )
            for class_name in sorted({row[0] for row in records})
        },
    }


def build_foreground_mask_audit_report(
    project_root: Path,
    config_path: Path,
    manifest_path: Path,
    output_path: Path,
    audit_revision: str,
    mask_implementation_revision: str,
    expected_manifest_fingerprint: str,
    expected_split_fingerprint: str,
) -> dict[str, object]:
    """Build the complete reproducible foreground-mask audit report."""
    if not audit_revision.strip():
        raise ValueError("Audit revision must not be empty")
    if not mask_implementation_revision.strip():
        raise ValueError("Mask implementation revision must not be empty")

    config = load_config(config_path)
    image_config = cast(Mapping[str, object], config["image_preprocessing"])
    shared_config = cast(Mapping[str, object], image_config["shared"])
    classical_config = cast(Mapping[str, object], image_config["classical"])
    audit = audit_foreground_masks(
        manifest_path,
        project_root,
        shared_config,
        classical_config,
        expected_manifest_fingerprint,
        expected_split_fingerprint,
    )
    driver_path = Path(__file__).resolve()
    preprocessing_path = Path(malaria_detection.__file__).resolve().with_name("preprocessing.py")

    audit.update(
        {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "mask_rule": (
                "foreground iff any RGB channel differs from configured "
                "padding_color [0, 0, 0]"
            ),
            "provenance": {
                "audit_revision": audit_revision,
                "mask_implementation_revision": mask_implementation_revision,
                "audit_driver": str(driver_path.relative_to(project_root.resolve())),
                "audit_driver_lf_normalized_sha256": (
                    _sha256_lf_normalized_text_file(driver_path)
                ),
                "preprocessing_source": str(
                    preprocessing_path.relative_to(project_root.resolve())
                ),
                "preprocessing_lf_normalized_sha256": (
                    _sha256_lf_normalized_text_file(preprocessing_path)
                ),
                "config_path": str(config_path.relative_to(project_root)),
                "config_lf_normalized_sha256": (
                    _sha256_lf_normalized_text_file(config_path)
                ),
                "manifest_path": str(manifest_path.relative_to(project_root)),
                "manifest_raw_sha256": _sha256_raw_file(manifest_path),
                "output_path": str(output_path.relative_to(project_root)),
                "command": (
                    "$env:PYTHONPATH = \"$PWD\\src\"; python -m "
                    "malaria_detection.reporting.foreground_mask_audit --project-root . "
                    "--config configs/pipeline.json --manifest "
                    "data/interim/dataset_manifest.csv --output "
                    "reports/foreground_mask_audit.json --source-revision "
                    f"{audit_revision} --mask-implementation-revision "
                    f"{mask_implementation_revision} --expected-manifest-fingerprint "
                    f"{expected_manifest_fingerprint} --expected-split-fingerprint "
                    f"{expected_split_fingerprint}"
                ),
            },
            "environment": {
                "python": platform.python_version(),
                "numpy": metadata.version("numpy"),
                "Pillow": metadata.version("Pillow"),
            },
        }
    )
    return audit


def write_foreground_mask_audit(
    report: Mapping[str, object],
    output_path: Path,
) -> None:
    """Write a deterministic, human-readable JSON audit artifact."""
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(report, output_file, indent=2, sort_keys=True)
        output_file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit the shared foreground mask on training images only.",
    )
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-revision", required=True, dest="audit_revision")
    parser.add_argument("--mask-implementation-revision", required=True)
    parser.add_argument("--expected-manifest-fingerprint", required=True)
    parser.add_argument("--expected-split-fingerprint", required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    config_path = (project_root / args.config).resolve()
    manifest_path = (project_root / args.manifest).resolve()
    output_path = (project_root / args.output).resolve()
    report = build_foreground_mask_audit_report(
        project_root,
        config_path,
        manifest_path,
        output_path,
        args.audit_revision,
        args.mask_implementation_revision,
        args.expected_manifest_fingerprint,
        args.expected_split_fingerprint,
    )
    write_foreground_mask_audit(report, output_path)


if __name__ == "__main__":
    main()
