"""Extract the classical feature cache in immutable manifest row order."""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, cast

import numpy as np
from tqdm import tqdm

from malaria_detection.classical.feature_cache import (
    fingerprint_feature_configuration,
    write_feature_cache,
)
from malaria_detection.classical.features import extract_classical_features
from malaria_detection.config import load_config
from malaria_detection.dataset.manifest import (
    MANIFEST_IDENTITY_FIELDS,
    fingerprint_manifest,
)
from malaria_detection.preprocessing import decode_image, preprocess_classical_image

REQUIRED_EXTRACTION_FIELDS = frozenset(
    {
        *MANIFEST_IDENTITY_FIELDS,
        "is_readable",
        "width",
        "height",
        "partition",
    }
)

ImageReader = Callable[[Path], bytes]
ProgressCallback = Callable[[int, int, str], None]


def _validate_manifest_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Manifest IDs must be non-empty strings")

    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    is_canonical = (
        value == posix_path.as_posix()
        and "\\" not in value
        and ".." not in posix_path.parts
    )
    if posix_path.is_absolute() or windows_path.anchor or not is_canonical:
        raise ValueError(
            "Manifest IDs must be canonical repository-relative POSIX paths"
        )
    return value


def _resolve_image_path(project_root: Path, manifest_id: object) -> tuple[str, Path]:
    canonical_id = _validate_manifest_id(manifest_id)
    relative_path = Path(*PurePosixPath(canonical_id).parts)
    resolved_root = project_root.resolve()
    image_path = (resolved_root / relative_path).resolve()
    if not image_path.is_relative_to(resolved_root):
        raise ValueError(f"Manifest image path escapes the project root: {canonical_id}")
    return canonical_id, image_path


def _filesystem_identity(path: Path) -> tuple[int, int] | None:
    """Return a stable identity for one existing filesystem object."""
    try:
        path_stat = path.stat()
    except FileNotFoundError:
        return None
    return path_stat.st_dev, path_stat.st_ino


def _paths_alias(first_path: Path, second_path: Path) -> bool:
    first_resolved = first_path.resolve()
    second_resolved = second_path.resolve()
    if first_resolved == second_resolved:
        return True

    first_identity = _filesystem_identity(first_resolved)
    return (
        first_identity is not None
        and first_identity == _filesystem_identity(second_resolved)
    )


def _validate_output_paths(
    project_root: Path,
    config_path: Path,
    manifest_path: Path,
    manifest_rows: Sequence[Mapping[str, Any]],
    cache_path: Path,
    metadata_path: Path,
) -> None:
    """Reject cache outputs that resolve or alias any extraction input."""
    protected_inputs = {
        "configuration": config_path,
        "manifest": manifest_path,
    }
    for row in manifest_rows:
        manifest_id, image_path = _resolve_image_path(
            project_root,
            row["relative_path"],
        )
        protected_inputs[f"manifest image {manifest_id}"] = image_path

    for output_name, output_path in {
        "cache": cache_path,
        "metadata": metadata_path,
    }.items():
        for input_name, input_path in protected_inputs.items():
            if _paths_alias(output_path, input_path):
                raise ValueError(
                    f"Feature {output_name} output path must be distinct from "
                    f"the {input_name} input"
                )


def _is_readable_manifest_value(value: object) -> bool:
    return value is True or value == "True"


def _validate_manifest_rows(
    manifest_rows: Sequence[Mapping[str, Any]],
) -> None:
    if not manifest_rows:
        raise ValueError("Feature extraction requires at least one manifest row")

    seen_ids: set[str] = set()
    for row in manifest_rows:
        missing_fields = REQUIRED_EXTRACTION_FIELDS - set(row)
        if missing_fields:
            raise ValueError(
                "Manifest row is missing feature-extraction fields: "
                f"{sorted(missing_fields)}"
            )
        manifest_id = _validate_manifest_id(row["relative_path"])
        if manifest_id in seen_ids:
            raise ValueError("Manifest IDs must be unique")
        seen_ids.add(manifest_id)
        if not _is_readable_manifest_value(row["is_readable"]):
            raise ValueError(f"Manifest image is not readable: {manifest_id}")
        if row["partition"] == "excluded":
            raise ValueError(f"Excluded manifest image cannot be extracted: {manifest_id}")


def load_authenticated_manifest_rows(
    manifest_path: Path,
    expected_manifest_fingerprint: str,
) -> list[dict[str, str]]:
    """Load rows only after authenticating the complete manifest identity."""
    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        fieldnames = frozenset(reader.fieldnames or ())
        missing_columns = REQUIRED_EXTRACTION_FIELDS - fieldnames
        if "manifest_fingerprint" not in fieldnames:
            missing_columns = missing_columns | {"manifest_fingerprint"}
        if missing_columns:
            raise ValueError(
                "Dataset manifest is missing required feature-extraction columns: "
                f"{sorted(missing_columns)}"
            )
        rows = list(reader)

    _validate_manifest_rows(rows)
    declared_fingerprints = {row["manifest_fingerprint"] for row in rows}
    if len(declared_fingerprints) != 1:
        raise ValueError("Dataset manifest contains inconsistent fingerprints")
    declared_fingerprint = next(iter(declared_fingerprints))
    recomputed_fingerprint = fingerprint_manifest(rows)
    if not hmac.compare_digest(recomputed_fingerprint, declared_fingerprint):
        raise ValueError(
            "Dataset manifest identity does not match its declared fingerprint"
        )
    if not hmac.compare_digest(recomputed_fingerprint, expected_manifest_fingerprint):
        raise ValueError(
            "Dataset manifest identity does not match the trusted expected fingerprint"
        )
    return rows


def extract_feature_matrix(
    project_root: Path,
    manifest_rows: Sequence[Mapping[str, Any]],
    shared_config: Mapping[str, object],
    classical_config: Mapping[str, object],
    features_config: Mapping[str, object],
    *,
    image_reader: ImageReader = Path.read_bytes,
    progress_callback: ProgressCallback | None = None,
) -> np.ndarray:
    """Extract one feature row per manifest row without changing row order."""
    _validate_manifest_rows(manifest_rows)
    expected_feature_count = cast(int, features_config["total_values"])
    feature_matrix = np.empty(
        (len(manifest_rows), expected_feature_count),
        dtype=np.float64,
    )

    for row_index, row in enumerate(manifest_rows):
        manifest_id, image_path = _resolve_image_path(
            project_root,
            row["relative_path"],
        )
        image_bytes = image_reader(image_path)
        actual_sha256 = hashlib.sha256(image_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha256, str(row["sha256"])):
            raise ValueError(
                f"Image checksum does not match manifest: {manifest_id}"
            )

        decoded_image = decode_image(image_bytes, shared_config)
        recorded_size = (int(row["width"]), int(row["height"]))
        if decoded_image.size != recorded_size:
            raise ValueError(
                f"Image dimensions do not match manifest: {manifest_id}"
            )
        classical_image = preprocess_classical_image(
            decoded_image,
            shared_config,
            classical_config,
        )
        feature_matrix[row_index] = extract_classical_features(
            classical_image,
            classical_config,
            features_config,
        )

        if progress_callback is not None:
            progress_callback(row_index + 1, len(manifest_rows), manifest_id)

    return np.ascontiguousarray(feature_matrix)


def extract_and_cache_features(
    *,
    project_root: Path,
    config_path: Path,
    manifest_path: Path,
    manifest_rows: Sequence[Mapping[str, Any]],
    cache_path: Path,
    metadata_path: Path,
    shared_config: Mapping[str, object],
    classical_config: Mapping[str, object],
    features_config: Mapping[str, object],
    image_reader: ImageReader = Path.read_bytes,
    progress_callback: ProgressCallback | None = None,
    created_at_utc: str | None = None,
) -> dict[str, object]:
    """Extract rows, then atomically persist the fingerprint-keyed cache pair."""
    _validate_output_paths(
        project_root,
        config_path,
        manifest_path,
        manifest_rows,
        cache_path,
        metadata_path,
    )
    feature_matrix = extract_feature_matrix(
        project_root,
        manifest_rows,
        shared_config,
        classical_config,
        features_config,
        image_reader=image_reader,
        progress_callback=progress_callback,
    )
    feature_fingerprint = fingerprint_feature_configuration(
        shared_config,
        classical_config,
        features_config,
    )
    cache_config = cast(Mapping[str, object], features_config["cache"])
    return write_feature_cache(
        cache_path,
        metadata_path,
        feature_matrix,
        manifest_rows,
        feature_fingerprint=feature_fingerprint,
        expected_feature_count=cast(int, features_config["total_values"]),
        feature_schema_version=cast(int, features_config["schema_version"]),
        compressed=cast(bool, cache_config["compressed"]),
        created_at_utc=created_at_utc,
    )


def _resolve_project_path(project_root: Path, path: Path) -> Path:
    if path.is_absolute():
        return path
    return project_root / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract the deterministic classical feature cache."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache-output", type=Path)
    parser.add_argument("--metadata-output", type=Path)
    parser.add_argument("--expected-manifest-fingerprint", required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    config_path = _resolve_project_path(project_root, args.config)
    config = load_config(config_path)
    paths_config = cast(Mapping[str, object], config["paths"])
    manifest_path = _resolve_project_path(
        project_root,
        args.manifest or Path(cast(str, paths_config["manifest_path"])),
    )
    cache_path = _resolve_project_path(
        project_root,
        args.cache_output or Path(cast(str, paths_config["feature_cache_path"])),
    )
    metadata_path = _resolve_project_path(
        project_root,
        args.metadata_output
        or Path(cast(str, paths_config["feature_metadata_path"])),
    )
    rows = load_authenticated_manifest_rows(
        manifest_path,
        args.expected_manifest_fingerprint,
    )
    image_config = cast(Mapping[str, object], config["image_preprocessing"])
    features_config = cast(Mapping[str, object], config["features"])

    with tqdm(total=len(rows), unit="image", desc="Extracting features") as progress:

        def report_progress(completed: int, _total: int, record_id: str) -> None:
            progress.update(completed - progress.n)
            progress.set_postfix_str(Path(record_id).name, refresh=False)

        metadata = extract_and_cache_features(
            project_root=project_root,
            config_path=config_path,
            manifest_path=manifest_path,
            manifest_rows=rows,
            cache_path=cache_path,
            metadata_path=metadata_path,
            shared_config=cast(Mapping[str, object], image_config["shared"]),
            classical_config=cast(Mapping[str, object], image_config["classical"]),
            features_config=features_config,
            progress_callback=report_progress,
        )

    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
