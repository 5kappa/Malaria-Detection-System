"""Fingerprint and persist classical feature matrices without dataset access."""

from __future__ import annotations

import hashlib
import hmac
import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from malaria_detection.config import (
    SUPPORTED_FEATURE_CACHE_SCHEMA_VERSION,
    SUPPORTED_FEATURE_SCHEMA_VERSION,
)
from malaria_detection.dataset.manifest import fingerprint_manifest

FEATURE_DEFINITION_KEYS = (
    "schema_version",
    "total_values",
    "order",
    "validate_finite_values",
    "hog",
    "lbp_histogram",
    "hsv_histogram",
)
FEATURE_CACHE_ARRAY_KEYS = frozenset({"features", "labels", "manifest_ids"})
FEATURE_CACHE_METADATA_KEYS = frozenset(
    {
        "cache_schema_version",
        "feature_schema_version",
        "feature_fingerprint",
        "source_fingerprint",
        "cache_key",
        "content_fingerprint",
        "record_count",
        "feature_count",
        "created_at_utc",
    }
)


@dataclass(frozen=True)
class FeatureCache:
    """Validated in-memory view of one classical feature cache."""

    features: np.ndarray
    labels: np.ndarray
    manifest_ids: tuple[str, ...]
    metadata: dict[str, object]


def _canonical_json(value: object) -> str:
    """Serialize JSON-compatible identity material deterministically."""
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


def fingerprint_feature_configuration(
    shared_config: Mapping[str, object],
    classical_config: Mapping[str, object],
    features_config: Mapping[str, object],
) -> str:
    """Fingerprint every preprocessing and extraction setting affecting values."""
    missing_keys = set(FEATURE_DEFINITION_KEYS) - set(features_config)
    if missing_keys:
        raise ValueError(
            "Feature configuration is missing fingerprint fields: "
            f"{sorted(missing_keys)}"
        )

    fingerprint_material = {
        "image_preprocessing": {
            "shared": dict(shared_config),
            "classical": dict(classical_config),
        },
        "features": {
            key: features_config[key] for key in FEATURE_DEFINITION_KEYS
        },
    }
    return _sha256_json(fingerprint_material)


def fingerprint_feature_source(
    manifest_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Reuse the immutable manifest identity as the feature source identity."""
    return fingerprint_manifest(manifest_rows)


def build_feature_cache_key(
    feature_fingerprint: str,
    source_fingerprint: str,
) -> str:
    """Return the cache identity derived from feature and immutable source state."""
    feature_fingerprint = _validate_sha256(
        feature_fingerprint,
        "Feature fingerprint",
    )
    source_fingerprint = _validate_sha256(
        source_fingerprint,
        "Source fingerprint",
    )
    return _sha256_json(
        {
            "feature_fingerprint": feature_fingerprint,
            "source_fingerprint": source_fingerprint,
        }
    )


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


def _manifest_row_mapping(
    manifest_rows: Sequence[Mapping[str, Any]],
) -> tuple[tuple[str, ...], np.ndarray]:
    manifest_ids: list[str] = []
    labels: list[int] = []
    for row in manifest_rows:
        missing_fields = {"relative_path", "label"} - set(row)
        if missing_fields:
            raise ValueError(
                "Manifest row is missing cache fields: "
                f"{sorted(missing_fields)}"
            )
        manifest_ids.append(_validate_manifest_id(row["relative_path"]))
        label = row["label"]
        if isinstance(label, bool):
            raise TypeError("Manifest labels must be integers 0 or 1")
        if isinstance(label, int):
            if label not in {0, 1}:
                raise ValueError("Manifest labels must be 0 or 1")
            labels.append(label)
        elif isinstance(label, str):
            if label not in {"0", "1"}:
                raise ValueError("Manifest labels must be 0 or 1")
            labels.append(int(label))
        else:
            raise TypeError("Manifest labels must be integers 0 or 1")

    if len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("Manifest IDs must be unique")
    return tuple(manifest_ids), np.asarray(labels, dtype=np.int64)


def _fingerprint_cache_contents(
    features: np.ndarray,
    labels: np.ndarray,
    manifest_ids: Sequence[str],
) -> str:
    """Bind normalized array contents and their ordered row identities."""
    canonical_features = np.asarray(features, dtype="<f8", order="C")
    canonical_labels = np.asarray(labels, dtype="<i8", order="C")
    digest = hashlib.sha256()
    digest.update(b"feature-cache-content-v1\0")
    digest.update(_canonical_json(canonical_features.shape).encode("utf-8"))
    digest.update(canonical_features.tobytes(order="C"))
    digest.update(_canonical_json(canonical_labels.shape).encode("utf-8"))
    digest.update(canonical_labels.tobytes(order="C"))
    digest.update(_canonical_json(list(manifest_ids)).encode("utf-8"))
    return digest.hexdigest()


def _validate_cache_arrays(
    feature_matrix: object,
    labels: object,
    manifest_ids: Sequence[str],
    expected_feature_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (
        isinstance(expected_feature_count, bool)
        or not isinstance(expected_feature_count, int)
        or expected_feature_count < 1
    ):
        raise ValueError("Expected feature count must be a positive integer")

    features = np.asarray(feature_matrix, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != expected_feature_count:
        raise ValueError(
            "Feature matrix must have shape (records, "
            f"{expected_feature_count}); received {features.shape}"
        )
    if features.shape[0] == 0:
        raise ValueError("Feature cache must contain at least one record")
    if not np.isfinite(features).all():
        raise ValueError("Feature cache contains non-finite values")

    label_array = np.asarray(labels)
    if label_array.ndim != 1 or label_array.shape[0] != features.shape[0]:
        raise ValueError("Feature-cache labels must align one-to-one with rows")
    if label_array.dtype.kind not in {"i", "u"}:
        raise ValueError("Feature-cache labels must use an integer dtype")
    if not np.isin(label_array, (0, 1)).all():
        raise ValueError("Feature-cache labels must be 0 or 1")

    if len(manifest_ids) != features.shape[0]:
        raise ValueError("Manifest IDs must align one-to-one with feature rows")
    for record_id in manifest_ids:
        _validate_manifest_id(record_id)
    if len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("Manifest IDs must be unique")

    return (
        np.ascontiguousarray(features),
        np.ascontiguousarray(label_array, dtype=np.int64),
        np.asarray(tuple(manifest_ids), dtype=np.str_),
    )


def _validate_output_paths(cache_path: Path, metadata_path: Path) -> None:
    resolved_cache_path = cache_path.resolve()
    resolved_metadata_path = metadata_path.resolve()
    paths_collide = (
        resolved_cache_path == resolved_metadata_path
        or resolved_cache_path in resolved_metadata_path.parents
        or resolved_metadata_path in resolved_cache_path.parents
    )
    if not paths_collide and cache_path.exists() and metadata_path.exists():
        paths_collide = cache_path.samefile(metadata_path)
    if paths_collide:
        raise ValueError("Feature cache and metadata paths must be distinct and non-nested")


def write_feature_cache(
    cache_path: Path,
    metadata_path: Path,
    feature_matrix: object,
    manifest_rows: Sequence[Mapping[str, Any]],
    *,
    feature_fingerprint: str,
    expected_feature_count: int,
    feature_schema_version: int = SUPPORTED_FEATURE_SCHEMA_VERSION,
    compressed: bool = True,
    created_at_utc: str | None = None,
) -> dict[str, object]:
    """Atomically write one fingerprint-keyed NPZ cache and JSON metadata pair."""
    _validate_output_paths(cache_path, metadata_path)
    if feature_schema_version != SUPPORTED_FEATURE_SCHEMA_VERSION:
        raise ValueError("Feature schema version is not supported")
    if not isinstance(compressed, bool):
        raise TypeError("Feature-cache compression setting must be boolean")

    feature_fingerprint = _validate_sha256(
        feature_fingerprint,
        "Feature fingerprint",
    )
    manifest_ids, manifest_labels = _manifest_row_mapping(manifest_rows)
    source_fingerprint = fingerprint_feature_source(manifest_rows)
    features, label_array, manifest_id_array = _validate_cache_arrays(
        feature_matrix,
        manifest_labels,
        manifest_ids,
        expected_feature_count,
    )
    if created_at_utc is None:
        created_at_utc = datetime.now(UTC).isoformat()
    elif not isinstance(created_at_utc, str) or not created_at_utc:
        raise ValueError("Feature-cache creation time must be a non-empty string")

    metadata: dict[str, object] = {
        "cache_schema_version": SUPPORTED_FEATURE_CACHE_SCHEMA_VERSION,
        "feature_schema_version": feature_schema_version,
        "feature_fingerprint": feature_fingerprint,
        "source_fingerprint": source_fingerprint,
        "cache_key": build_feature_cache_key(
            feature_fingerprint,
            source_fingerprint,
        ),
        "content_fingerprint": _fingerprint_cache_contents(
            features,
            label_array,
            manifest_ids,
        ),
        "record_count": int(features.shape[0]),
        "feature_count": int(features.shape[1]),
        "created_at_utc": created_at_utc,
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    cache_temporary_path: Path | None = None
    metadata_temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as cache_file:
            cache_temporary_path = Path(cache_file.name)
            save = np.savez_compressed if compressed else np.savez
            save(
                cache_file,
                features=features,
                labels=label_array,
                manifest_ids=manifest_id_array,
            )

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

        cache_temporary_path.replace(cache_path)
        metadata_temporary_path.replace(metadata_path)
    finally:
        for temporary_path in (cache_temporary_path, metadata_temporary_path):
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    return metadata


def load_feature_cache(
    cache_path: Path,
    metadata_path: Path,
    *,
    expected_feature_fingerprint: str,
    expected_manifest_rows: Sequence[Mapping[str, Any]],
    expected_feature_count: int,
    expected_feature_schema_version: int = SUPPORTED_FEATURE_SCHEMA_VERSION,
) -> FeatureCache:
    """Load a compatible cache or fail closed when identity or shape is stale."""
    _validate_output_paths(cache_path, metadata_path)
    if cache_path.exists() != metadata_path.exists():
        raise ValueError("Feature cache and metadata must both exist")
    if not cache_path.exists():
        raise FileNotFoundError("Feature cache and metadata do not exist")

    expected_feature_fingerprint = _validate_sha256(
        expected_feature_fingerprint,
        "Expected feature fingerprint",
    )
    expected_manifest_ids, expected_labels = _manifest_row_mapping(
        expected_manifest_rows
    )
    expected_source_fingerprint = fingerprint_feature_source(
        expected_manifest_rows
    )
    metadata_object = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata_object, dict):
        raise TypeError("Feature-cache metadata must be a JSON object")
    metadata: dict[str, object] = metadata_object
    metadata_keys = set(metadata)
    if metadata_keys != FEATURE_CACHE_METADATA_KEYS:
        missing = sorted(FEATURE_CACHE_METADATA_KEYS - metadata_keys)
        unknown = sorted(metadata_keys - FEATURE_CACHE_METADATA_KEYS)
        raise ValueError(
            "Feature-cache metadata keys are incompatible: "
            f"missing={missing}, unknown={unknown}"
        )

    if metadata["cache_schema_version"] != SUPPORTED_FEATURE_CACHE_SCHEMA_VERSION:
        raise ValueError("Feature-cache schema version is not supported")
    if metadata["feature_schema_version"] != expected_feature_schema_version:
        raise ValueError("Feature-cache feature schema version is stale")

    stored_feature_fingerprint = _validate_sha256(
        metadata["feature_fingerprint"],
        "Stored feature fingerprint",
    )
    stored_source_fingerprint = _validate_sha256(
        metadata["source_fingerprint"],
        "Stored source fingerprint",
    )
    if not hmac.compare_digest(
        stored_feature_fingerprint,
        expected_feature_fingerprint,
    ):
        raise ValueError("Feature cache is stale for the expected feature fingerprint")
    if not hmac.compare_digest(
        stored_source_fingerprint,
        expected_source_fingerprint,
    ):
        raise ValueError("Feature cache is stale for the expected source fingerprint")

    stored_cache_key = _validate_sha256(metadata["cache_key"], "Stored cache key")
    expected_cache_key = build_feature_cache_key(
        expected_feature_fingerprint,
        expected_source_fingerprint,
    )
    if not hmac.compare_digest(stored_cache_key, expected_cache_key):
        raise ValueError("Feature-cache key does not match its fingerprints")
    if metadata["feature_count"] != expected_feature_count:
        raise ValueError("Feature cache has an incompatible feature count")
    stored_content_fingerprint = _validate_sha256(
        metadata["content_fingerprint"],
        "Stored content fingerprint",
    )

    with np.load(cache_path, allow_pickle=False) as cache_file:
        if set(cache_file.files) != FEATURE_CACHE_ARRAY_KEYS:
            raise ValueError("Feature cache contains incompatible arrays")
        raw_features = cache_file["features"]
        raw_labels = cache_file["labels"]
        raw_manifest_ids = cache_file["manifest_ids"]

    if raw_manifest_ids.ndim != 1 or raw_manifest_ids.dtype.kind not in {"U", "S"}:
        raise ValueError("Feature-cache manifest IDs must be a one-dimensional string array")
    manifest_ids = tuple(raw_manifest_ids.astype(str).tolist())
    features, labels, _ = _validate_cache_arrays(
        raw_features,
        raw_labels,
        manifest_ids,
        expected_feature_count,
    )
    if metadata["record_count"] != features.shape[0]:
        raise ValueError("Feature-cache record count does not match its metadata")
    if manifest_ids != expected_manifest_ids:
        raise ValueError("Feature-cache manifest IDs do not match the expected order")
    if not np.array_equal(labels, expected_labels):
        raise ValueError("Feature-cache labels do not match the expected manifest")
    actual_content_fingerprint = _fingerprint_cache_contents(
        features,
        labels,
        manifest_ids,
    )
    if not hmac.compare_digest(
        stored_content_fingerprint,
        actual_content_fingerprint,
    ):
        raise ValueError("Feature-cache contents do not match their metadata")

    return FeatureCache(
        features=features,
        labels=labels,
        manifest_ids=manifest_ids,
        metadata=metadata,
    )
