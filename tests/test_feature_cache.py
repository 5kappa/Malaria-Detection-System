import json

import numpy as np
import pytest

from malaria_detection.classical.feature_cache import (
    build_feature_cache_key,
    fingerprint_feature_configuration,
    fingerprint_feature_source,
    load_feature_cache,
    write_feature_cache,
)
from malaria_detection.dataset.manifest import fingerprint_manifest

SHARED_CONFIG = {
    "exif_transpose": True,
    "output_color_mode": "RGB",
    "reject_empty_files": True,
    "minimum_source_width": 10,
    "minimum_source_height": 10,
    "maximum_source_pixels": 25_000_000,
}
CLASSICAL_CONFIG = {
    "width": 64,
    "height": 64,
    "resize_interpolation": "bilinear",
    "preserve_aspect_ratio": True,
    "padding_mode": "center_square",
    "padding_color": [0, 0, 0],
}
FEATURES_CONFIG = {
    "schema_version": 1,
    "total_values": 1838,
    "order": ["hog", "lbp_histogram", "hsv_histogram"],
    "validate_finite_values": True,
    "hog": {"orientations": 9, "output_values": 1764},
    "lbp_histogram": {"points": 24, "output_values": 26},
    "hsv_histogram": {"bins_per_channel": [16, 16, 16], "output_values": 48},
    "cache": {
        "enabled": True,
        "format": "npz",
        "compressed": True,
        "invalidate_on_config_change": True,
        "invalidate_on_manifest_change": True,
    },
}


def manifest_rows() -> list[dict[str, object]]:
    return [
        {
            "relative_path": "data/raw/cell_images/Parasitized/cell_b.png",
            "label": 1,
            "canonical_patient_id": "patient-b",
            "sha256": "b" * 64,
            "leakage_group_id": "group-b",
        },
        {
            "relative_path": "data/raw/cell_images/Uninfected/cell_a.png",
            "label": 0,
            "canonical_patient_id": "patient-a",
            "sha256": "a" * 64,
            "leakage_group_id": "group-a",
        },
    ]


def one_manifest_row(relative_path: str = "data/raw/cell.png") -> dict[str, object]:
    return {
        "relative_path": relative_path,
        "label": 1,
        "canonical_patient_id": "patient-one",
        "sha256": "c" * 64,
        "leakage_group_id": "group-one",
    }


def test_feature_configuration_fingerprint_is_stable_and_value_sensitive() -> None:
    first = fingerprint_feature_configuration(
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
        FEATURES_CONFIG,
    )
    reordered_features = dict(reversed(list(FEATURES_CONFIG.items())))
    second = fingerprint_feature_configuration(
        dict(reversed(list(SHARED_CONFIG.items()))),
        dict(reversed(list(CLASSICAL_CONFIG.items()))),
        reordered_features,
    )
    changed_features = {
        **FEATURES_CONFIG,
        "hog": {**FEATURES_CONFIG["hog"], "orientations": 8},
    }
    changed_cache_controls = {
        **FEATURES_CONFIG,
        "cache": {**FEATURES_CONFIG["cache"], "compressed": False},
    }

    assert first == second
    assert first != fingerprint_feature_configuration(
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
        changed_features,
    )
    assert first == fingerprint_feature_configuration(
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
        changed_cache_controls,
    )


def test_feature_source_fingerprint_reuses_order_independent_manifest_identity() -> None:
    rows = manifest_rows()

    assert fingerprint_feature_source(rows) == fingerprint_manifest(rows)
    assert fingerprint_feature_source(list(reversed(rows))) == fingerprint_manifest(rows)


def test_feature_cache_key_changes_with_feature_or_source_identity() -> None:
    feature_fingerprint = "1" * 64
    source_fingerprint = "2" * 64

    baseline = build_feature_cache_key(feature_fingerprint, source_fingerprint)

    assert baseline != build_feature_cache_key("3" * 64, source_fingerprint)
    assert baseline != build_feature_cache_key(feature_fingerprint, "4" * 64)


def test_feature_cache_round_trip_preserves_manifest_row_mapping(tmp_path) -> None:
    cache_path = tmp_path / "features.npz"
    metadata_path = tmp_path / "feature_metadata.json"
    feature_matrix = np.arange(6, dtype=np.float64).reshape(2, 3)
    rows = manifest_rows()
    labels = np.asarray([1, 0], dtype=np.int64)
    manifest_ids = tuple(str(row["relative_path"]) for row in rows)

    metadata = write_feature_cache(
        cache_path,
        metadata_path,
        feature_matrix,
        rows,
        feature_fingerprint="1" * 64,
        expected_feature_count=3,
        created_at_utc="2026-10-23T00:00:00+00:00",
    )
    loaded = load_feature_cache(
        cache_path,
        metadata_path,
        expected_feature_fingerprint="1" * 64,
        expected_manifest_rows=rows,
        expected_feature_count=3,
    )

    assert np.array_equal(loaded.features, feature_matrix)
    assert np.array_equal(loaded.labels, labels)
    assert loaded.manifest_ids == manifest_ids
    assert loaded.features.flags.c_contiguous
    assert loaded.labels.flags.c_contiguous
    assert loaded.metadata == metadata
    assert json.loads(metadata_path.read_text(encoding="utf-8")) == metadata


@pytest.mark.parametrize(
    ("feature_fingerprint", "change_source", "message"),
    [
        ("3" * 64, False, "feature fingerprint"),
        ("1" * 64, True, "source fingerprint"),
    ],
)
def test_feature_cache_rejects_stale_fingerprints(
    tmp_path,
    feature_fingerprint: str,
    change_source: bool,
    message: str,
) -> None:
    cache_path = tmp_path / "features.npz"
    metadata_path = tmp_path / "feature_metadata.json"
    rows = manifest_rows()
    write_feature_cache(
        cache_path,
        metadata_path,
        np.ones((2, 3)),
        rows,
        feature_fingerprint="1" * 64,
        expected_feature_count=3,
    )
    expected_rows = [dict(row) for row in rows]
    if change_source:
        expected_rows[0]["sha256"] = "d" * 64

    with pytest.raises(ValueError, match=message):
        load_feature_cache(
            cache_path,
            metadata_path,
            expected_feature_fingerprint=feature_fingerprint,
            expected_manifest_rows=expected_rows,
            expected_feature_count=3,
        )


@pytest.mark.parametrize(
    ("feature_matrix", "rows", "message"),
    [
        (np.full((2, 3), np.nan), manifest_rows(), "non-finite"),
        (np.ones((2, 3)), [one_manifest_row()], "labels"),
        (
            np.ones((2, 3)),
            [one_manifest_row(), one_manifest_row()],
            "unique",
        ),
    ],
)
def test_feature_cache_rejects_invalid_row_contracts(
    tmp_path,
    feature_matrix: np.ndarray,
    rows: list[dict[str, object]],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        write_feature_cache(
            tmp_path / "features.npz",
            tmp_path / "feature_metadata.json",
            feature_matrix,
            rows,
            feature_fingerprint="1" * 64,
            expected_feature_count=3,
        )


@pytest.mark.parametrize(
    "relative_path",
    [
        "/tmp/cell.png",
        "../cell.png",
        "data/raw/../cell.png",
        r"data\raw\cell.png",
        "./data/raw/cell.png",
    ],
)
def test_feature_cache_rejects_noncanonical_manifest_ids(
    tmp_path,
    relative_path: str,
) -> None:
    with pytest.raises(ValueError, match="canonical repository-relative"):
        write_feature_cache(
            tmp_path / "features.npz",
            tmp_path / "feature_metadata.json",
            np.ones((1, 3)),
            [one_manifest_row(relative_path)],
            feature_fingerprint="1" * 64,
            expected_feature_count=3,
        )


def test_feature_cache_rejects_tampered_metadata_key(tmp_path) -> None:
    cache_path = tmp_path / "features.npz"
    metadata_path = tmp_path / "feature_metadata.json"
    write_feature_cache(
        cache_path,
        metadata_path,
        np.ones((1, 3)),
        [one_manifest_row()],
        feature_fingerprint="1" * 64,
        expected_feature_count=3,
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["cache_key"] = "f" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="key does not match"):
        load_feature_cache(
            cache_path,
            metadata_path,
            expected_feature_fingerprint="1" * 64,
            expected_manifest_rows=[one_manifest_row()],
            expected_feature_count=3,
        )


def test_feature_cache_rejects_manifest_rows_in_a_different_order(tmp_path) -> None:
    cache_path = tmp_path / "features.npz"
    metadata_path = tmp_path / "feature_metadata.json"
    rows = manifest_rows()
    write_feature_cache(
        cache_path,
        metadata_path,
        np.arange(6, dtype=np.float64).reshape(2, 3),
        rows,
        feature_fingerprint="1" * 64,
        expected_feature_count=3,
    )

    with pytest.raises(ValueError, match="IDs do not match the expected order"):
        load_feature_cache(
            cache_path,
            metadata_path,
            expected_feature_fingerprint="1" * 64,
            expected_manifest_rows=list(reversed(rows)),
            expected_feature_count=3,
        )


@pytest.mark.parametrize(
    ("tampered_array", "replacement", "message"),
    [
        ("features", np.arange(6, dtype=np.float64).reshape(2, 3)[::-1], "contents"),
        ("labels", np.asarray([0, 1]), "labels"),
        (
            "manifest_ids",
            np.asarray(["data/raw/foreign-a.png", "data/raw/foreign-b.png"]),
            "IDs",
        ),
    ],
)
def test_feature_cache_rejects_tampered_npz_row_mapping(
    tmp_path,
    tampered_array: str,
    replacement: np.ndarray,
    message: str,
) -> None:
    cache_path = tmp_path / "features.npz"
    metadata_path = tmp_path / "feature_metadata.json"
    rows = manifest_rows()
    write_feature_cache(
        cache_path,
        metadata_path,
        np.arange(6, dtype=np.float64).reshape(2, 3),
        rows,
        feature_fingerprint="1" * 64,
        expected_feature_count=3,
    )
    with np.load(cache_path, allow_pickle=False) as cache_file:
        arrays = {name: cache_file[name] for name in cache_file.files}
    arrays[tampered_array] = replacement
    np.savez_compressed(cache_path, **arrays)

    with pytest.raises(ValueError, match=message):
        load_feature_cache(
            cache_path,
            metadata_path,
            expected_feature_fingerprint="1" * 64,
            expected_manifest_rows=rows,
            expected_feature_count=3,
        )
