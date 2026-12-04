import csv
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from malaria_detection.classical import feature_extraction
from malaria_detection.classical.feature_cache import (
    fingerprint_feature_configuration,
    load_feature_cache,
)
from malaria_detection.classical.feature_extraction import extract_and_cache_features
from malaria_detection.dataset.manifest import MANIFEST_FIELDS, fingerprint_manifest

SHARED_CONFIG = {
    "exif_transpose": True,
    "output_color_mode": "RGB",
    "reject_empty_files": True,
    "minimum_source_width": 1,
    "minimum_source_height": 1,
    "maximum_source_pixels": 100,
}
CLASSICAL_CONFIG = {
    "width": 2,
    "height": 2,
    "resize_interpolation": "bilinear",
    "preserve_aspect_ratio": True,
    "padding_mode": "center_square",
    "padding_color": [0, 0, 0],
}
FEATURES_CONFIG = {
    "schema_version": 1,
    "total_values": 3,
    "order": ["hog", "lbp_histogram", "hsv_histogram"],
    "validate_finite_values": True,
    "hog": {"output_values": 1},
    "lbp_histogram": {"output_values": 1},
    "hsv_histogram": {"output_values": 1},
    "cache": {"compressed": True},
}


def png_bytes(red_value: int) -> bytes:
    output = BytesIO()
    Image.new("RGB", (2, 2), color=(red_value, 0, 0)).save(output, format="PNG")
    return output.getvalue()


def manifest_row(relative_path: str, label: int, image_bytes: bytes) -> dict[str, object]:
    return {
        "relative_path": relative_path,
        "class_name": "Parasitized" if label == 1 else "Uninfected",
        "label": label,
        "canonical_patient_id": f"patient-{relative_path}",
        "sha256": hashlib.sha256(image_bytes).hexdigest(),
        "leakage_group_id": f"group-{relative_path}",
        "is_readable": True,
        "width": 2,
        "height": 2,
        "partition": "train",
    }


def write_manifest(path: Path, rows: list[dict[str, object]]) -> str:
    manifest_fingerprint = fingerprint_manifest(rows)
    complete_rows = []
    for row in rows:
        complete_rows.append(
            {
                **row,
                "duplicate_group_size": 1,
                "color_mode": "RGB",
                "manifest_fingerprint": manifest_fingerprint,
                "split_fingerprint": "s" * 64,
            }
        )
    with path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(complete_rows)
    return manifest_fingerprint


def test_load_authenticated_manifest_rows_requires_the_trusted_identity(
    tmp_path: Path,
) -> None:
    image_bytes = png_bytes(10)
    source_rows = [manifest_row("data/cell.png", 1, image_bytes)]
    manifest_path = tmp_path / "dataset_manifest.csv"
    manifest_fingerprint = write_manifest(manifest_path, source_rows)

    loaded = feature_extraction.load_authenticated_manifest_rows(
        manifest_path,
        manifest_fingerprint,
    )

    assert [row["relative_path"] for row in loaded] == ["data/cell.png"]
    with pytest.raises(ValueError, match="trusted expected fingerprint"):
        feature_extraction.load_authenticated_manifest_rows(
            manifest_path,
            "0" * 64,
        )


def test_extract_and_cache_features_preserves_manifest_order_and_reports_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_bytes_by_name = {
        "slow.png": png_bytes(30),
        "fast.png": png_bytes(10),
        "medium.png": png_bytes(20),
    }
    rows = [
        manifest_row("data/slow.png", 1, image_bytes_by_name["slow.png"]),
        manifest_row("data/fast.png", 0, image_bytes_by_name["fast.png"]),
        manifest_row("data/medium.png", 1, image_bytes_by_name["medium.png"]),
    ]
    progress_events: list[tuple[int, int, str]] = []

    def image_reader(path: Path) -> bytes:
        return image_bytes_by_name[path.name]

    def fake_extract_classical_features(
        image: Image.Image,
        _classical_config: object,
        _features_config: object,
    ) -> np.ndarray:
        red_value = float(image.getpixel((0, 0))[0])
        return np.asarray([red_value, red_value + 1, red_value + 2])

    monkeypatch.setattr(
        feature_extraction,
        "extract_classical_features",
        fake_extract_classical_features,
    )

    cache_path = tmp_path / "features.npz"
    metadata_path = tmp_path / "feature_metadata.json"
    metadata = extract_and_cache_features(
        project_root=tmp_path,
        config_path=tmp_path / "pipeline.json",
        manifest_path=tmp_path / "dataset_manifest.csv",
        manifest_rows=rows,
        cache_path=cache_path,
        metadata_path=metadata_path,
        shared_config=SHARED_CONFIG,
        classical_config=CLASSICAL_CONFIG,
        features_config=FEATURES_CONFIG,
        image_reader=image_reader,
        progress_callback=lambda completed, total, record_id: progress_events.append(
            (completed, total, record_id)
        ),
        created_at_utc="2026-10-25T00:00:00+00:00",
    )

    feature_fingerprint = fingerprint_feature_configuration(
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
        FEATURES_CONFIG,
    )
    loaded = load_feature_cache(
        cache_path,
        metadata_path,
        expected_feature_fingerprint=feature_fingerprint,
        expected_manifest_rows=rows,
        expected_feature_count=3,
    )

    assert loaded.features[:, 0].tolist() == [30.0, 10.0, 20.0]
    assert loaded.labels.tolist() == [1, 0, 1]
    assert loaded.manifest_ids == (
        "data/slow.png",
        "data/fast.png",
        "data/medium.png",
    )
    assert progress_events == [
        (1, 3, "data/slow.png"),
        (2, 3, "data/fast.png"),
        (3, 3, "data/medium.png"),
    ]
    assert metadata == loaded.metadata


def test_extract_and_cache_features_rejects_changed_image_before_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_bytes = png_bytes(10)
    rows = [manifest_row("data/cell.png", 1, original_bytes)]
    extraction_called = False

    def unexpected_extraction(*_args: object) -> np.ndarray:
        nonlocal extraction_called
        extraction_called = True
        return np.zeros(3)

    monkeypatch.setattr(
        feature_extraction,
        "extract_classical_features",
        unexpected_extraction,
    )

    with pytest.raises(ValueError, match="checksum does not match manifest"):
        extract_and_cache_features(
            project_root=tmp_path,
            config_path=tmp_path / "pipeline.json",
            manifest_path=tmp_path / "dataset_manifest.csv",
            manifest_rows=rows,
            cache_path=tmp_path / "features.npz",
            metadata_path=tmp_path / "feature_metadata.json",
            shared_config=SHARED_CONFIG,
            classical_config=CLASSICAL_CONFIG,
            features_config=FEATURES_CONFIG,
            image_reader=lambda _path: png_bytes(20),
        )

    assert extraction_called is False
    assert not (tmp_path / "features.npz").exists()
    assert not (tmp_path / "feature_metadata.json").exists()


@pytest.mark.parametrize(
    "relative_path",
    ["../outside.png", "/absolute.png", r"data\cell.png"],
)
def test_extract_and_cache_features_rejects_unsafe_manifest_paths_before_reading(
    tmp_path: Path,
    relative_path: str,
) -> None:
    image_reads = 0
    image_bytes = png_bytes(10)
    rows = [manifest_row(relative_path, 1, image_bytes)]

    def image_reader(_path: Path) -> bytes:
        nonlocal image_reads
        image_reads += 1
        return image_bytes

    with pytest.raises(ValueError, match="canonical repository-relative"):
        extract_and_cache_features(
            project_root=tmp_path,
            config_path=tmp_path / "pipeline.json",
            manifest_path=tmp_path / "dataset_manifest.csv",
            manifest_rows=rows,
            cache_path=tmp_path / "features.npz",
            metadata_path=tmp_path / "feature_metadata.json",
            shared_config=SHARED_CONFIG,
            classical_config=CLASSICAL_CONFIG,
            features_config=FEATURES_CONFIG,
            image_reader=image_reader,
        )

    assert image_reads == 0


@pytest.mark.parametrize("output_name", ["cache", "metadata"])
@pytest.mark.parametrize("protected_input_name", ["configuration", "manifest", "image"])
def test_cache_outputs_reject_extraction_inputs_before_reading_images(
    tmp_path: Path,
    output_name: str,
    protected_input_name: str,
) -> None:
    image_bytes = png_bytes(10)
    image_path = tmp_path / "data" / "cell.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(image_bytes)
    rows = [manifest_row("data/cell.png", 1, image_bytes)]
    config_path = tmp_path / "pipeline.json"
    config_path.write_text("{}\n", encoding="utf-8")
    manifest_path = tmp_path / "dataset_manifest.csv"
    write_manifest(manifest_path, rows)
    protected_paths = {
        "configuration": config_path,
        "manifest": manifest_path,
        "image": image_path,
    }
    protected_path = protected_paths[protected_input_name]
    original_bytes = protected_path.read_bytes()
    cache_path = (
        protected_path if output_name == "cache" else tmp_path / "features.npz"
    )
    metadata_path = (
        protected_path
        if output_name == "metadata"
        else tmp_path / "feature_metadata.json"
    )
    image_reads = 0

    def image_reader(_path: Path) -> bytes:
        nonlocal image_reads
        image_reads += 1
        return image_bytes

    with pytest.raises(ValueError, match="output path must be distinct"):
        extract_and_cache_features(
            project_root=tmp_path,
            config_path=config_path,
            manifest_path=manifest_path,
            manifest_rows=rows,
            cache_path=cache_path,
            metadata_path=metadata_path,
            shared_config=SHARED_CONFIG,
            classical_config=CLASSICAL_CONFIG,
            features_config=FEATURES_CONFIG,
            image_reader=image_reader,
        )

    assert image_reads == 0
    assert protected_path.read_bytes() == original_bytes


def test_cache_output_rejects_filesystem_alias_of_manifest_image_before_reading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_bytes = png_bytes(10)
    image_path = tmp_path / "data" / "cell.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(image_bytes)
    rows = [manifest_row("data/cell.png", 1, image_bytes)]
    config_path = tmp_path / "pipeline.json"
    config_path.write_text("{}\n", encoding="utf-8")
    manifest_path = tmp_path / "dataset_manifest.csv"
    write_manifest(manifest_path, rows)
    cache_path = tmp_path / "features.npz"
    cache_path.write_bytes(b"existing cache")
    original_filesystem_identity = feature_extraction._filesystem_identity

    def filesystem_identity_with_alias(path: Path) -> tuple[int, int] | None:
        if path.resolve() in {image_path.resolve(), cache_path.resolve()}:
            return 1, 2
        return original_filesystem_identity(path)

    monkeypatch.setattr(
        feature_extraction,
        "_filesystem_identity",
        filesystem_identity_with_alias,
    )
    image_reads = 0

    def image_reader(_path: Path) -> bytes:
        nonlocal image_reads
        image_reads += 1
        return image_bytes

    with pytest.raises(ValueError, match="manifest image"):
        extract_and_cache_features(
            project_root=tmp_path,
            config_path=config_path,
            manifest_path=manifest_path,
            manifest_rows=rows,
            cache_path=cache_path,
            metadata_path=tmp_path / "feature_metadata.json",
            shared_config=SHARED_CONFIG,
            classical_config=CLASSICAL_CONFIG,
            features_config=FEATURES_CONFIG,
            image_reader=image_reader,
        )

    assert image_reads == 0
    assert image_path.read_bytes() == image_bytes
    assert cache_path.read_bytes() == b"existing cache"
