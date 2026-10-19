import csv
import hashlib
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from malaria_detection.cnn_geometry_audit import audit_cnn_geometry
from malaria_detection.manifest import (
    fingerprint_manifest,
    fingerprint_split_assignments,
)

SHARED_CONFIG = {
    "exif_transpose": True,
    "output_color_mode": "RGB",
    "reject_empty_files": True,
    "minimum_source_width": 2,
    "minimum_source_height": 2,
    "maximum_source_pixels": 100,
}
CNN_CONFIG = {
    "width": 128,
    "height": 128,
    "resize_interpolation": "bilinear",
    "preserve_aspect_ratio": True,
    "padding_mode": "center_square",
    "padding_color": [0, 0, 0],
}


def _image_bytes(width: int, height: int) -> bytes:
    output = BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(
        output,
        format="PNG",
    )
    return output.getvalue()


def _manifest_rows() -> tuple[list[dict[str, object]], dict[str, bytes]]:
    image_bytes_by_path = {
        "train-parasitized.png": _image_bytes(2, 4),
        "train-infected-uninfected.png": _image_bytes(4, 2),
        "train-healthy.png": _image_bytes(2, 2),
        "validation.png": _image_bytes(3, 2),
        "test.png": _image_bytes(2, 3),
    }
    rows: list[dict[str, object]] = [
        {
            "relative_path": "train-parasitized.png",
            "class_name": "Parasitized",
            "label": 1,
            "canonical_patient_id": "P1",
            "sha256": hashlib.sha256(
                image_bytes_by_path["train-parasitized.png"]
            ).hexdigest(),
            "leakage_group_id": "G1",
            "width": 2,
            "height": 4,
            "partition": "train",
        },
        {
            "relative_path": "train-infected-uninfected.png",
            "class_name": "Uninfected",
            "label": 0,
            "canonical_patient_id": "P1",
            "sha256": hashlib.sha256(
                image_bytes_by_path["train-infected-uninfected.png"]
            ).hexdigest(),
            "leakage_group_id": "G1",
            "width": 4,
            "height": 2,
            "partition": "train",
        },
        {
            "relative_path": "train-healthy.png",
            "class_name": "Uninfected",
            "label": 0,
            "canonical_patient_id": "P2",
            "sha256": hashlib.sha256(
                image_bytes_by_path["train-healthy.png"]
            ).hexdigest(),
            "leakage_group_id": "G2",
            "width": 2,
            "height": 2,
            "partition": "train",
        },
        {
            "relative_path": "validation.png",
            "class_name": "Uninfected",
            "label": 0,
            "canonical_patient_id": "P3",
            "sha256": hashlib.sha256(
                image_bytes_by_path["validation.png"]
            ).hexdigest(),
            "leakage_group_id": "G3",
            "width": 3,
            "height": 2,
            "partition": "validation",
        },
        {
            "relative_path": "test.png",
            "class_name": "Parasitized",
            "label": 1,
            "canonical_patient_id": "P4",
            "sha256": hashlib.sha256(image_bytes_by_path["test.png"]).hexdigest(),
            "leakage_group_id": "G4",
            "width": 2,
            "height": 3,
            "partition": "test",
        },
    ]
    manifest_fingerprint = fingerprint_manifest(rows)
    split_fingerprint = fingerprint_split_assignments(
        {Path(str(row["relative_path"])): str(row["partition"]) for row in rows}
    )
    for row in rows:
        row["manifest_fingerprint"] = manifest_fingerprint
        row["split_fingerprint"] = split_fingerprint
    return rows, image_bytes_by_path


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _declared_split_fingerprint(rows: list[dict[str, object]]) -> str:
    return str(rows[0]["split_fingerprint"])


def _declared_manifest_fingerprint(rows: list[dict[str, object]]) -> str:
    return str(rows[0]["manifest_fingerprint"])


def test_audit_cnn_geometry_opens_only_training_images_and_groups_cohorts(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, image_bytes_by_path = _manifest_rows()
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    def training_only_reader(path: Path) -> bytes:
        opened_paths.append(path)
        if not path.name.startswith("train-"):
            raise AssertionError("Audit opened a non-training image")
        return image_bytes_by_path[path.name]

    report = audit_cnn_geometry(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CNN_CONFIG,
        _declared_manifest_fingerprint(rows),
        _declared_split_fingerprint(rows),
        image_reader=training_only_reader,
    )

    assert [path.name for path in opened_paths] == [
        "train-parasitized.png",
        "train-infected-uninfected.png",
        "train-healthy.png",
    ]
    assert report["image_reads_by_partition"] == {
        "test": 0,
        "train": 3,
        "validation": 0,
    }
    assert report["overall"]["images"] == 3  # type: ignore[index]
    assert report["overall"]["patients"] == 2  # type: ignore[index]
    assert report["by_patient_cohort"]["infected_patient"]["images"] == 2  # type: ignore[index]
    assert report["by_patient_cohort"]["healthy_control"]["images"] == 1  # type: ignore[index]
    assert report["by_class"]["Parasitized"][  # type: ignore[index]
        "cnn_geometric_padding_fraction"
    ]["mean"] == pytest.approx(0.5)
    assert report["by_class"]["Uninfected"][  # type: ignore[index]
        "cnn_geometric_padding_fraction"
    ]["mean"] == pytest.approx(0.25)
    assert report["training_image_sha256_verified"] is True
    assert report["training_image_dimensions_verified"] is True
    assert report["class_names_authenticated_by_label"] is True


def test_audit_cnn_geometry_records_stable_opened_path_fingerprint(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, image_bytes_by_path = _manifest_rows()
    _write_manifest(manifest_path, rows)

    def image_reader(path: Path) -> bytes:
        return image_bytes_by_path[path.name]

    first_report = audit_cnn_geometry(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CNN_CONFIG,
        _declared_manifest_fingerprint(rows),
        _declared_split_fingerprint(rows),
        image_reader=image_reader,
    )
    second_report = audit_cnn_geometry(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CNN_CONFIG,
        _declared_manifest_fingerprint(rows),
        _declared_split_fingerprint(rows),
        image_reader=image_reader,
    )

    assert (
        first_report["opened_relative_paths_sha256"]
        == second_report["opened_relative_paths_sha256"]
    )


def test_audit_rejects_tampered_split_before_opening_any_image(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[3]["partition"] = "train"
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="assignments.*split fingerprint"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_tampered_identity_before_opening_any_image(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[0]["sha256"] = "0" * 64
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="identity.*manifest fingerprint"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_internally_consistent_alternate_split_before_image_read(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[3]["partition"] = "train"
    alternate_split_fingerprint = fingerprint_split_assignments(
        {Path(str(row["relative_path"])): str(row["partition"]) for row in rows}
    )
    for row in rows:
        row["split_fingerprint"] = alternate_split_fingerprint
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="trusted expected fingerprint"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_internally_consistent_alternate_manifest_before_image_read(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[0].update(
        {
            "label": 0,
            "class_name": "Uninfected",
            "canonical_patient_id": "alternate-patient",
            "sha256": "0" * 64,
            "leakage_group_id": "alternate-group",
        }
    )
    alternate_manifest_fingerprint = fingerprint_manifest(rows)
    for row in rows:
        row["manifest_fingerprint"] = alternate_manifest_fingerprint
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="identity.*trusted expected fingerprint"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_class_name_that_disagrees_with_authenticated_label(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    rows[0]["class_name"] = "Uninfected"
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="class name.*authenticated label"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            _declared_manifest_fingerprint(rows),
            _declared_split_fingerprint(rows),
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_changed_training_bytes_before_aggregation(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, image_bytes_by_path = _manifest_rows()
    _write_manifest(manifest_path, rows)

    def changed_reader(path: Path) -> bytes:
        if path.name == "train-parasitized.png":
            return _image_bytes(3, 3)
        return image_bytes_by_path[path.name]

    with pytest.raises(ValueError, match="checksum does not match manifest"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            _declared_manifest_fingerprint(rows),
            _declared_split_fingerprint(rows),
            image_reader=changed_reader,
        )


def test_audit_rejects_dimensions_that_disagree_with_decoded_image(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, image_bytes_by_path = _manifest_rows()
    rows[0]["width"] = 3
    _write_manifest(manifest_path, rows)

    with pytest.raises(ValueError, match="dimensions do not match manifest"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            _declared_manifest_fingerprint(rows),
            _declared_split_fingerprint(rows),
            image_reader=lambda path: image_bytes_by_path[path.name],
        )
