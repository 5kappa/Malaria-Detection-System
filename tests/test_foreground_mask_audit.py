import csv
import hashlib
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from malaria_detection.dataset.manifest import (
    fingerprint_manifest,
    fingerprint_split_assignments,
)
from malaria_detection.reporting.foreground_mask_audit import (
    _sha256_lf_normalized_text_file,
    audit_foreground_masks,
)

SHARED_CONFIG = {
    "exif_transpose": True,
    "output_color_mode": "RGB",
    "reject_empty_files": True,
    "minimum_source_width": 2,
    "minimum_source_height": 2,
    "maximum_source_pixels": 100,
}
CLASSICAL_CONFIG = {
    "width": 64,
    "height": 64,
    "resize_interpolation": "bilinear",
    "preserve_aspect_ratio": True,
    "padding_mode": "center_square",
    "padding_color": [0, 0, 0],
}


def _image_bytes(*, color: tuple[int, int, int] = (10, 20, 30)) -> bytes:
    output = BytesIO()
    Image.new("RGB", (2, 2), color=color).save(output, format="PNG")
    return output.getvalue()


def _manifest_rows() -> list[dict[str, object]]:
    image_sha256 = hashlib.sha256(_image_bytes()).hexdigest()
    rows: list[dict[str, object]] = [
        {
            "relative_path": "train.png",
            "class_name": "Parasitized",
            "label": 1,
            "canonical_patient_id": "P1",
            "sha256": image_sha256,
            "leakage_group_id": "G1",
            "width": 2,
            "height": 2,
            "partition": "train",
        },
        {
            "relative_path": "validation.png",
            "class_name": "Uninfected",
            "label": 0,
            "canonical_patient_id": "P2",
            "sha256": image_sha256,
            "leakage_group_id": "G2",
            "width": 2,
            "height": 2,
            "partition": "validation",
        },
        {
            "relative_path": "test.png",
            "class_name": "Parasitized",
            "label": 1,
            "canonical_patient_id": "P3",
            "sha256": image_sha256,
            "leakage_group_id": "G3",
            "width": 2,
            "height": 2,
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
    return rows


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _declared_split_fingerprint(rows: list[dict[str, object]]) -> str:
    return str(rows[0]["split_fingerprint"])


def _declared_manifest_fingerprint(rows: list[dict[str, object]]) -> str:
    return str(rows[0]["manifest_fingerprint"])


def test_audit_foreground_masks_opens_only_training_partition_images(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows = _manifest_rows()
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    def training_only_reader(path: Path) -> bytes:
        opened_paths.append(path)
        if path.name != "train.png":
            raise AssertionError("Audit opened a non-training image")
        return _image_bytes()

    report = audit_foreground_masks(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
        _declared_manifest_fingerprint(rows),
        _declared_split_fingerprint(rows),
        image_reader=training_only_reader,
    )

    assert [path.name for path in opened_paths] == ["train.png"]
    assert report["partition_row_counts"] == {
        "test": 1,
        "train": 1,
        "validation": 1,
    }
    assert report["image_reads_by_partition"] == {
        "test": 0,
        "train": 1,
        "validation": 0,
    }
    assert report["overall"]["images"] == 1  # type: ignore[index]
    assert report["overall"]["empty_masks"] == 0  # type: ignore[index]
    assert report["expected_manifest_fingerprint"] == (
        _declared_manifest_fingerprint(rows)
    )
    assert report["expected_split_fingerprint"] == _declared_split_fingerprint(rows)
    assert report["class_names_authenticated_by_label"] is True
    assert report["training_image_dimensions_verified"] is True


def test_audit_foreground_masks_records_stable_opened_path_fingerprint(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows = _manifest_rows()
    _write_manifest(manifest_path, rows)

    first_report = audit_foreground_masks(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
        _declared_manifest_fingerprint(rows),
        _declared_split_fingerprint(rows),
        image_reader=lambda _path: _image_bytes(),
    )
    second_report = audit_foreground_masks(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
        _declared_manifest_fingerprint(rows),
        _declared_split_fingerprint(rows),
        image_reader=lambda _path: _image_bytes(),
    )

    assert (
        first_report["opened_relative_paths_sha256"]
        == second_report["opened_relative_paths_sha256"]
    )


def test_audit_rejects_tampered_split_before_opening_any_image(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[1]["partition"] = "train"
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="assignments.*split fingerprint"):
        audit_foreground_masks(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CLASSICAL_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or _image_bytes(),
        )

    assert opened_paths == []


def test_audit_rejects_tampered_manifest_identity_before_opening_any_image(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[0]["sha256"] = "0" * 64
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="identity.*manifest fingerprint"):
        audit_foreground_masks(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CLASSICAL_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or _image_bytes(),
        )

    assert opened_paths == []


def test_audit_rejects_changed_training_image_bytes_before_preprocessing(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows = _manifest_rows()
    _write_manifest(manifest_path, rows)

    with pytest.raises(ValueError, match="checksum does not match manifest"):
        audit_foreground_masks(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CLASSICAL_CONFIG,
            _declared_manifest_fingerprint(rows),
            _declared_split_fingerprint(rows),
            image_reader=lambda _path: _image_bytes(color=(30, 20, 10)),
        )


def test_audit_rejects_internally_consistent_alternate_split_before_image_read(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[1]["partition"] = "train"
    alternate_split_fingerprint = fingerprint_split_assignments(
        {Path(str(row["relative_path"])): str(row["partition"]) for row in rows}
    )
    for row in rows:
        row["split_fingerprint"] = alternate_split_fingerprint
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="trusted expected fingerprint"):
        audit_foreground_masks(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CLASSICAL_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or _image_bytes(),
        )

    assert opened_paths == []


def test_audit_rejects_class_name_that_disagrees_with_authenticated_label(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows = _manifest_rows()
    rows[0]["class_name"] = "Uninfected"
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="class name.*authenticated label"):
        audit_foreground_masks(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CLASSICAL_CONFIG,
            _declared_manifest_fingerprint(rows),
            _declared_split_fingerprint(rows),
            image_reader=lambda path: opened_paths.append(path) or _image_bytes(),
        )

    assert opened_paths == []


def test_audit_rejects_dimensions_that_disagree_with_decoded_image(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows = _manifest_rows()
    rows[0]["width"] = 3
    _write_manifest(manifest_path, rows)

    with pytest.raises(ValueError, match="dimensions do not match manifest"):
        audit_foreground_masks(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CLASSICAL_CONFIG,
            _declared_manifest_fingerprint(rows),
            _declared_split_fingerprint(rows),
            image_reader=lambda _path: _image_bytes(),
        )


def test_audit_rejects_internally_consistent_alternate_manifest_before_image_read(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    alternate_image_bytes = _image_bytes(color=(30, 20, 10))
    rows[0].update(
        {
            "class_name": "Uninfected",
            "label": 0,
            "canonical_patient_id": "alternate-patient",
            "sha256": hashlib.sha256(alternate_image_bytes).hexdigest(),
            "leakage_group_id": "alternate-group",
        }
    )
    alternate_manifest_fingerprint = fingerprint_manifest(rows)
    for row in rows:
        row["manifest_fingerprint"] = alternate_manifest_fingerprint
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="identity.*trusted expected fingerprint"):
        audit_foreground_masks(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CLASSICAL_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path)
            or alternate_image_bytes,
        )

    assert opened_paths == []


def test_lf_normalized_source_hash_is_independent_of_checkout_line_endings(
    tmp_path: Path,
) -> None:
    lf_path = tmp_path / "lf.json"
    crlf_path = tmp_path / "crlf.json"
    lf_path.write_bytes(b'{\n  "value": 1\n}\n')
    crlf_path.write_bytes(b'{\r\n  "value": 1\r\n}\r\n')

    assert _sha256_lf_normalized_text_file(
        lf_path
    ) == _sha256_lf_normalized_text_file(crlf_path)
