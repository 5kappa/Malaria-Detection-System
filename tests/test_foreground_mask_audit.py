from io import BytesIO
from pathlib import Path

from PIL import Image

from malaria_detection.foreground_mask_audit import (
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


def _image_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (2, 2), color=(10, 20, 30)).save(output, format="PNG")
    return output.getvalue()


def _write_manifest(path: Path) -> None:
    path.write_text(
        "relative_path,class_name,canonical_patient_id,width,height,partition,"
        "manifest_fingerprint,split_fingerprint\n"
        "train.png,Parasitized,P1,2,2,train,manifest-a,split-a\n"
        "validation.png,Uninfected,P2,2,2,validation,manifest-a,split-a\n"
        "test.png,Parasitized,P3,2,2,test,manifest-a,split-a\n",
        encoding="utf-8",
    )


def test_audit_foreground_masks_opens_only_training_partition_images(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    _write_manifest(manifest_path)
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


def test_audit_foreground_masks_records_stable_opened_path_fingerprint(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    _write_manifest(manifest_path)

    first_report = audit_foreground_masks(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
        image_reader=lambda _path: _image_bytes(),
    )
    second_report = audit_foreground_masks(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
        image_reader=lambda _path: _image_bytes(),
    )

    assert (
        first_report["opened_relative_paths_sha256"]
        == second_report["opened_relative_paths_sha256"]
    )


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
