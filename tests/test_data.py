import errno
from pathlib import Path

import pytest
from PIL import Image

from malaria_detection.dataset.data import (
    DatasetImageIdentity,
    canonicalize_patient_id,
    compute_sha256,
    derive_leakage_group_ids,
    discover_images,
    index_patient_mapping,
    load_patient_mapping,
    match_images_to_patients,
    validate_image,
)


def test_discover_images_recursively_finds_only_supported_class_images(
    tmp_path: Path,
) -> None:
    parasitized_dir = tmp_path / "Parasitized"
    uninfected_dir = tmp_path / "Uninfected"
    uninfected_nested_dir = uninfected_dir / "nested"

    parasitized_dir.mkdir()
    uninfected_dir.mkdir()
    uninfected_nested_dir.mkdir()

    (parasitized_dir / "cell_c.jpeg").write_bytes(b"fixture")
    (uninfected_dir / "cell_a.png").write_bytes(b"fixture")
    (uninfected_dir / "notes.txt").write_bytes(b"fixture")
    (uninfected_nested_dir / "cell_b.JPG").write_bytes(b"fixture")

    discovered_images = discover_images(tmp_path)
    assert discovered_images == [
        (parasitized_dir / "cell_c.jpeg", 1),
        (uninfected_dir / "cell_a.png", 0),
        (uninfected_nested_dir / "cell_b.JPG", 0),
    ]


def test_discover_images_rejects_unexpected_class_directory(
    tmp_path: Path,
) -> None:
    (tmp_path / "Parasitized").mkdir()
    (tmp_path / "Uninfected").mkdir()
    unexpected_dir = tmp_path / "Other"
    unexpected_dir.mkdir()
    (unexpected_dir / "cell_d.png").write_bytes(b"fixture")

    with pytest.raises(ValueError, match="Unexpected class directories.*Other"):
        discover_images(tmp_path)


def test_discover_images_excludes_symlinks_that_escape_class_directories(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    uninfected_dir = dataset_root / "Uninfected"
    external_dir = tmp_path / "external"

    uninfected_dir.mkdir(parents=True)
    external_dir.mkdir()

    external_image = external_dir / "outside.png"
    external_image.write_bytes(b"fixture")

    try:
        (uninfected_dir / "escaped.png").symlink_to(external_image)
        (dataset_root / "Parasitized").symlink_to(
            external_dir,
            target_is_directory=True,
        )
    except OSError as error:
        pytest.skip(f"Symlink creation is unavailable: {error}")

    assert discover_images(dataset_root) == []


def test_validate_image_handles_decodable_and_corrupt_files(
    tmp_path: Path,
) -> None:
    valid_path = tmp_path / "valid.png"
    corrupt_path = tmp_path / "corrupt.png"

    Image.new("RGB", (7, 5)).save(valid_path)

    Image.new("RGB", (64, 64)).save(corrupt_path)
    image_bytes = corrupt_path.read_bytes()
    corrupt_path.write_bytes(image_bytes[: len(image_bytes) // 2])

    valid_result = validate_image(valid_path)
    corrupt_result = validate_image(corrupt_path)

    assert valid_result.is_readable is True
    assert valid_result.width == 7
    assert valid_result.height == 5
    assert valid_result.color_mode == "RGB"

    assert corrupt_result.is_readable is False
    assert corrupt_result.width is None
    assert corrupt_result.height is None
    assert corrupt_result.color_mode is None


def test_validate_image_propagates_permission_error_during_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PermissionDeniedImage:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def load(self) -> None:
            raise PermissionError("simulated permission failure")

    monkeypatch.setattr(
        "malaria_detection.dataset.data.Image.open",
        lambda _path: PermissionDeniedImage(),
    )

    with pytest.raises(
        PermissionError,
        match="simulated permission failure",
    ):
        validate_image(Path("restricted.png"))


def test_validate_image_marks_header_truncated_jpeg_unreadable(
    tmp_path: Path,
) -> None:
    corrupt_path = tmp_path / "Parasitized" / "corrupt.jpeg"
    corrupt_path.parent.mkdir(parents=True)

    Image.new("RGB", (64, 64)).save(corrupt_path, "JPEG")
    img_bytes = corrupt_path.read_bytes()
    corrupt_path.write_bytes(img_bytes[:10])

    result = validate_image(corrupt_path)

    assert result.is_readable is False


def test_validate_image_propagates_io_error_during_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class IoFailureImage:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def load(self) -> None:
            raise OSError(errno.EIO, "simulated I/O failure")

    monkeypatch.setattr(
        "malaria_detection.dataset.data.Image.open",
        lambda _path: IoFailureImage(),
    )

    with pytest.raises(OSError) as error_info:
        validate_image(Path("unavailable.jpeg"))

    assert error_info.value.errno == errno.EIO


def test_load_patient_mapping_parses_official_padded_rows(tmp_path: Path) -> None:
    mapping_path = tmp_path / "patient_mapping.csv"
    mapping_path.write_text(
        "C1P1ThinF,['C1P1ThinF_cell_1.png',"
        " 'C1P1ThinF_cell_2.png'],,,\n"
        "C2P2ThinF,['C2P2ThinF_cell_1.png'],,,,\n",
        encoding="utf-8",
    )

    assert load_patient_mapping(mapping_path) == {
        "C1P1ThinF": (
            "C1P1ThinF_cell_1.png",
            "C1P1ThinF_cell_2.png",
        ),
        "C2P2ThinF": ("C2P2ThinF_cell_1.png",),
    }


def test_load_patient_mapping_rejects_interior_empty_cell_column(
    tmp_path: Path,
) -> None:
    mapping_path = tmp_path / "patient_mapping.csv"
    mapping_path.write_text(
        "C1P1ThinF,['C1P1ThinF_a.png',, 'C1P1ThinF_b.png'],,,\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid cell list"):
        load_patient_mapping(mapping_path)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("C100P61ThinF", "C100P61"),
        ("C47P8thinOriginalOlympusCX21", "C47P8"),
        ("C47P8thin_Original_Motic", "C47P8"),
    ],
)
def test_canonicalize_patient_id_uses_prefix_before_case_insensitive_thin(
    source: str,
    expected: str,
) -> None:
    assert canonicalize_patient_id(source) == expected


@pytest.mark.parametrize("source", ["", "C47P8", "thinOriginal"])
def test_canonicalize_patient_id_rejects_missing_patient_prefix(
    source: str,
) -> None:
    with pytest.raises(ValueError, match="patient identifier"):
        canonicalize_patient_id(source)


def test_index_patient_mapping_merges_c47p8_acquisition_keys() -> None:
    mapping = {
        "C47P8thinOriginalOlympusCX21": (
            "C47P8thinOriginalOlympusCX21_cell_1.png",
        ),
        "C47P8thin_Original_Motic": (
            "C47P8thin_Original_Motic_cell_2.png",
        ),
    }

    assert index_patient_mapping(mapping) == {
        "C47P8thinOriginalOlympusCX21_cell_1.png": "C47P8",
        "C47P8thin_Original_Motic_cell_2.png": "C47P8",
    }


def test_match_images_to_patients_rejects_unmapped_discovered_image(
    tmp_path: Path,
) -> None:
    discovered = [(tmp_path / "Parasitized" / "unknown.png", 1)]

    with pytest.raises(ValueError, match="missing=1.*extra=1"):
        match_images_to_patients(
            discovered,
            {1: {"expected.png": "C1P1"}},
        )


def test_compute_sha256_identifies_exact_duplicate_bytes(tmp_path: Path) -> None:
    first_path = tmp_path / "first.png"
    second_path = tmp_path / "second.png"
    first_path.write_bytes(b"same image bytes")
    second_path.write_bytes(b"same image bytes")

    assert compute_sha256(first_path) == compute_sha256(second_path)


def test_derive_leakage_group_ids_merges_transitive_patient_duplicate_links(
    tmp_path: Path,
) -> None:
    identities = [
        DatasetImageIdentity(tmp_path / "a.png", 1, "PATIENT-A", "hash-1"),
        DatasetImageIdentity(tmp_path / "b.png", 0, "PATIENT-A", "hash-2"),
        DatasetImageIdentity(tmp_path / "c.png", 0, "PATIENT-C", "hash-2"),
        DatasetImageIdentity(tmp_path / "d.png", 0, "PATIENT-D", "hash-4"),
    ]

    group_ids = derive_leakage_group_ids(identities)

    assert group_ids[identities[0].path] == group_ids[identities[1].path]
    assert group_ids[identities[1].path] == group_ids[identities[2].path]
    assert group_ids[identities[2].path] != group_ids[identities[3].path]
