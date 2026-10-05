import errno
from pathlib import Path

import pytest
from PIL import Image

from malaria_detection.data import (
    discover_images,
    validate_image,
)


def test_discover_images_recursively_finds_only_supported_class_images(
    tmp_path: Path,
) -> None:
    parasitized_dir = tmp_path / "Parasitized"
    uninfected_dir = tmp_path / "Uninfected"
    uninfected_nested_dir = uninfected_dir / "nested"
    other_dir = tmp_path / "Other"

    parasitized_dir.mkdir()
    uninfected_dir.mkdir()
    uninfected_nested_dir.mkdir()
    other_dir.mkdir()

    (parasitized_dir / "cell_c.jpeg").write_bytes(b"fixture")
    (uninfected_dir / "cell_a.png").write_bytes(b"fixture")
    (uninfected_dir / "notes.txt").write_bytes(b"fixture")
    (uninfected_nested_dir / "cell_b.JPG").write_bytes(b"fixture")
    (other_dir / "cell_d.png").write_bytes(b"fixture")

    discovered_images = discover_images(tmp_path)
    assert discovered_images == [
        (parasitized_dir / "cell_c.jpeg", 1),
        (uninfected_dir / "cell_a.png", 0),
        (uninfected_nested_dir / "cell_b.JPG", 0),
    ]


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
        "malaria_detection.data.Image.open",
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
        "malaria_detection.data.Image.open",
        lambda _path: IoFailureImage(),
    )

    with pytest.raises(OSError) as error_info:
        validate_image(Path("unavailable.jpeg"))

    assert error_info.value.errno == errno.EIO
