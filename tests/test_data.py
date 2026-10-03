import pytest
from pathlib import Path
from malaria_detection.data import discover_images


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
