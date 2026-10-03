from pathlib import Path
from .config import (
    EXPECTED_CLASS_MAPPING,
    SUPPORTED_IMAGE_EXTENSIONS,
)


def discover_images(dataset_root: Path) -> list[tuple[Path, int]]:
    discovered_images: list[tuple[Path, int]] = []

    for class_name, label in EXPECTED_CLASS_MAPPING.items():
        class_directory = dataset_root / class_name

        for image_path in class_directory.rglob("*"):
            image_suffix = image_path.suffix.lower()

            if image_path.is_file() and image_suffix in SUPPORTED_IMAGE_EXTENSIONS:
                discovered_images.append((image_path, label))

    return sorted(
        discovered_images,
        key=lambda discovered: discovered[0].as_posix(),
    )
