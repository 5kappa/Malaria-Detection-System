from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .config import (
    EXPECTED_CLASS_MAPPING,
    SUPPORTED_IMAGE_EXTENSIONS,
)


@dataclass
class ImageValidationResult:
    is_readable: bool
    width: int | None
    height: int | None
    color_mode: str | None


def discover_images(dataset_root: Path) -> list[tuple[Path, int]]:
    discovered_images: list[tuple[Path, int]] = []
    resolved_dataset_root = dataset_root.resolve()

    for class_name, label in EXPECTED_CLASS_MAPPING.items():
        class_directory = dataset_root / class_name

        if class_directory.is_symlink() or not class_directory.is_dir():
            continue

        resolved_class_directory = class_directory.resolve()

        if not resolved_class_directory.is_relative_to(resolved_dataset_root):
            continue

        for image_path in class_directory.rglob("*"):
            if image_path.is_symlink() or not image_path.is_file():
                continue

            resolved_image_path = image_path.resolve()

            if not resolved_image_path.is_relative_to(resolved_class_directory):
                continue

            if image_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                discovered_images.append((image_path, label))

    return sorted(
        discovered_images,
        key=lambda discovered: discovered[0].as_posix(),
    )


def validate_image(image_path: Path) -> ImageValidationResult:
    unreadable_result = ImageValidationResult(
        is_readable=False,
        width=None,
        height=None,
        color_mode=None,
    )

    try:
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size

            return ImageValidationResult(
                is_readable=True,
                width=width,
                height=height,
                color_mode=image.mode,
            )
    except PermissionError:
        raise
    except UnidentifiedImageError:
        return unreadable_result
    except OSError as error:
        if error.errno is not None:
            raise

        return unreadable_result
