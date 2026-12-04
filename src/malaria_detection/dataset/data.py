import ast
import csv
import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from malaria_detection.config import (
    EXPECTED_CLASS_MAPPING,
    SUPPORTED_IMAGE_EXTENSIONS,
)


@dataclass
class ImageValidationResult:
    is_readable: bool
    width: int | None
    height: int | None
    color_mode: str | None


@dataclass(frozen=True)
class DatasetImageIdentity:
    path: Path
    label: int
    canonical_patient_id: str
    sha256: str


def discover_images(dataset_root: Path) -> list[tuple[Path, int]]:
    discovered_images: list[tuple[Path, int]] = []
    resolved_dataset_root = dataset_root.resolve()
    unexpected_class_directories = sorted(
        path.name
        for path in dataset_root.iterdir()
        if path.is_dir() and path.name not in EXPECTED_CLASS_MAPPING
    )
    if unexpected_class_directories:
        raise ValueError(
            f"Unexpected class directories: {unexpected_class_directories}"
        )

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


def load_patient_mapping(mapping_path: Path) -> dict[str, tuple[str, ...]]:
    """Load an official NLM patient-to-cell mapping file strictly."""
    mapping: dict[str, tuple[str, ...]] = {}

    with mapping_path.open(encoding="utf-8-sig", newline="") as mapping_file:
        for line_number, row in enumerate(csv.reader(mapping_file), start=1):
            if not row or not row[0].strip():
                raise ValueError(
                    f"Patient mapping row {line_number} has no patient identifier"
                )

            patient_key = row[0].strip()
            last_cell_field = len(row)
            while last_cell_field > 1 and row[last_cell_field - 1] == "":
                last_cell_field -= 1
            serialized_cells = ",".join(row[1:last_cell_field])

            try:
                parsed_cells = ast.literal_eval(serialized_cells)
            except (SyntaxError, ValueError) as error:
                raise ValueError(
                    f"Patient mapping row {line_number} has an invalid cell list"
                ) from error

            if (
                not isinstance(parsed_cells, list)
                or not parsed_cells
                or any(
                    not isinstance(cell, str) or not cell.strip()
                    for cell in parsed_cells
                )
            ):
                raise ValueError(
                    f"Patient mapping row {line_number} must contain cell filenames"
                )

            if patient_key in mapping:
                raise ValueError(
                    "Patient mapping contains duplicate patient identifier "
                    f"{patient_key}"
                )

            mapping[patient_key] = tuple(parsed_cells)

    if not mapping:
        raise ValueError("Patient mapping must contain at least one row")

    return mapping


def canonicalize_patient_id(source: str) -> str:
    """Return the stable patient prefix before the first case-insensitive 'thin'."""
    thin_match = re.search("thin", source, flags=re.IGNORECASE)

    if thin_match is None or thin_match.start() == 0:
        raise ValueError(
            f"Cannot derive a canonical patient identifier from {source!r}"
        )

    return source[: thin_match.start()].upper()


def index_patient_mapping(
    mapping: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    """Index one class mapping by filename and validate patient consistency."""
    indexed: dict[str, str] = {}

    for patient_key, cell_filenames in mapping.items():
        canonical_patient_id = canonicalize_patient_id(patient_key)

        for cell_filename in cell_filenames:
            if Path(cell_filename).name != cell_filename:
                raise ValueError(
                    f"Mapped cell must be a filename, not a path: {cell_filename!r}"
                )

            filename_patient_id = canonicalize_patient_id(cell_filename)
            if filename_patient_id != canonical_patient_id:
                raise ValueError(
                    "Mapped cell patient identifier does not match its mapping row: "
                    f"{cell_filename!r}"
                )

            if cell_filename in indexed:
                raise ValueError(
                    f"Patient mapping contains duplicate cell filename {cell_filename}"
                )

            indexed[cell_filename] = canonical_patient_id

    return indexed


def match_images_to_patients(
    discovered_images: Sequence[tuple[Path, int]],
    patient_indexes: Mapping[int, Mapping[str, str]],
) -> dict[Path, str]:
    """Require exact per-class agreement between discovery and official mappings."""
    matched: dict[Path, str] = {}

    for label, patient_index in patient_indexes.items():
        discovered_for_label = {
            image_path.name: image_path
            for image_path, image_label in discovered_images
            if image_label == label
        }
        discovered_names = set(discovered_for_label)
        mapped_names = set(patient_index)
        missing_names = discovered_names - mapped_names
        extra_names = mapped_names - discovered_names

        if missing_names or extra_names:
            raise ValueError(
                "Official patient mapping does not match discovered images for "
                f"label {label}: missing={len(missing_names)}, "
                f"extra={len(extra_names)}"
            )

        for filename, image_path in discovered_for_label.items():
            matched[image_path] = patient_index[filename]

    discovered_labels = {label for _, label in discovered_images}
    if discovered_labels != set(patient_indexes):
        raise ValueError(
            "Patient mapping labels do not match discovered image labels"
        )

    if len(matched) != len(discovered_images):
        raise ValueError("Discovered image filenames must be unique within each class")

    return matched


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file without modifying it."""
    digest = hashlib.sha256()

    with path.open("rb") as source_file:
        while chunk := source_file.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


def derive_leakage_group_ids(
    identities: Sequence[DatasetImageIdentity],
) -> dict[Path, str]:
    """Merge connected patient and exact-byte duplicate relationships."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        first_root, second_root = sorted((left_root, right_root))
        parent[second_root] = first_root

    for identity in identities:
        union(
            f"patient:{identity.canonical_patient_id}",
            f"sha256:{identity.sha256}",
        )

    component_nodes: dict[str, list[str]] = {}
    for node in parent:
        component_nodes.setdefault(find(node), []).append(node)

    component_ids = {
        root: "leakage_"
        + hashlib.sha256("\n".join(sorted(nodes)).encode("utf-8")).hexdigest()
        for root, nodes in component_nodes.items()
    }

    return {
        identity.path: component_ids[
            find(f"patient:{identity.canonical_patient_id}")
        ]
        for identity in identities
    }
