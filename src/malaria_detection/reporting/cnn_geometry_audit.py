"""Audit source geometry and CNN padding using training images only."""

import argparse
import csv
import hashlib
import hmac
import json
import platform
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from importlib import metadata
from pathlib import Path
from typing import cast

import numpy as np

import malaria_detection
from malaria_detection.config import EXPECTED_CLASS_MAPPING, load_config
from malaria_detection.dataset.manifest import (
    fingerprint_manifest,
    fingerprint_split_assignments,
)
from malaria_detection.preprocessing import decode_image

AUDIT_PARTITION = "train"
AUDIT_SCHEMA_VERSION = 1
INFECTED_PATIENT_COHORT = "infected_patient"
HEALTHY_CONTROL_COHORT = "healthy_control"
REQUIRED_MANIFEST_COLUMNS = frozenset(
    {
        "relative_path",
        "class_name",
        "label",
        "canonical_patient_id",
        "sha256",
        "leakage_group_id",
        "width",
        "height",
        "partition",
        "manifest_fingerprint",
        "split_fingerprint",
    }
)

ImageReader = Callable[[Path], bytes]
GeometryRecord = tuple[str, str, str, int, int, float, float, str]


def _sha256_raw_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_lf_normalized_text_file(path: Path) -> str:
    normalized_text = (
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def _filesystem_identity(path: Path) -> tuple[int, int] | None:
    """Return a stable identity for one existing filesystem object."""
    try:
        path_stat = path.stat()
    except FileNotFoundError:
        return None
    return path_stat.st_dev, path_stat.st_ino


def _validate_output_path(
    project_root: Path,
    config_path: Path,
    manifest_path: Path,
    output_path: Path,
) -> None:
    """Reject an output path that aliases any audit input."""
    resolved_root = project_root.resolve()
    resolved_output = output_path.resolve()
    output_identity = _filesystem_identity(resolved_output)
    driver_path = Path(__file__).resolve()
    preprocessing_path = Path(malaria_detection.__file__).resolve().with_name("preprocessing.py")
    static_inputs = {
        "configuration": config_path,
        "manifest": manifest_path,
        "audit driver": driver_path,
        "preprocessing source": preprocessing_path,
    }
    for input_name, input_path in static_inputs.items():
        resolved_input = input_path.resolve()
        if (
            resolved_output == resolved_input
            or output_identity is not None
            and output_identity == _filesystem_identity(resolved_input)
        ):
            raise ValueError(
                f"Audit output path must be distinct from the {input_name} path"
            )

    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if "relative_path" not in frozenset(reader.fieldnames or ()):
            return
        for row in reader:
            image_path = (resolved_root / Path(row["relative_path"])).resolve()
            if (
                resolved_output == image_path
                or output_identity is not None
                and output_identity == _filesystem_identity(image_path)
            ):
                raise ValueError(
                    "Audit output path must be distinct from every manifest image path"
                )


def _powershell_literal(value: object) -> str:
    """Quote one value as a PowerShell single-quoted literal."""
    return "'" + str(value).replace("'", "''") + "'"


def _build_rerun_command(
    project_root: Path,
    config_path: Path,
    manifest_path: Path,
    output_path: Path,
    audit_revision: str,
    preprocessing_implementation_revision: str,
    expected_manifest_fingerprint: str,
    expected_split_fingerprint: str,
) -> str:
    """Return a rerun command using the actual resolved audit arguments."""
    resolved_root = project_root.resolve()
    arguments = (
        ("--project-root", resolved_root),
        ("--config", config_path.resolve()),
        ("--manifest", manifest_path.resolve()),
        ("--output", output_path.resolve()),
        ("--source-revision", audit_revision),
        (
            "--preprocessing-implementation-revision",
            preprocessing_implementation_revision,
        ),
        ("--expected-manifest-fingerprint", expected_manifest_fingerprint),
        ("--expected-split-fingerprint", expected_split_fingerprint),
    )
    serialized_arguments = " ".join(
        f"{name} {_powershell_literal(value)}" for name, value in arguments
    )
    return (
        f"$env:PYTHONPATH = {_powershell_literal(resolved_root / 'src')}; "
        "python -m malaria_detection.reporting.cnn_geometry_audit "
        f"{serialized_arguments}"
    )


def _provenance_path(path: Path, project_root: Path) -> str:
    """Prefer a project-relative provenance path, otherwise retain absolute form."""
    resolved_path = path.resolve()
    try:
        return str(resolved_path.relative_to(project_root.resolve()))
    except ValueError:
        return str(resolved_path)


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(values.min()),
        "p01": float(np.quantile(values, 0.01)),
        "median": float(np.median(values)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def _summarize_rows(rows: list[GeometryRecord]) -> dict[str, object]:
    widths = np.asarray([row[3] for row in rows], dtype=np.float64)
    heights = np.asarray([row[4] for row in rows], dtype=np.float64)
    aspect_ratios = np.asarray([row[5] for row in rows], dtype=np.float64)
    padding_fractions = np.asarray([row[6] for row in rows], dtype=np.float64)
    squareness = 1.0 - padding_fractions

    return {
        "images": len(rows),
        "patients": len({row[2] for row in rows}),
        "source_width_pixels": _distribution(widths),
        "source_height_pixels": _distribution(heights),
        "width_to_height_aspect_ratio": _distribution(aspect_ratios),
        "squareness_min_over_max": _distribution(squareness),
        "cnn_geometric_padding_fraction": _distribution(padding_fractions),
        "orientation_counts": dict(sorted(Counter(row[7] for row in rows).items())),
        "squareness_thresholds": {
            "below_0_90_images": int(np.count_nonzero(squareness < 0.90)),
            "below_0_90_fraction": float(np.mean(squareness < 0.90)),
            "below_0_80_images": int(np.count_nonzero(squareness < 0.80)),
            "below_0_80_fraction": float(np.mean(squareness < 0.80)),
        },
    }


def audit_cnn_geometry(
    manifest_path: Path,
    project_root: Path,
    shared_config: Mapping[str, object],
    cnn_config: Mapping[str, object],
    expected_manifest_fingerprint: str,
    expected_split_fingerprint: str,
    *,
    image_reader: ImageReader = Path.read_bytes,
) -> dict[str, object]:
    """Return authenticated training-only source-geometry evidence."""
    cnn_width = cast(int, cnn_config["width"])
    cnn_height = cast(int, cnn_config["height"])
    if cnn_width != cnn_height:
        raise ValueError("CNN geometry audit requires a square configured output")
    if cast(str, cnn_config["padding_mode"]) != "center_square":
        raise ValueError("CNN geometry audit requires center_square padding")

    resolved_root = project_root.resolve()
    partition_row_counts: Counter[str] = Counter()
    image_reads_by_partition: Counter[str] = Counter()
    manifest_fingerprints: set[str] = set()
    split_fingerprints: set[str] = set()
    opened_relative_paths: list[str] = []
    records: list[GeometryRecord] = []

    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        fieldnames = frozenset(reader.fieldnames or ())
        missing_columns = REQUIRED_MANIFEST_COLUMNS - fieldnames
        if missing_columns:
            raise ValueError(
                "Dataset manifest is missing required CNN-geometry-audit columns: "
                f"{sorted(missing_columns)}"
            )
        rows = list(reader)

    for row in rows:
        partition = row["partition"]
        partition_row_counts[partition] += 1
        manifest_fingerprints.add(row["manifest_fingerprint"])
        split_fingerprints.add(row["split_fingerprint"])

    if len(manifest_fingerprints) != 1:
        raise ValueError("Dataset manifest contains inconsistent manifest fingerprints")
    if len(split_fingerprints) != 1:
        raise ValueError("Dataset manifest contains inconsistent split fingerprints")

    declared_manifest_fingerprint = next(iter(manifest_fingerprints))
    recomputed_manifest_fingerprint = fingerprint_manifest(rows)
    if recomputed_manifest_fingerprint != declared_manifest_fingerprint:
        raise ValueError(
            "Dataset manifest identity does not match its declared manifest fingerprint"
        )
    if not hmac.compare_digest(
        recomputed_manifest_fingerprint,
        expected_manifest_fingerprint,
    ):
        raise ValueError(
            "Dataset manifest identity does not match the trusted expected fingerprint"
        )

    relative_paths = [Path(row["relative_path"]) for row in rows]
    if len(set(relative_paths)) != len(relative_paths):
        raise ValueError("Dataset manifest contains duplicate relative paths")
    split_assignments = {
        Path(row["relative_path"]): row["partition"]
        for row in rows
        if row["partition"] != "excluded"
    }
    declared_split_fingerprint = next(iter(split_fingerprints))
    recomputed_split_fingerprint = fingerprint_split_assignments(split_assignments)
    if recomputed_split_fingerprint != declared_split_fingerprint:
        raise ValueError(
            "Dataset manifest assignments do not match the declared split fingerprint"
        )
    if not hmac.compare_digest(
        recomputed_split_fingerprint,
        expected_split_fingerprint,
    ):
        raise ValueError(
            "Dataset manifest split does not match the trusted expected fingerprint"
        )

    class_names_by_label = {
        label: class_name for class_name, label in EXPECTED_CLASS_MAPPING.items()
    }
    authenticated_class_names: dict[str, str] = {}
    training_labels_by_patient: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        relative_path = row["relative_path"]
        label = int(row["label"])
        try:
            authenticated_class_name = class_names_by_label[label]
        except KeyError as error:
            raise ValueError(
                f"Dataset manifest has an unsupported label for {relative_path}: {label}"
            ) from error
        if row["class_name"] != authenticated_class_name:
            raise ValueError(
                "Dataset manifest class name does not match its authenticated label: "
                f"{relative_path}"
            )
        authenticated_class_names[relative_path] = authenticated_class_name
        if row["partition"] == AUDIT_PARTITION:
            training_labels_by_patient[row["canonical_patient_id"]].add(label)

    patient_cohorts = {
        patient_id: (
            INFECTED_PATIENT_COHORT if 1 in labels else HEALTHY_CONTROL_COHORT
        )
        for patient_id, labels in training_labels_by_patient.items()
    }

    for row in rows:
        partition = row["partition"]
        if partition != AUDIT_PARTITION:
            continue

        relative_path = Path(row["relative_path"])
        image_path = (resolved_root / relative_path).resolve()
        if not image_path.is_relative_to(resolved_root):
            raise ValueError(
                f"Manifest image path escapes the project root: {relative_path}"
            )

        image_bytes = image_reader(image_path)
        image_reads_by_partition[partition] += 1
        actual_sha256 = hashlib.sha256(image_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha256, row["sha256"]):
            raise ValueError(
                f"Training image checksum does not match manifest: {relative_path}"
            )
        decoded_image = decode_image(image_bytes, shared_config)
        recorded_size = (int(row["width"]), int(row["height"]))
        if decoded_image.size != recorded_size:
            raise ValueError(
                "Training image dimensions do not match manifest: "
                f"{relative_path}"
            )

        opened_relative_paths.append(relative_path.as_posix())
        width, height = decoded_image.size
        aspect_ratio = width / height
        squareness = min(width, height) / max(width, height)
        padding_fraction = 1.0 - squareness
        orientation = (
            "square" if width == height else "landscape" if width > height else "portrait"
        )
        records.append(
            (
                authenticated_class_names[row["relative_path"]],
                patient_cohorts[row["canonical_patient_id"]],
                row["canonical_patient_id"],
                width,
                height,
                aspect_ratio,
                padding_fraction,
                orientation,
            )
        )

    if not records:
        raise ValueError("Dataset manifest contains no training-partition images")

    all_partitions = sorted(partition_row_counts)
    opened_path_fingerprint = hashlib.sha256(
        "\n".join(sorted(opened_relative_paths)).encode("utf-8")
    ).hexdigest()

    return {
        "partition": AUDIT_PARTITION,
        "partition_row_counts": dict(sorted(partition_row_counts.items())),
        "image_reads_by_partition": {
            partition: image_reads_by_partition[partition]
            for partition in all_partitions
        },
        "opened_relative_paths_sha256": opened_path_fingerprint,
        "manifest_fingerprint": declared_manifest_fingerprint,
        "expected_manifest_fingerprint": expected_manifest_fingerprint,
        "split_fingerprint": declared_split_fingerprint,
        "expected_split_fingerprint": expected_split_fingerprint,
        "manifest_fingerprint_recomputed": True,
        "split_fingerprint_recomputed": True,
        "training_image_sha256_verified": True,
        "training_image_dimensions_verified": True,
        "class_names_authenticated_by_label": True,
        "patient_cohort_definition": (
            "infected_patient iff the authenticated training rows for that "
            "canonical patient include label 1; otherwise healthy_control"
        ),
        "cnn_output_size": [cnn_width, cnn_height],
        "padding_fraction_definition": (
            "1 - (source_width * source_height) / max(source_width, "
            "source_height)^2; equivalent to 1 - min(width, height) / "
            "max(width, height)"
        ),
        "overall": _summarize_rows(records),
        "by_class": {
            class_name: _summarize_rows(
                [row for row in records if row[0] == class_name]
            )
            for class_name in sorted({row[0] for row in records})
        },
        "by_patient_cohort": {
            cohort: _summarize_rows([row for row in records if row[1] == cohort])
            for cohort in sorted({row[1] for row in records})
        },
    }


def build_cnn_geometry_audit_report(
    project_root: Path,
    config_path: Path,
    manifest_path: Path,
    output_path: Path,
    audit_revision: str,
    preprocessing_implementation_revision: str,
    expected_manifest_fingerprint: str,
    expected_split_fingerprint: str,
) -> dict[str, object]:
    """Build the complete reproducible CNN geometry audit report."""
    if not audit_revision.strip():
        raise ValueError("Audit revision must not be empty")
    if not preprocessing_implementation_revision.strip():
        raise ValueError("Preprocessing implementation revision must not be empty")

    _validate_output_path(
        project_root,
        config_path,
        manifest_path,
        output_path,
    )

    config = load_config(config_path)
    image_config = cast(Mapping[str, object], config["image_preprocessing"])
    shared_config = cast(Mapping[str, object], image_config["shared"])
    cnn_config = cast(Mapping[str, object], image_config["cnn"])
    audit = audit_cnn_geometry(
        manifest_path,
        project_root,
        shared_config,
        cnn_config,
        expected_manifest_fingerprint,
        expected_split_fingerprint,
    )
    driver_path = Path(__file__).resolve()
    preprocessing_path = Path(malaria_detection.__file__).resolve().with_name("preprocessing.py")

    audit.update(
        {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "provenance": {
                "audit_revision": audit_revision,
                "preprocessing_implementation_revision": (
                    preprocessing_implementation_revision
                ),
                "project_root": str(project_root.resolve()),
                "audit_driver": _provenance_path(driver_path, project_root),
                "audit_driver_lf_normalized_sha256": (
                    _sha256_lf_normalized_text_file(driver_path)
                ),
                "preprocessing_source": _provenance_path(
                    preprocessing_path,
                    project_root,
                ),
                "preprocessing_lf_normalized_sha256": (
                    _sha256_lf_normalized_text_file(preprocessing_path)
                ),
                "config_path": _provenance_path(config_path, project_root),
                "config_lf_normalized_sha256": (
                    _sha256_lf_normalized_text_file(config_path)
                ),
                "manifest_path": _provenance_path(manifest_path, project_root),
                "manifest_raw_sha256": _sha256_raw_file(manifest_path),
                "output_path": _provenance_path(output_path, project_root),
                "command": _build_rerun_command(
                    project_root,
                    config_path,
                    manifest_path,
                    output_path,
                    audit_revision,
                    preprocessing_implementation_revision,
                    expected_manifest_fingerprint,
                    expected_split_fingerprint,
                ),
            },
            "environment": {
                "python": platform.python_version(),
                "numpy": metadata.version("numpy"),
                "Pillow": metadata.version("Pillow"),
            },
        }
    )
    return audit


def write_cnn_geometry_audit(
    report: Mapping[str, object],
    output_path: Path,
) -> None:
    """Write a deterministic, human-readable JSON audit artifact."""
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(report, output_file, indent=2, sort_keys=True)
        output_file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit source geometry and CNN padding on training images only.",
    )
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-revision", required=True, dest="audit_revision")
    parser.add_argument("--preprocessing-implementation-revision", required=True)
    parser.add_argument("--expected-manifest-fingerprint", required=True)
    parser.add_argument("--expected-split-fingerprint", required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    config_path = (project_root / args.config).resolve()
    manifest_path = (project_root / args.manifest).resolve()
    output_path = (project_root / args.output).resolve()
    report = build_cnn_geometry_audit_report(
        project_root,
        config_path,
        manifest_path,
        output_path,
        args.audit_revision,
        args.preprocessing_implementation_revision,
        args.expected_manifest_fingerprint,
        args.expected_split_fingerprint,
    )
    write_cnn_geometry_audit(report, output_path)


if __name__ == "__main__":
    main()
