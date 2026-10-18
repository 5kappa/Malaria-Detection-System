import argparse
import csv
import hashlib
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import EXPECTED_CLASS_MAPPING, SUPPORTED_IMAGE_EXTENSIONS, load_config
from .data import (
    DatasetImageIdentity,
    compute_sha256,
    derive_leakage_group_ids,
    discover_images,
    index_patient_mapping,
    load_patient_mapping,
    match_images_to_patients,
    validate_image,
)

MANIFEST_IDENTITY_FIELDS = (
    "relative_path",
    "label",
    "canonical_patient_id",
    "sha256",
    "leakage_group_id",
)
MANIFEST_FIELDS = (
    "relative_path",
    "class_name",
    "label",
    "canonical_patient_id",
    "sha256",
    "duplicate_group_size",
    "leakage_group_id",
    "is_readable",
    "width",
    "height",
    "color_mode",
    "partition",
    "manifest_fingerprint",
    "split_fingerprint",
)


@dataclass(frozen=True)
class ManifestBuildResult:
    rows: tuple[dict[str, Any], ...]
    metadata: dict[str, Any]


def _allocate_group_quotas(
    group_count: int,
    fractions: Mapping[str, float],
) -> dict[str, int]:
    raw_quotas = {
        partition: group_count * fraction
        for partition, fraction in fractions.items()
    }
    quotas = {
        partition: math.floor(raw_quota)
        for partition, raw_quota in raw_quotas.items()
    }
    remaining = group_count - sum(quotas.values())
    partition_order = {partition: index for index, partition in enumerate(fractions)}

    for partition in sorted(
        fractions,
        key=lambda name: (
            -(raw_quotas[name] - quotas[name]),
            partition_order[name],
        ),
    )[:remaining]:
        quotas[partition] += 1

    positive_partitions = [
        partition for partition, fraction in fractions.items() if fraction > 0
    ]
    if group_count >= len(positive_partitions):
        for empty_partition in (
            partition
            for partition in positive_partitions
            if quotas[partition] == 0
        ):
            donor = max(
                positive_partitions,
                key=lambda partition: (quotas[partition], -partition_order[partition]),
            )
            if quotas[donor] <= 1:
                raise ValueError("Unable to preserve cohort representation")
            quotas[donor] -= 1
            quotas[empty_partition] += 1

    return quotas


def assign_leakage_safe_partitions(
    identities: Sequence[DatasetImageIdentity],
    leakage_group_ids: Mapping[Path, str],
    *,
    fractions: Mapping[str, float],
    random_seed: int,
    candidate_count: int = 5000,
) -> dict[Path, str]:
    """Assign whole leakage components while approximating label balance."""
    if not identities:
        raise ValueError("At least one image identity is required")
    if set(fractions) != {"train", "validation", "test"}:
        raise ValueError("Partitions must be train, validation, and test")
    if any(fraction <= 0 for fraction in fractions.values()) or not math.isclose(
        sum(fractions.values()),
        1.0,
    ):
        raise ValueError("Partition fractions must be positive and sum to 1")
    if candidate_count < 1:
        raise ValueError("Candidate count must be positive")

    identity_paths = [identity.path for identity in identities]
    if len(set(identity_paths)) != len(identity_paths):
        raise ValueError("Image identity paths must be unique")
    if set(identity_paths) != set(leakage_group_ids):
        raise ValueError("Every image identity must have one leakage group")
    if any(identity.label not in {0, 1} for identity in identities):
        raise ValueError("Image labels must be 0 or 1")

    group_rows: dict[str, list[DatasetImageIdentity]] = defaultdict(list)
    for identity in identities:
        group_rows[leakage_group_ids[identity.path]].append(identity)

    cohort_groups: dict[str, list[str]] = {"infected": [], "healthy": []}
    for group_id, rows in group_rows.items():
        cohort = "infected" if any(row.label == 1 for row in rows) else "healthy"
        cohort_groups[cohort].append(group_id)

    for cohort, group_ids in cohort_groups.items():
        if len(group_ids) < len(fractions):
            raise ValueError(
                f"Cohort {cohort} has too few leakage groups for all partitions"
            )

    quotas = {
        cohort: _allocate_group_quotas(len(group_ids), fractions)
        for cohort, group_ids in cohort_groups.items()
    }
    label_totals = Counter(identity.label for identity in identities)
    target_label_counts = {
        partition: {
            label: total * fractions[partition]
            for label, total in label_totals.items()
        }
        for partition in fractions
    }

    generator = random.Random(random_seed)
    best_assignment: dict[str, str] | None = None
    best_score: float | None = None

    for _ in range(candidate_count):
        group_assignment: dict[str, str] = {}

        for cohort in ("infected", "healthy"):
            candidates = sorted(cohort_groups[cohort])
            generator.shuffle(candidates)
            offset = 0
            for partition in fractions:
                next_offset = offset + quotas[cohort][partition]
                for group_id in candidates[offset:next_offset]:
                    group_assignment[group_id] = partition
                offset = next_offset

        observed_counts: dict[str, Counter[int]] = {
            partition: Counter() for partition in fractions
        }
        for group_id, rows in group_rows.items():
            partition = group_assignment[group_id]
            observed_counts[partition].update(row.label for row in rows)

        score = sum(
            (
                (
                    observed_counts[partition][label]
                    - target_label_counts[partition][label]
                )
                / max(target_label_counts[partition][label], 1.0)
            )
            ** 2
            for partition in fractions
            for label in label_totals
        )

        if best_score is None or score < best_score:
            best_score = score
            best_assignment = group_assignment

    if best_assignment is None:
        raise RuntimeError("Partition assignment search produced no candidate")

    return {
        identity.path: best_assignment[leakage_group_ids[identity.path]]
        for identity in identities
    }


def fingerprint_manifest(rows: Sequence[Mapping[str, Any]]) -> str:
    """Fingerprint stable dataset identity fields independently of row order."""
    normalized_rows = []
    for row in rows:
        missing_fields = set(MANIFEST_IDENTITY_FIELDS) - set(row)
        if missing_fields:
            raise ValueError(
                f"Manifest row is missing identity fields: {sorted(missing_fields)}"
            )
        normalized_rows.append(
            {
                "relative_path": str(row["relative_path"]),
                "label": int(row["label"]),
                "canonical_patient_id": str(row["canonical_patient_id"]),
                "sha256": str(row["sha256"]),
                "leakage_group_id": str(row["leakage_group_id"]),
            }
        )

    serialized = "\n".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"))
        for row in sorted(
            normalized_rows,
            key=lambda row: str(row["relative_path"]),
        )
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def fingerprint_split_assignments(assignments: Mapping[Path, str]) -> str:
    """Fingerprint fixed path-to-partition assignments independently of order."""
    serialized = "\n".join(
        json.dumps(
            {"relative_path": path.as_posix(), "partition": partition},
            sort_keys=True,
            separators=(",", ":"),
        )
        for path, partition in sorted(
            assignments.items(),
            key=lambda item: item[0].as_posix(),
        )
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def assert_partition_disjointness(rows: Sequence[Mapping[str, Any]]) -> None:
    """Prove that patient, duplicate, and merged groups cross no partition."""
    partitioned_rows = [
        row
        for row in rows
        if row.get("partition") in {"train", "validation", "test"}
    ]

    for field in ("canonical_patient_id", "sha256", "leakage_group_id"):
        partitions_by_value: dict[Any, set[str]] = defaultdict(set)
        for row in partitioned_rows:
            partitions_by_value[row[field]].add(str(row["partition"]))

        crossing_values = [
            value
            for value, partitions in partitions_by_value.items()
            if len(partitions) > 1
        ]
        if crossing_values:
            raise ValueError(
                f"Partition boundary crossed by {field}: {crossing_values[0]!r}"
            )


def build_dataset_manifest(
    *,
    project_root: Path,
    dataset_root: Path,
    mapping_paths: Mapping[int, Path],
    expected_images_by_label: Mapping[int, int],
    fractions: Mapping[str, float],
    random_seed: int,
    verified_baseline_commit: str,
    expected_mapping_entries_by_label: Mapping[int, int] | None = None,
    candidate_count: int = 5000,
) -> ManifestBuildResult:
    """Build the immutable dataset identity and leakage-safe split manifest."""
    if set(mapping_paths) != {0, 1}:
        raise ValueError("Mapping paths must contain labels 0 and 1")
    if set(expected_images_by_label) != {0, 1}:
        raise ValueError("Expected image counts must contain labels 0 and 1")
    if not verified_baseline_commit.strip():
        raise ValueError("Verified baseline commit must be recorded")

    project_root = project_root.resolve()
    dataset_root = dataset_root.resolve()
    discovered_images = discover_images(dataset_root)
    discovered_counts = Counter(label for _, label in discovered_images)
    if discovered_counts != Counter(expected_images_by_label):
        raise ValueError(
            "Discovered image counts do not match the expected dataset: "
            f"observed={dict(discovered_counts)}, "
            f"expected={dict(expected_images_by_label)}"
        )

    loaded_mappings = {
        label: load_patient_mapping(path)
        for label, path in mapping_paths.items()
    }
    if expected_mapping_entries_by_label is not None:
        observed_mapping_entries = {
            label: len(mapping) for label, mapping in loaded_mappings.items()
        }
        if observed_mapping_entries != dict(expected_mapping_entries_by_label):
            raise ValueError(
                "Patient mapping entry counts do not match the official files: "
                f"observed={observed_mapping_entries}, "
                f"expected={dict(expected_mapping_entries_by_label)}"
            )

    patient_indexes = {
        label: index_patient_mapping(mapping)
        for label, mapping in loaded_mappings.items()
    }
    matched_patients = match_images_to_patients(
        discovered_images,
        patient_indexes,
    )

    validations = {}
    identities = []
    for image_path, label in discovered_images:
        validations[image_path] = validate_image(image_path)
        identities.append(
            DatasetImageIdentity(
                path=image_path,
                label=label,
                canonical_patient_id=matched_patients[image_path],
                sha256=compute_sha256(image_path),
            )
        )

    leakage_group_ids = derive_leakage_group_ids(identities)
    readable_identities = [
        identity
        for identity in identities
        if validations[identity.path].is_readable
    ]
    readable_group_ids = {
        identity.path: leakage_group_ids[identity.path]
        for identity in readable_identities
    }
    assignments = assign_leakage_safe_partitions(
        readable_identities,
        readable_group_ids,
        fractions=fractions,
        random_seed=random_seed,
        candidate_count=candidate_count,
    )

    sha256_counts = Counter(identity.sha256 for identity in identities)
    class_names_by_label = {
        label: class_name for class_name, label in EXPECTED_CLASS_MAPPING.items()
    }
    rows: list[dict[str, Any]] = []
    for identity in identities:
        validation = validations[identity.path]
        relative_path = identity.path.resolve().relative_to(project_root).as_posix()
        rows.append(
            {
                "relative_path": relative_path,
                "class_name": class_names_by_label[identity.label],
                "label": identity.label,
                "canonical_patient_id": identity.canonical_patient_id,
                "sha256": identity.sha256,
                "duplicate_group_size": sha256_counts[identity.sha256],
                "leakage_group_id": leakage_group_ids[identity.path],
                "is_readable": validation.is_readable,
                "width": validation.width,
                "height": validation.height,
                "color_mode": validation.color_mode,
                "partition": assignments.get(identity.path, "excluded"),
            }
        )

    manifest_fingerprint = fingerprint_manifest(rows)
    relative_assignments = {
        Path(identity.path.resolve().relative_to(project_root).as_posix()): partition
        for identity in readable_identities
        for partition in (assignments[identity.path],)
    }
    split_fingerprint = fingerprint_split_assignments(relative_assignments)
    for row in rows:
        row["manifest_fingerprint"] = manifest_fingerprint
        row["split_fingerprint"] = split_fingerprint

    rows.sort(key=lambda row: str(row["relative_path"]))
    assert_partition_disjointness(rows)

    canonical_patients = {
        identity.canonical_patient_id for identity in identities
    }
    infected_patients = {
        identity.canonical_patient_id
        for identity in identities
        if identity.label == 1
    }
    exact_duplicate_sizes = [
        count for count in sha256_counts.values() if count > 1
    ]
    partition_counts = {
        partition: {
            "images": sum(row["partition"] == partition for row in rows),
            "uninfected": sum(
                row["partition"] == partition and row["label"] == 0
                for row in rows
            ),
            "parasitized": sum(
                row["partition"] == partition and row["label"] == 1
                for row in rows
            ),
            "leakage_groups": len(
                {
                    row["leakage_group_id"]
                    for row in rows
                    if row["partition"] == partition
                }
            ),
            "canonical_patients": len(
                {
                    row["canonical_patient_id"]
                    for row in rows
                    if row["partition"] == partition
                }
            ),
            "infected_patients": len(
                {
                    row["canonical_patient_id"]
                    for row in rows
                    if row["partition"] == partition
                    and row["canonical_patient_id"] in infected_patients
                }
            ),
            "healthy_controls": len(
                {
                    row["canonical_patient_id"]
                    for row in rows
                    if row["partition"] == partition
                    and row["canonical_patient_id"]
                    in canonical_patients - infected_patients
                }
            ),
        }
        for partition in ("train", "validation", "test", "excluded")
    }
    unsupported_files = [
        path
        for class_name in EXPECTED_CLASS_MAPPING
        for path in (dataset_root / class_name).rglob("*")
        if path.is_file() and path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS
    ]
    unexpected_top_level_entries = sorted(
        path.name
        for path in dataset_root.iterdir()
        if path.name not in EXPECTED_CLASS_MAPPING
    )
    mapping_sources = {
        str(label): {
            "filename": mapping_paths[label].name,
            "sha256": compute_sha256(mapping_paths[label]),
            "mapping_entries": len(loaded_mappings[label]),
            "mapped_cells": len(patient_indexes[label]),
        }
        for label in sorted(mapping_paths)
    }
    readable_widths = [
        validation.width
        for validation in validations.values()
        if validation.is_readable and validation.width is not None
    ]
    readable_heights = [
        validation.height
        for validation in validations.values()
        if validation.is_readable and validation.height is not None
    ]
    readable_color_modes = Counter(
        validation.color_mode
        for validation in validations.values()
        if validation.is_readable and validation.color_mode is not None
    )
    metadata = {
        "schema_version": 1,
        "verified_baseline_commit": verified_baseline_commit,
        "random_seed": random_seed,
        "split_fractions": dict(fractions),
        "partition_candidate_count": candidate_count,
        "image_count": len(rows),
        "images_by_label": dict(sorted(discovered_counts.items())),
        "canonical_patient_count": len(canonical_patients),
        "infected_patient_count": len(infected_patients),
        "healthy_control_count": len(canonical_patients - infected_patients),
        "leakage_group_count": len(set(leakage_group_ids.values())),
        "exact_duplicate_group_count": len(exact_duplicate_sizes),
        "exact_duplicate_image_count": sum(exact_duplicate_sizes),
        "exact_duplicate_excess_count": sum(
            count - 1 for count in exact_duplicate_sizes
        ),
        "corrupt_image_count": sum(
            not validation.is_readable for validation in validations.values()
        ),
        "mapping_missing_image_count": 0,
        "mapping_extra_image_count": 0,
        "unsupported_file_count": len(unsupported_files),
        "unexpected_top_level_entries": unexpected_top_level_entries,
        "source_dimensions": {
            "width": {
                "minimum": min(readable_widths),
                "maximum": max(readable_widths),
                "distinct_values": len(set(readable_widths)),
            },
            "height": {
                "minimum": min(readable_heights),
                "maximum": max(readable_heights),
                "distinct_values": len(set(readable_heights)),
            },
            "color_modes": dict(sorted(readable_color_modes.items())),
        },
        "partition_counts": partition_counts,
        "mapping_sources": mapping_sources,
        "manifest_fingerprint": manifest_fingerprint,
        "split_fingerprint": split_fingerprint,
        "partition_disjointness_verified": True,
        "test_partition_sealed": True,
    }

    return ManifestBuildResult(rows=tuple(rows), metadata=metadata)


def write_manifest_artifacts(
    result: ManifestBuildResult,
    manifest_path: Path,
    metadata_path: Path,
) -> None:
    """Write artifacts without silently redefining an existing sealed split."""
    resolved_manifest_path = manifest_path.resolve()
    resolved_metadata_path = metadata_path.resolve()
    output_paths_collide = (
        resolved_manifest_path == resolved_metadata_path
        or resolved_manifest_path in resolved_metadata_path.parents
        or resolved_metadata_path in resolved_manifest_path.parents
    )
    if (
        not output_paths_collide
        and manifest_path.exists()
        and metadata_path.exists()
    ):
        output_paths_collide = manifest_path.samefile(metadata_path)
    if output_paths_collide:
        raise ValueError(
            "Manifest and metadata must use distinct, non-nested output paths"
        )

    new_manifest_fingerprint = result.metadata.get("manifest_fingerprint")
    row_manifest_fingerprints = {
        row.get("manifest_fingerprint") for row in result.rows
    }
    recomputed_new_manifest_fingerprint = fingerprint_manifest(result.rows)
    if (
        not isinstance(new_manifest_fingerprint, str)
        or not new_manifest_fingerprint
        or row_manifest_fingerprints != {new_manifest_fingerprint}
        or recomputed_new_manifest_fingerprint != new_manifest_fingerprint
    ):
        raise ValueError(
            "New manifest rows and metadata must share their recomputed "
            "manifest fingerprint"
        )

    new_split_fingerprint = result.metadata.get("split_fingerprint")
    row_split_fingerprints = {
        row.get("split_fingerprint") for row in result.rows
    }
    new_paths = [Path(str(row["relative_path"])) for row in result.rows]
    if len(set(new_paths)) != len(new_paths):
        raise ValueError("New manifest contains duplicate relative paths")
    new_assignments = {
        Path(str(row["relative_path"])): str(row["partition"])
        for row in result.rows
        if row["partition"] != "excluded"
    }
    recomputed_new_split_fingerprint = fingerprint_split_assignments(
        new_assignments
    )
    if (
        not isinstance(new_split_fingerprint, str)
        or not new_split_fingerprint
        or row_split_fingerprints != {new_split_fingerprint}
        or recomputed_new_split_fingerprint != new_split_fingerprint
    ):
        raise ValueError(
            "New manifest incoming assignments and metadata must share their "
            "recomputed split fingerprint"
        )

    manifest_exists = manifest_path.exists()
    metadata_exists = metadata_path.exists()
    if manifest_exists != metadata_exists:
        raise ValueError(
            "Sealed manifest and metadata outputs must both exist or both be absent"
        )

    if manifest_exists:
        try:
            existing_metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
            existing_manifest_fingerprint = existing_metadata[
                "manifest_fingerprint"
            ]
            existing_split_fingerprint = existing_metadata["split_fingerprint"]
            with manifest_path.open(
                encoding="utf-8",
                newline="",
            ) as existing_manifest_file:
                existing_rows = list(csv.DictReader(existing_manifest_file))
                existing_row_fingerprints = {
                    row["split_fingerprint"] for row in existing_rows
                }
                existing_row_manifest_fingerprints = {
                    row["manifest_fingerprint"] for row in existing_rows
                }
                existing_paths = [
                    Path(row["relative_path"]) for row in existing_rows
                ]
                existing_assignments = {
                    Path(row["relative_path"]): row["partition"]
                    for row in existing_rows
                    if row["partition"] != "excluded"
                }
                if len(set(existing_paths)) != len(existing_paths):
                    raise ValueError(
                        "Existing manifest contains duplicate relative paths"
                    )
                recomputed_existing_split_fingerprint = (
                    fingerprint_split_assignments(existing_assignments)
                )
                recomputed_existing_manifest_fingerprint = fingerprint_manifest(
                    existing_rows
                )
        except (csv.Error, KeyError, OSError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(
                "Cannot verify the existing sealed manifest artifacts"
            ) from error

        if existing_row_manifest_fingerprints != {
            existing_manifest_fingerprint
        }:
            raise ValueError(
                "Existing manifest CSV and metadata disagree on the sealed "
                "manifest fingerprint"
            )
        if (
            recomputed_existing_manifest_fingerprint
            != existing_manifest_fingerprint
        ):
            raise ValueError(
                "Existing manifest identity does not match the sealed manifest "
                "fingerprint"
            )
        if recomputed_existing_manifest_fingerprint != new_manifest_fingerprint:
            raise ValueError(
                "Refusing to replace sealed manifest fingerprint "
                f"{recomputed_existing_manifest_fingerprint!r} with "
                f"{new_manifest_fingerprint!r}"
            )

        if existing_row_fingerprints != {existing_split_fingerprint}:
            raise ValueError(
                "Existing manifest and metadata disagree on the sealed split "
                "fingerprint"
            )
        if recomputed_existing_split_fingerprint != existing_split_fingerprint:
            raise ValueError(
                "Existing manifest assignments do not match the sealed split "
                "fingerprint"
            )
        if recomputed_existing_split_fingerprint != new_split_fingerprint:
            raise ValueError(
                "Refusing to replace sealed split fingerprint "
                f"{recomputed_existing_split_fingerprint!r} with "
                f"{new_split_fingerprint!r}"
            )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_temporary_path: Path | None = None
    metadata_temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=manifest_path.parent,
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as manifest_file:
            manifest_temporary_path = Path(manifest_file.name)
            writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(result.rows)

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=metadata_path.parent,
            prefix=f".{metadata_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as metadata_file:
            metadata_temporary_path = Path(metadata_file.name)
            metadata_file.write(
                json.dumps(result.metadata, indent=2, sort_keys=True) + "\n"
            )

        manifest_temporary_path.replace(manifest_path)
        metadata_temporary_path.replace(metadata_path)
    finally:
        for temporary_path in (
            manifest_temporary_path,
            metadata_temporary_path,
        ):
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the leakage-safe malaria dataset manifest."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--uninfected-mapping", type=Path, required=True)
    parser.add_argument("--parasitized-mapping", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--verified-baseline-commit", required=True)
    args = parser.parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = args.project_root / config_path
    config = load_config(config_path)
    data_config = config["data"]
    split_config = data_config["split"]
    expected_images_per_class = data_config["expected_images_per_class"]

    result = build_dataset_manifest(
        project_root=args.project_root,
        dataset_root=args.dataset_root,
        mapping_paths={
            0: args.uninfected_mapping,
            1: args.parasitized_mapping,
        },
        expected_images_by_label={
            label: expected_images_per_class
            for label in EXPECTED_CLASS_MAPPING.values()
        },
        expected_mapping_entries_by_label={0: 201, 1: 151},
        fractions={
            "train": split_config["train_fraction"],
            "validation": split_config["validation_fraction"],
            "test": split_config["test_fraction"],
        },
        random_seed=split_config["random_seed"],
        verified_baseline_commit=args.verified_baseline_commit,
    )
    write_manifest_artifacts(
        result,
        args.manifest_output,
        args.metadata_output,
    )
    print(json.dumps(result.metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
