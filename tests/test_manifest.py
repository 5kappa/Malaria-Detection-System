import csv
from pathlib import Path

import pytest
from PIL import Image

from malaria_detection.data import DatasetImageIdentity
from malaria_detection.manifest import (
    assign_leakage_safe_partitions,
    assert_partition_disjointness,
    build_dataset_manifest,
    fingerprint_manifest,
    fingerprint_split_assignments,
    write_manifest_artifacts,
)


def _partition_fixture() -> tuple[
    list[DatasetImageIdentity],
    dict[Path, str],
]:
    identities: list[DatasetImageIdentity] = []
    leakage_group_ids: dict[Path, str] = {}

    for patient_number in range(20):
        patient_id = f"INFECTED-{patient_number:02d}"
        group_id = f"group-infected-{patient_number:02d}"
        for label in (0, 1):
            path = Path(f"{patient_id}-{label}.png")
            identities.append(
                DatasetImageIdentity(
                    path,
                    label,
                    patient_id,
                    f"sha-{patient_id}-{label}",
                )
            )
            leakage_group_ids[path] = group_id

    for patient_number in range(20):
        patient_id = f"HEALTHY-{patient_number:02d}"
        path = Path(f"{patient_id}-0.png")
        identities.append(
            DatasetImageIdentity(path, 0, patient_id, f"sha-{patient_id}-0")
        )
        leakage_group_ids[path] = f"group-healthy-{patient_number:02d}"

    return identities, leakage_group_ids


def test_assign_partitions_is_deterministic_and_keeps_groups_disjoint() -> None:
    identities, leakage_group_ids = _partition_fixture()

    first = assign_leakage_safe_partitions(
        identities,
        leakage_group_ids,
        fractions={"train": 0.70, "validation": 0.15, "test": 0.15},
        random_seed=42,
    )
    second = assign_leakage_safe_partitions(
        list(reversed(identities)),
        leakage_group_ids,
        fractions={"train": 0.70, "validation": 0.15, "test": 0.15},
        random_seed=42,
    )

    assert first == second
    for group_id in set(leakage_group_ids.values()):
        group_partitions = {
            first[path]
            for path, path_group_id in leakage_group_ids.items()
            if path_group_id == group_id
        }
        assert len(group_partitions) == 1


def test_assign_partitions_preserves_infected_and_healthy_representation() -> None:
    identities, leakage_group_ids = _partition_fixture()

    assignments = assign_leakage_safe_partitions(
        identities,
        leakage_group_ids,
        fractions={"train": 0.70, "validation": 0.15, "test": 0.15},
        random_seed=42,
    )

    for partition in ("train", "validation", "test"):
        partition_rows = [
            identity
            for identity in identities
            if assignments[identity.path] == partition
        ]
        assert any(identity.label == 1 for identity in partition_rows)
        assert any(
            identity.canonical_patient_id.startswith("HEALTHY-")
            for identity in partition_rows
        )


def test_manifest_and_split_fingerprints_are_order_independent() -> None:
    rows = [
        {
            "relative_path": "data/raw/b.png",
            "label": 1,
            "canonical_patient_id": "P2",
            "sha256": "hash-b",
            "leakage_group_id": "group-b",
        },
        {
            "relative_path": "data/raw/a.png",
            "label": 0,
            "canonical_patient_id": "P1",
            "sha256": "hash-a",
            "leakage_group_id": "group-a",
        },
    ]
    assignments = {
        Path("data/raw/b.png"): "test",
        Path("data/raw/a.png"): "train",
    }

    assert fingerprint_manifest(rows) == fingerprint_manifest(list(reversed(rows)))
    assert fingerprint_split_assignments(assignments) == (
        fingerprint_split_assignments(dict(reversed(list(assignments.items()))))
    )


def test_build_dataset_manifest_writes_fingerprinted_disjoint_source_of_truth(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "data" / "raw" / "cell_images"
    parasitized_dir = dataset_root / "Parasitized"
    uninfected_dir = dataset_root / "Uninfected"
    parasitized_dir.mkdir(parents=True)
    uninfected_dir.mkdir()
    parasitized_mapping: list[tuple[str, list[str]]] = []
    uninfected_mapping: list[tuple[str, list[str]]] = []

    for patient_number in range(3):
        patient_key = f"C{patient_number}P{patient_number}ThinF"
        positive_name = f"{patient_key}_positive.png"
        negative_name = f"{patient_key}_negative.png"
        Image.new("RGB", (4, 4), (patient_number, 0, 1)).save(
            parasitized_dir / positive_name
        )
        Image.new("RGB", (4, 4), (patient_number, 1, 0)).save(
            uninfected_dir / negative_name
        )
        parasitized_mapping.append((patient_key, [positive_name]))
        uninfected_mapping.append((patient_key, [negative_name]))

    for patient_number in range(3, 6):
        patient_key = f"C{patient_number}P{patient_number}ThinF"
        negative_name = f"{patient_key}_negative.png"
        Image.new("RGB", (4, 4), (patient_number, 1, 0)).save(
            uninfected_dir / negative_name
        )
        uninfected_mapping.append((patient_key, [negative_name]))

    parasitized_mapping_path = tmp_path / "parasitized.csv"
    uninfected_mapping_path = tmp_path / "uninfected.csv"
    parasitized_mapping_path.write_text(
        "".join(f"{key},{cells!r},,,\n" for key, cells in parasitized_mapping),
        encoding="utf-8",
    )
    uninfected_mapping_path.write_text(
        "".join(f"{key},{cells!r},,,\n" for key, cells in uninfected_mapping),
        encoding="utf-8",
    )

    result = build_dataset_manifest(
        project_root=tmp_path,
        dataset_root=dataset_root,
        mapping_paths={
            0: uninfected_mapping_path,
            1: parasitized_mapping_path,
        },
        expected_images_by_label={0: 6, 1: 3},
        fractions={"train": 0.70, "validation": 0.15, "test": 0.15},
        random_seed=42,
        candidate_count=50,
        verified_baseline_commit="baseline-sha",
    )

    assert len(result.rows) == 9
    assert result.metadata["image_count"] == 9
    assert result.metadata["corrupt_image_count"] == 0
    assert result.metadata["verified_baseline_commit"] == "baseline-sha"
    assert result.metadata["source_dimensions"] == {
        "width": {"minimum": 4, "maximum": 4, "distinct_values": 1},
        "height": {"minimum": 4, "maximum": 4, "distinct_values": 1},
        "color_modes": {"RGB": 9},
    }
    assert {row["partition"] for row in result.rows} == {
        "train",
        "validation",
        "test",
    }
    assert len({row["manifest_fingerprint"] for row in result.rows}) == 1
    assert len({row["split_fingerprint"] for row in result.rows}) == 1
    for partition in ("train", "validation", "test"):
        assert result.metadata["partition_counts"][partition][
            "infected_patients"
        ]
        assert result.metadata["partition_counts"][partition]["healthy_controls"]
    assert_partition_disjointness(result.rows)

    manifest_path = tmp_path / "data" / "interim" / "dataset_manifest.csv"
    metadata_path = tmp_path / "data" / "interim" / "dataset_manifest.json"
    write_manifest_artifacts(result, manifest_path, metadata_path)

    assert manifest_path.is_file()
    assert metadata_path.is_file()
    with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
        serialized_rows = list(csv.DictReader(manifest_file))
    assert fingerprint_manifest(serialized_rows) == result.metadata[
        "manifest_fingerprint"
    ]


def test_assert_partition_disjointness_rejects_patient_crossing() -> None:
    rows = [
        {
            "relative_path": "a.png",
            "canonical_patient_id": "P1",
            "sha256": "hash-a",
            "leakage_group_id": "group-a",
            "partition": "train",
        },
        {
            "relative_path": "b.png",
            "canonical_patient_id": "P1",
            "sha256": "hash-b",
            "leakage_group_id": "group-b",
            "partition": "test",
        },
    ]

    with pytest.raises(ValueError, match="canonical_patient_id"):
        assert_partition_disjointness(rows)
