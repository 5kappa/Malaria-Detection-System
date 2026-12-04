import csv
import sys
from pathlib import Path

import pytest
from PIL import Image

import malaria_detection.dataset.manifest as manifest_module
from malaria_detection.dataset.data import DatasetImageIdentity
from malaria_detection.dataset.manifest import (
    MANIFEST_FIELDS,
    ManifestBuildResult,
    assert_partition_disjointness,
    assign_leakage_safe_partitions,
    build_dataset_manifest,
    fingerprint_manifest,
    fingerprint_split_assignments,
    write_manifest_artifacts,
)


def _manifest_result(
    partition: str,
    *,
    sha256: str = "image-sha256",
) -> ManifestBuildResult:
    relative_path = "data/raw/cell_images/Uninfected/example.png"
    split_fingerprint = fingerprint_split_assignments(
        {Path(relative_path): partition}
    )
    row = {
        "relative_path": relative_path,
        "class_name": "Uninfected",
        "label": 0,
        "canonical_patient_id": "C1P1",
        "sha256": sha256,
        "duplicate_group_size": 1,
        "leakage_group_id": "leakage-group",
        "is_readable": True,
        "width": 4,
        "height": 4,
        "color_mode": "RGB",
        "partition": partition,
        "manifest_fingerprint": "",
        "split_fingerprint": split_fingerprint,
    }
    manifest_fingerprint = fingerprint_manifest([row])
    row["manifest_fingerprint"] = manifest_fingerprint
    assert set(row) == set(MANIFEST_FIELDS)
    return ManifestBuildResult(
        rows=(row,),
        metadata={
            "manifest_fingerprint": manifest_fingerprint,
            "split_fingerprint": split_fingerprint,
            "test_partition_sealed": True,
        },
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


def test_manifest_command_reads_dataset_settings_from_validated_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_build_arguments: dict[str, object] = {}
    config_path = tmp_path / "configs" / "pipeline.json"

    def fake_load_config(path: Path) -> dict[str, object]:
        assert path == config_path
        return {
            "data": {
                "expected_images_per_class": 12,
                "split": {
                    "train_fraction": 0.60,
                    "validation_fraction": 0.20,
                    "test_fraction": 0.20,
                    "random_seed": 17,
                }
            }
        }

    def fake_build_dataset_manifest(**kwargs: object) -> ManifestBuildResult:
        captured_build_arguments.update(kwargs)
        return ManifestBuildResult(rows=(), metadata={})

    monkeypatch.setattr(manifest_module, "load_config", fake_load_config)
    monkeypatch.setattr(
        manifest_module,
        "build_dataset_manifest",
        fake_build_dataset_manifest,
    )
    monkeypatch.setattr(manifest_module, "write_manifest_artifacts", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "manifest",
            "--project-root",
            str(tmp_path),
            "--dataset-root",
            "dataset",
            "--uninfected-mapping",
            "uninfected.csv",
            "--parasitized-mapping",
            "parasitized.csv",
            "--manifest-output",
            "manifest.csv",
            "--metadata-output",
            "manifest.json",
            "--verified-baseline-commit",
            "baseline-sha",
        ],
    )

    manifest_module.main()

    assert captured_build_arguments["fractions"] == {
        "train": 0.60,
        "validation": 0.20,
        "test": 0.20,
    }
    assert captured_build_arguments["random_seed"] == 17
    assert captured_build_arguments["expected_images_by_label"] == {0: 12, 1: 12}
    assert "expected_mapping_entries_by_label" not in captured_build_arguments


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


def test_write_manifest_artifacts_refuses_to_replace_different_sealed_split(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "dataset_manifest.csv"
    metadata_path = tmp_path / "dataset_manifest.json"
    original_result = _manifest_result("train")
    write_manifest_artifacts(original_result, manifest_path, metadata_path)
    original_manifest = manifest_path.read_bytes()
    original_metadata = metadata_path.read_bytes()

    with pytest.raises(ValueError, match="sealed split fingerprint"):
        write_manifest_artifacts(
            _manifest_result("test"),
            manifest_path,
            metadata_path,
        )

    assert manifest_path.read_bytes() == original_manifest
    assert metadata_path.read_bytes() == original_metadata


@pytest.mark.parametrize(
    "metadata_path_parts",
    [(), ("nested", "..")],
    ids=["identical", "normalized-equivalent"],
)
def test_write_manifest_artifacts_rejects_colliding_output_paths(
    tmp_path: Path,
    metadata_path_parts: tuple[str, ...],
) -> None:
    artifact_path = tmp_path / "dataset_manifest"
    metadata_path = tmp_path.joinpath(*metadata_path_parts, artifact_path.name)

    with pytest.raises(ValueError, match="distinct.*output paths"):
        write_manifest_artifacts(
            _manifest_result("train"),
            artifact_path,
            metadata_path,
        )

    assert not artifact_path.exists()


@pytest.mark.parametrize(
    ("manifest_parts", "metadata_parts"),
    [
        (("artifact",), ("artifact", "metadata.json")),
        (("artifact", "manifest.csv"), ("artifact",)),
    ],
    ids=["manifest-ancestor", "metadata-ancestor"],
)
def test_write_manifest_artifacts_rejects_nested_output_paths(
    tmp_path: Path,
    manifest_parts: tuple[str, ...],
    metadata_parts: tuple[str, ...],
) -> None:
    manifest_path = tmp_path.joinpath(*manifest_parts)
    metadata_path = tmp_path.joinpath(*metadata_parts)

    with pytest.raises(ValueError, match="non-nested output paths"):
        write_manifest_artifacts(
            _manifest_result("train"),
            manifest_path,
            metadata_path,
        )

    assert not (tmp_path / "artifact").exists()


def test_write_manifest_artifacts_allows_matching_sealed_split(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "dataset_manifest.csv"
    metadata_path = tmp_path / "dataset_manifest.json"
    result = _manifest_result("train")

    write_manifest_artifacts(result, manifest_path, metadata_path)
    write_manifest_artifacts(result, manifest_path, metadata_path)

    with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
        rows = list(csv.DictReader(manifest_file))
    assert rows[0]["split_fingerprint"] == result.metadata["split_fingerprint"]


def test_write_manifest_artifacts_refuses_changed_manifest_identity(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "dataset_manifest.csv"
    metadata_path = tmp_path / "dataset_manifest.json"
    original_result = _manifest_result("train")
    write_manifest_artifacts(original_result, manifest_path, metadata_path)
    original_manifest = manifest_path.read_bytes()
    original_metadata = metadata_path.read_bytes()

    with pytest.raises(ValueError, match="sealed manifest fingerprint"):
        write_manifest_artifacts(
            _manifest_result("train", sha256="changed-image-sha256"),
            manifest_path,
            metadata_path,
        )

    assert manifest_path.read_bytes() == original_manifest
    assert metadata_path.read_bytes() == original_metadata


def test_write_manifest_artifacts_recomputes_incoming_split_fingerprint(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "dataset_manifest.csv"
    metadata_path = tmp_path / "dataset_manifest.json"
    original_result = _manifest_result("train")
    write_manifest_artifacts(original_result, manifest_path, metadata_path)
    original_manifest = manifest_path.read_bytes()
    original_metadata = metadata_path.read_bytes()
    changed_row = dict(original_result.rows[0])
    changed_row["partition"] = "test"
    changed_result = ManifestBuildResult(
        rows=(changed_row,),
        metadata=original_result.metadata,
    )

    with pytest.raises(ValueError, match="incoming assignments.*split fingerprint"):
        write_manifest_artifacts(
            changed_result,
            manifest_path,
            metadata_path,
        )

    assert manifest_path.read_bytes() == original_manifest
    assert metadata_path.read_bytes() == original_metadata


def test_write_manifest_artifacts_recomputes_existing_manifest_fingerprint(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "dataset_manifest.csv"
    metadata_path = tmp_path / "dataset_manifest.json"
    result = _manifest_result("train")
    write_manifest_artifacts(result, manifest_path, metadata_path)

    with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
        rows = list(csv.DictReader(manifest_file))
    rows[0]["sha256"] = "tampered-image-sha256"
    with manifest_path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tampered_manifest = manifest_path.read_bytes()
    original_metadata = metadata_path.read_bytes()

    with pytest.raises(ValueError, match="identity.*manifest fingerprint"):
        write_manifest_artifacts(result, manifest_path, metadata_path)

    assert manifest_path.read_bytes() == tampered_manifest
    assert metadata_path.read_bytes() == original_metadata


def test_write_manifest_artifacts_recomputes_existing_split_fingerprint(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "dataset_manifest.csv"
    metadata_path = tmp_path / "dataset_manifest.json"
    result = _manifest_result("train")
    write_manifest_artifacts(result, manifest_path, metadata_path)

    with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
        rows = list(csv.DictReader(manifest_file))
    rows[0]["partition"] = "test"
    with manifest_path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tampered_manifest = manifest_path.read_bytes()
    original_metadata = metadata_path.read_bytes()

    with pytest.raises(ValueError, match="assignments.*split fingerprint"):
        write_manifest_artifacts(result, manifest_path, metadata_path)

    assert manifest_path.read_bytes() == tampered_manifest
    assert metadata_path.read_bytes() == original_metadata


def test_write_manifest_artifacts_ignores_excluded_rows_in_split_fingerprint(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "dataset_manifest.csv"
    metadata_path = tmp_path / "dataset_manifest.json"
    base_result = _manifest_result("train")
    excluded_row = dict(base_result.rows[0])
    excluded_row["relative_path"] = (
        "data/raw/cell_images/Uninfected/corrupt.png"
    )
    excluded_row["partition"] = "excluded"
    rows = [dict(base_result.rows[0]), excluded_row]
    manifest_fingerprint = fingerprint_manifest(rows)
    for row in rows:
        row["manifest_fingerprint"] = manifest_fingerprint
    result = ManifestBuildResult(
        rows=tuple(rows),
        metadata={
            **base_result.metadata,
            "manifest_fingerprint": manifest_fingerprint,
        },
    )

    write_manifest_artifacts(result, manifest_path, metadata_path)
    write_manifest_artifacts(result, manifest_path, metadata_path)


def test_write_manifest_artifacts_refuses_incomplete_existing_outputs(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "dataset_manifest.csv"
    metadata_path = tmp_path / "dataset_manifest.json"
    manifest_path.write_text("existing sealed content\n", encoding="utf-8")

    with pytest.raises(ValueError, match="both exist or both be absent"):
        write_manifest_artifacts(
            _manifest_result("train"),
            manifest_path,
            metadata_path,
        )

    assert manifest_path.read_text(encoding="utf-8") == "existing sealed content\n"
    assert not metadata_path.exists()
