from __future__ import annotations

import json
from pathlib import Path

import pytest

from malaria_detection.dataset.folds import (
    build_training_fold_assignments,
    load_fold_artifacts,
    write_fold_artifacts,
)
from malaria_detection.dataset.manifest import (
    fingerprint_manifest,
    fingerprint_split_assignments,
)


def _cross_validation_config() -> dict[str, object]:
    return {
        "data_scope": "training_partition",
        "strategy": "StratifiedGroupKFold",
        "group_key": "leakage_group_id",
        "folds": 5,
        "shuffle": True,
        "random_seed": 42,
    }


def _manifest_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group_index in range(10):
        label = group_index % 2
        rows.append(
            {
                "relative_path": f"data/raw/train-{group_index}.png",
                "label": label,
                "canonical_patient_id": f"patient-{group_index}",
                "sha256": f"{group_index + 1:064x}",
                "leakage_group_id": f"group-{group_index}",
                "partition": "train",
            }
        )

    rows.extend(
        [
            {
                "relative_path": "data/raw/train-shared-group.png",
                "label": 0,
                "canonical_patient_id": "patient-0",
                "sha256": f"{100:064x}",
                "leakage_group_id": "group-0",
                "partition": "train",
            },
            {
                "relative_path": "data/raw/validation.png",
                "label": 1,
                "canonical_patient_id": "validation-patient",
                "sha256": f"{101:064x}",
                "leakage_group_id": "validation-group",
                "partition": "validation",
            },
            {
                "relative_path": "data/raw/test.png",
                "label": 0,
                "canonical_patient_id": "test-patient",
                "sha256": f"{102:064x}",
                "leakage_group_id": "test-group",
                "partition": "test",
            },
        ]
    )
    return rows


def _sealed_manifest_rows() -> tuple[list[dict[str, object]], str, str]:
    rows = _manifest_rows()
    manifest_fingerprint = fingerprint_manifest(rows)
    split_fingerprint = fingerprint_split_assignments(
        {
            Path(str(row["relative_path"])): str(row["partition"])
            for row in rows
        }
    )
    for row in rows:
        row["manifest_fingerprint"] = manifest_fingerprint
        row["split_fingerprint"] = split_fingerprint
    return rows, manifest_fingerprint, split_fingerprint


def test_build_training_fold_assignments_is_deterministic_and_group_safe() -> None:
    rows = _manifest_rows()

    first = build_training_fold_assignments(rows, _cross_validation_config())
    second = build_training_fold_assignments(rows, _cross_validation_config())

    expected_training_ids = {
        str(row["relative_path"])
        for row in rows
        if row["partition"] == "train"
    }
    assert first == second
    assert set(first) == expected_training_ids
    assert set(first.values()) == set(range(5))
    assert first["data/raw/train-0.png"] == first[
        "data/raw/train-shared-group.png"
    ]
    assert "data/raw/validation.png" not in first
    assert "data/raw/test.png" not in first


def test_build_training_fold_assignments_requires_enough_leakage_groups() -> None:
    rows = _manifest_rows()[:4]

    with pytest.raises(
        ValueError,
        match="at least 5 distinct leakage groups; found 4",
    ):
        build_training_fold_assignments(rows, _cross_validation_config())


def test_fold_artifacts_round_trip_with_manifest_bound_identity(tmp_path) -> None:
    rows, manifest_fingerprint, split_fingerprint = _sealed_manifest_rows()
    assignments_path = tmp_path / "training_folds.csv"
    metadata_path = tmp_path / "training_folds.json"

    metadata = write_fold_artifacts(
        assignments_path,
        metadata_path,
        rows,
        _cross_validation_config(),
        expected_manifest_fingerprint=manifest_fingerprint,
        expected_split_fingerprint=split_fingerprint,
        created_at_utc="2026-10-27T00:00:00+00:00",
    )
    loaded = load_fold_artifacts(
        assignments_path,
        metadata_path,
        expected_manifest_rows=rows,
        cross_validation_config=_cross_validation_config(),
        expected_manifest_fingerprint=manifest_fingerprint,
        expected_split_fingerprint=split_fingerprint,
    )

    assert loaded.assignments == build_training_fold_assignments(
        rows,
        _cross_validation_config(),
    )
    assert loaded.metadata == metadata
    assert metadata["record_count"] == 11
    assert metadata["fold_count"] == 5


def test_write_fold_artifacts_rejects_incomplete_existing_pair(tmp_path) -> None:
    rows, manifest_fingerprint, split_fingerprint = _sealed_manifest_rows()
    assignments_path = tmp_path / "training_folds.csv"
    assignments_path.write_text("relative_path,fold\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="must both exist or both be absent",
    ):
        write_fold_artifacts(
            assignments_path,
            tmp_path / "training_folds.json",
            rows,
            _cross_validation_config(),
            expected_manifest_fingerprint=manifest_fingerprint,
            expected_split_fingerprint=split_fingerprint,
        )


def test_load_fold_artifacts_rejects_tampered_assignment(tmp_path) -> None:
    rows, manifest_fingerprint, split_fingerprint = _sealed_manifest_rows()
    assignments_path = tmp_path / "training_folds.csv"
    metadata_path = tmp_path / "training_folds.json"
    write_fold_artifacts(
        assignments_path,
        metadata_path,
        rows,
        _cross_validation_config(),
        expected_manifest_fingerprint=manifest_fingerprint,
        expected_split_fingerprint=split_fingerprint,
    )
    contents = assignments_path.read_text(encoding="utf-8")
    assignments_path.write_text(contents.replace(",0\n", ",4\n", 1), encoding="utf-8")

    with pytest.raises(ValueError):
        load_fold_artifacts(
            assignments_path,
            metadata_path,
            expected_manifest_rows=rows,
            cross_validation_config=_cross_validation_config(),
            expected_manifest_fingerprint=manifest_fingerprint,
            expected_split_fingerprint=split_fingerprint,
        )


def test_load_fold_artifacts_rejects_tampered_metadata_identity(tmp_path) -> None:
    rows, manifest_fingerprint, split_fingerprint = _sealed_manifest_rows()
    assignments_path = tmp_path / "training_folds.csv"
    metadata_path = tmp_path / "training_folds.json"
    write_fold_artifacts(
        assignments_path,
        metadata_path,
        rows,
        _cross_validation_config(),
        expected_manifest_fingerprint=manifest_fingerprint,
        expected_split_fingerprint=split_fingerprint,
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["manifest_fingerprint"] = "f" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="stale for the expected manifest"):
        load_fold_artifacts(
            assignments_path,
            metadata_path,
            expected_manifest_rows=rows,
            cross_validation_config=_cross_validation_config(),
            expected_manifest_fingerprint=manifest_fingerprint,
            expected_split_fingerprint=split_fingerprint,
        )
