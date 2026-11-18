import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from malaria_detection import artifact_publication
from malaria_detection.artifact_publication import (
    publish_classical_development_artifacts,
    publish_cnn_development_artifact,
)
from malaria_detection.artifacts import (
    DatasetIdentity,
    fingerprint_cnn_transform_configuration,
    load_authenticated_artifact_metadata,
    resolve_trusted_artifact_paths,
)
from malaria_detection.classical_search import SearchCandidate
from malaria_detection.config import load_config
from malaria_detection.manifest import (
    MANIFEST_FIELDS,
    fingerprint_manifest,
    fingerprint_split_assignments,
)


@pytest.fixture
def pipeline_config() -> dict:
    return load_config(Path("configs/pipeline.json"))


def _write_manifest(project_root: Path, config: dict) -> DatasetIdentity:
    rows = [
        {
            "relative_path": "data/train.png",
            "class_name": "Parasitized",
            "label": 1,
            "canonical_patient_id": "patient-train",
            "sha256": "1" * 64,
            "leakage_group_id": "group-train",
            "duplicate_group_size": 1,
            "is_readable": True,
            "width": 12,
            "height": 12,
            "color_mode": "RGB",
            "partition": "train",
        },
        {
            "relative_path": "data/validation.png",
            "class_name": "Uninfected",
            "label": 0,
            "canonical_patient_id": "patient-validation",
            "sha256": "2" * 64,
            "leakage_group_id": "group-validation",
            "duplicate_group_size": 1,
            "is_readable": True,
            "width": 12,
            "height": 12,
            "color_mode": "RGB",
            "partition": "validation",
        },
    ]
    manifest_fingerprint = fingerprint_manifest(rows)
    split_fingerprint = fingerprint_split_assignments(
        {
            Path(str(row["relative_path"])): str(row["partition"])
            for row in rows
        }
    )
    manifest_path = project_root / config["paths"]["manifest_path"]
    manifest_path.parent.mkdir(parents=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(
            {
                **row,
                "manifest_fingerprint": manifest_fingerprint,
                "split_fingerprint": split_fingerprint,
            }
            for row in rows
        )
    manifest_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "manifest_fingerprint": manifest_fingerprint,
                "split_fingerprint": split_fingerprint,
            }
        ),
        encoding="utf-8",
    )
    return DatasetIdentity(manifest_fingerprint, split_fingerprint)


def _write_stability_review(
    project_root: Path,
    checkpoint: Path,
    config: dict,
    dataset_identity: DatasetIdentity,
) -> None:
    review_path = (
        project_root
        / artifact_publication.CNN_STABILITY_REVIEW_RELATIVE_PATH
    )
    review_path.parent.mkdir(parents=True)
    review_path.write_text(
        json.dumps(
            {
                "data_guard": {
                    "test_partition_opened": False,
                    "manifest_fingerprint": dataset_identity.manifest_fingerprint,
                    "split_fingerprint": dataset_identity.split_fingerprint,
                    "cnn_transform_fingerprint": (
                        fingerprint_cnn_transform_configuration(config)
                    ),
                },
                "checkpoint_evidence": [
                    {
                        "seed": 42,
                        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        "weights_only_load_verified": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


class FakePipeline:
    def __init__(
        self,
        model_key: str,
        fit_calls: list[tuple[str, object, object]],
    ) -> None:
        self.model_key = model_key
        self.fit_calls = fit_calls
        self.parameters: dict[str, object] = {}

    def set_params(self, **parameters: object) -> None:
        self.parameters = parameters

    def fit(self, features: object, labels: object) -> None:
        self.fit_calls.append((self.model_key, features, labels))


def test_publish_cnn_development_artifact_writes_artifact_then_metadata(
    tmp_path: Path,
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_identity = _write_manifest(tmp_path, pipeline_config)
    source_model = nn.Sequential(nn.Linear(2, 1))
    source_checkpoint = tmp_path / "seed42.pt"
    torch.save(source_model.state_dict(), source_checkpoint)
    _write_stability_review(
        tmp_path, source_checkpoint, pipeline_config, dataset_identity
    )
    monkeypatch.setattr(
        artifact_publication,
        "build_stage1_model",
        lambda _backbone, *, pretrained: nn.Sequential(nn.Linear(2, 1)),
    )
    real_replace = artifact_publication.os.replace
    committed_destinations: list[Path] = []

    def recording_replace(source: Path, destination: Path) -> None:
        committed_destinations.append(destination)
        real_replace(source, destination)

    monkeypatch.setattr(artifact_publication.os, "replace", recording_replace)

    published_path = publish_cnn_development_artifact(
        source_checkpoint,
        pipeline_config,
        tmp_path,
    )

    paths = resolve_trusted_artifact_paths("cnn", pipeline_config, tmp_path)
    assert published_path == paths.artifact
    assert paths.artifact.read_bytes() == source_checkpoint.read_bytes()
    assert committed_destinations == [paths.artifact, paths.metadata]
    metadata = load_authenticated_artifact_metadata(
        "cnn",
        pipeline_config,
        paths,
        expected_dataset_identity=dataset_identity,
    )
    assert metadata["training_seed"] == 42
    assert metadata["source_checkpoint_role"] == "stability_seed_checkpoint"
    assert metadata["source_review_path"] == (
        "reports/experiments/phase6_cnn_stability_review.json"
    )
    assert metadata["lifecycle"] == pipeline_config["artifacts"]["lifecycle"]
    assert list(paths.artifact.parent.glob(".*.tmp")) == []


def test_publish_cnn_development_artifact_refuses_existing_pair(
    tmp_path: Path,
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_identity = _write_manifest(tmp_path, pipeline_config)
    source_model = nn.Sequential(nn.Linear(2, 1))
    source_checkpoint = tmp_path / "seed42.pt"
    torch.save(source_model.state_dict(), source_checkpoint)
    _write_stability_review(
        tmp_path, source_checkpoint, pipeline_config, dataset_identity
    )
    monkeypatch.setattr(
        artifact_publication,
        "build_stage1_model",
        lambda _backbone, *, pretrained: nn.Sequential(nn.Linear(2, 1)),
    )
    model_directory = tmp_path / "models" / "cnn"
    model_directory.mkdir(parents=True)
    existing_artifact = model_directory / "weights.pt"
    existing_artifact.write_bytes(b"preserve-me")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        publish_cnn_development_artifact(
            source_checkpoint,
            pipeline_config,
            tmp_path,
        )

    assert existing_artifact.read_bytes() == b"preserve-me"


def test_publish_cnn_development_artifact_rejects_unreviewed_checkpoint(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    reviewed_checkpoint = tmp_path / "reviewed.pt"
    unreviewed_checkpoint = tmp_path / "unreviewed.pt"
    torch.save({"weight": torch.zeros(1)}, reviewed_checkpoint)
    torch.save({"weight": torch.ones(1)}, unreviewed_checkpoint)
    dataset_identity = _write_manifest(tmp_path, pipeline_config)
    _write_stability_review(
        tmp_path, reviewed_checkpoint, pipeline_config, dataset_identity
    )

    with pytest.raises(ValueError, match="does not match reviewed seed-42"):
        publish_cnn_development_artifact(
            unreviewed_checkpoint,
            pipeline_config,
            tmp_path,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "manifest_fingerprint",
        "split_fingerprint",
        "cnn_transform_fingerprint",
    ],
)
def test_publish_cnn_rejects_review_identity_mismatch(
    field_name: str,
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    dataset_identity = _write_manifest(tmp_path, pipeline_config)
    checkpoint = tmp_path / "seed42.pt"
    torch.save({"weight": torch.zeros(1)}, checkpoint)
    _write_stability_review(
        tmp_path, checkpoint, pipeline_config, dataset_identity
    )
    review_path = (
        tmp_path / artifact_publication.CNN_STABILITY_REVIEW_RELATIVE_PATH
    )
    review = json.loads(review_path.read_text(encoding="utf-8"))
    review["data_guard"][field_name] = "0" * 64
    review_path.write_text(json.dumps(review), encoding="utf-8")

    with pytest.raises(ValueError, match=field_name):
        publish_cnn_development_artifact(checkpoint, pipeline_config, tmp_path)


def test_publish_cnn_development_artifact_rejects_final_lifecycle(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    pipeline_config["artifacts"]["lifecycle"] = {
        "artifact_role": "final_refit",
        "training_scope": "train_plus_validation",
        "evaluation_evidence_scope": "heldout_test",
        "final_test_evidence_present": True,
    }

    with pytest.raises(ValueError, match="development lifecycle"):
        publish_cnn_development_artifact(
            tmp_path / "missing.pt",
            pipeline_config,
            tmp_path,
        )


def test_publish_classical_development_artifacts_fits_training_rows_only(
    tmp_path: Path,
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_rows = [
        {"relative_path": "train-a.png", "partition": "train"},
        {"relative_path": "train-b.png", "partition": "train"},
        {"relative_path": "validation.png", "partition": "validation"},
        {"relative_path": "test.png", "partition": "test"},
    ]
    split_fingerprint = fingerprint_split_assignments(
        {
            Path(str(row["relative_path"])): str(row["partition"])
            for row in manifest_rows
        }
    )
    manifest_path = tmp_path / pipeline_config["paths"]["manifest_path"]
    manifest_path.parent.mkdir(parents=True)
    manifest_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "manifest_fingerprint": "a" * 64,
                "split_fingerprint": split_fingerprint,
            }
        ),
        encoding="utf-8",
    )
    features = torch.arange(8, dtype=torch.float64).numpy().reshape(4, 2)
    labels = torch.tensor([0, 1, 1, 0]).numpy()
    feature_metadata = {
        "feature_fingerprint": "b" * 64,
        "cache_key": "c" * 64,
        "content_fingerprint": "d" * 64,
    }
    feature_cache = SimpleNamespace(
        features=features,
        labels=labels,
        manifest_ids=tuple(str(row["relative_path"]) for row in manifest_rows),
        metadata=feature_metadata,
    )
    search_results = {
        "manifest_fingerprint": "a" * 64,
        "split_fingerprint": split_fingerprint,
        "feature_fingerprint": "b" * 64,
        "feature_cache_key": "c" * 64,
        "feature_content_fingerprint": "d" * 64,
    }
    candidates = (
        SearchCandidate(
            "gaussian_naive_bayes-06",
            "gaussian_naive_bayes",
            None,
            {"var_smoothing": 1e-7},
        ),
        SearchCandidate(
            "random_forest-22",
            "random_forest",
            None,
            {"n_estimators": 200},
        ),
        SearchCandidate("svm-rbf-12", "svm", "rbf", {"C": 10, "gamma": 0.01}),
    )
    selection_path = tmp_path / "selection.json"
    selection_path.write_text("{}", encoding="utf-8")
    fit_calls: list[tuple[str, object, object]] = []

    monkeypatch.setattr(
        artifact_publication,
        "load_authenticated_manifest_rows",
        lambda *_args: manifest_rows,
    )
    monkeypatch.setattr(
        artifact_publication,
        "load_feature_cache",
        lambda *_args, **_kwargs: feature_cache,
    )
    monkeypatch.setattr(
        artifact_publication,
        "load_classical_search_evidence",
        lambda *_args: search_results,
    )
    monkeypatch.setattr(
        artifact_publication,
        "load_frozen_classical_candidates",
        lambda *_args: candidates,
    )
    monkeypatch.setattr(
        artifact_publication,
        "build_classical_pipeline",
        lambda model_key, *_args, **_kwargs: FakePipeline(model_key, fit_calls),
    )
    monkeypatch.setattr(
        artifact_publication.joblib,
        "dump",
        lambda pipeline, path, **_kwargs: path.write_bytes(
            pipeline.model_key.encode()
        ),
    )

    records = publish_classical_development_artifacts(
        tmp_path,
        pipeline_config,
        search_results_path=tmp_path / "search.json",
        search_checksum_path=tmp_path / "search.sha256",
        selection_path=selection_path,
        selection_checksum_path=tmp_path / "selection.sha256",
    )

    assert [call[0] for call in fit_calls] == list(
        artifact_publication.CLASSICAL_MODEL_ORDER
    )
    for _model_key, fitted_features, fitted_labels in fit_calls:
        assert fitted_features.tolist() == features[:2].tolist()
        assert fitted_labels.tolist() == labels[:2].tolist()
    assert all(record["fit_record_count"] == 2 for record in records)
    assert all(record["validation_rows_fit"] == 0 for record in records)
    assert all(record["test_rows_fit"] == 0 for record in records)
