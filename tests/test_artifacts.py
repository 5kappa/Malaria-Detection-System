import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from torch import nn

from malaria_detection import artifacts
from malaria_detection.artifacts import (
    ArtifactPaths,
    DatasetIdentity,
    configured_artifact_paths,
    fingerprint_cnn_transform_configuration,
    load_authenticated_artifact_metadata,
    load_authenticated_dataset_identity,
    load_authenticated_split_fingerprint,
    load_trusted_cnn_model,
    load_trusted_gaussian_naive_bayes_pipeline,
    load_trusted_random_forest_pipeline,
    load_trusted_svm_pipeline,
    resolve_trusted_artifact_paths,
)
from malaria_detection.classical.feature_cache import fingerprint_feature_configuration
from malaria_detection.classical.registry import build_classical_pipeline
from malaria_detection.config import load_config
from malaria_detection.dataset.manifest import (
    MANIFEST_FIELDS,
    fingerprint_manifest,
    fingerprint_split_assignments,
)
from malaria_detection.finalization.final_refit import FinalRefitPlan

SPLIT_FINGERPRINT = "a" * 64
MANIFEST_FINGERPRINT = "b" * 64
DATASET_IDENTITY = DatasetIdentity(
    manifest_fingerprint=MANIFEST_FINGERPRINT,
    split_fingerprint=SPLIT_FINGERPRINT,
)
FINAL_REFIT_PLAN = FinalRefitPlan(
    fit_rows=(
        {"relative_path": "train.png", "partition": "train"},
        {"relative_path": "validation.png", "partition": "validation"},
    ),
    training_record_count=1,
    validation_record_count=1,
    test_record_count=1,
    excluded_record_count=0,
    fit_ids_sha256="c" * 64,
)


@pytest.fixture
def pipeline_config() -> dict:
    return load_config(Path("configs/pipeline.json"))


def _valid_metadata(model_key: str, pipeline_config: dict) -> dict:
    registry_entry = pipeline_config["artifacts"]["registry"][model_key]
    model_config = pipeline_config["models"][model_key]
    metadata = {
        "schema_version": registry_entry["metadata_schema_version"],
        "artifact_sha256": hashlib.sha256(b"").hexdigest(),
        "artifact_type": registry_entry["artifact_type"],
        "model_key": model_key,
        "display_name": model_config["display_name"],
        "classes": ["Uninfected", "Parasitized"],
        "positive_class": "Parasitized",
        "manifest_fingerprint": MANIFEST_FINGERPRINT,
        "split_fingerprint": SPLIT_FINGERPRINT,
        "score_type": model_config["score"]["type"],
        "decision_boundary": model_config["score"]["decision_boundary"],
        "lifecycle": pipeline_config["artifacts"]["lifecycle"],
    }
    if registry_entry["model_family"] == "classical":
        selections = {
            "gaussian_naive_bayes": (
                "gaussian_naive_bayes-06",
                None,
                {"var_smoothing": 1e-7},
            ),
            "random_forest": (
                "random_forest-22",
                None,
                {
                    "class_weight": None,
                    "max_depth": 30,
                    "max_features": None,
                    "min_samples_leaf": 2,
                    "min_samples_split": 5,
                    "n_estimators": 200,
                },
            ),
            "svm": ("svm-rbf-12", "rbf", {"C": 10, "gamma": 0.01}),
        }
        candidate_id, svm_branch, hyperparameters = selections[model_key]
        metadata.update(
            {
                "feature_schema_version": registry_entry["compatibility"][
                    "feature_schema_version"
                ],
                "feature_fingerprint": fingerprint_feature_configuration(
                    pipeline_config["image_preprocessing"]["shared"],
                    pipeline_config["image_preprocessing"]["classical"],
                    pipeline_config["features"],
                ),
                "expected_feature_count": pipeline_config["features"][
                    "total_values"
                ],
                "candidate_id": candidate_id,
                "svm_branch": svm_branch,
                "hyperparameters": hyperparameters,
            }
        )
    if model_key == "cnn":
        cnn_config = pipeline_config["image_preprocessing"]["cnn"]
        metadata.update(
            {
                "backbone": "efficientnet_b0",
                "pretrained_weight_identifier": (
                    "EfficientNet_B0_Weights.IMAGENET1K_V1"
                ),
                "output_logits": 1,
                "transform_fingerprint": fingerprint_cnn_transform_configuration(
                    pipeline_config
                ),
                "input_tensor_shape": [
                    3,
                    cnn_config["height"],
                    cnn_config["width"],
                ],
                "training_seed": 42,
                "source_checkpoint_role": "stability_seed_checkpoint",
                "source_checkpoint_sha256": hashlib.sha256(b"").hexdigest(),
            }
        )
    return metadata


def _artifact_paths(tmp_path: Path, metadata: object) -> ArtifactPaths:
    artifact_path = tmp_path / "pipeline.joblib"
    metadata_path = tmp_path / "metadata.json"
    artifact_path.touch()
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return ArtifactPaths(artifact=artifact_path, metadata=metadata_path)


def test_metadata_authentication_accepts_explicit_final_lifecycle_profile(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    metadata = _valid_metadata("gaussian_naive_bayes", pipeline_config)
    metadata["lifecycle"] = pipeline_config["artifacts"]["lifecycle_profiles"][
        "final_refit_pending_test"
    ]
    metadata.update(
        {
            "fit_scope": "train_plus_validation",
            "fit_ids_sha256": FINAL_REFIT_PLAN.fit_ids_sha256,
            "fit_record_count": 2,
            "training_rows_fit": 1,
            "validation_rows_fit": 1,
            "test_rows_fit": 0,
        }
    )
    paths = _artifact_paths(tmp_path, metadata)

    loaded = load_authenticated_artifact_metadata(
        "gaussian_naive_bayes",
        pipeline_config,
        paths,
        expected_dataset_identity=DATASET_IDENTITY,
        lifecycle_profile="final_refit_pending_test",
        expected_final_refit_plan=FINAL_REFIT_PLAN,
    )

    assert loaded["lifecycle"]["training_scope"] == "train_plus_validation"


def test_metadata_authentication_rejects_lifecycle_profile_mismatch(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    paths = _artifact_paths(
        tmp_path,
        _valid_metadata("gaussian_naive_bayes", pipeline_config),
    )

    with pytest.raises(ValueError, match="lifecycle.*does not match"):
        load_authenticated_artifact_metadata(
            "gaussian_naive_bayes",
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
            lifecycle_profile="final_refit_pending_test",
            expected_final_refit_plan=FINAL_REFIT_PLAN,
        )


def test_final_metadata_authentication_rejects_test_rows_fit(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    metadata = _valid_metadata("gaussian_naive_bayes", pipeline_config)
    metadata["lifecycle"] = pipeline_config["artifacts"]["lifecycle_profiles"][
        "final_refit_pending_test"
    ]
    metadata.update(
        {
            "fit_scope": "train_plus_validation",
            "fit_ids_sha256": FINAL_REFIT_PLAN.fit_ids_sha256,
            "fit_record_count": 2,
            "training_rows_fit": 1,
            "validation_rows_fit": 1,
            "test_rows_fit": 1,
        }
    )
    paths = _artifact_paths(tmp_path, metadata)

    with pytest.raises(ValueError, match="test_rows_fit.*does not match"):
        load_authenticated_artifact_metadata(
            "gaussian_naive_bayes",
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
            lifecycle_profile="final_refit_pending_test",
            expected_final_refit_plan=FINAL_REFIT_PLAN,
        )


def _write_authenticated_manifest(
    project_root: Path,
    pipeline_config: dict,
    *,
    train_class_name: str = "Parasitized",
    train_label: int = 1,
) -> str:
    rows = [
        {
            "relative_path": "data/train.png",
            "class_name": train_class_name,
            "label": train_label,
            "canonical_patient_id": "patient-train",
            "sha256": "1" * 64,
            "leakage_group_id": "group-train",
            "duplicate_group_size": 1,
            "is_readable": True,
            "width": 2,
            "height": 2,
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
            "width": 2,
            "height": 2,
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
    manifest_path = project_root / pipeline_config["paths"]["manifest_path"]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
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
    return split_fingerprint


def _write_gaussian_naive_bayes_artifact(
    project_root: Path,
    pipeline_config: dict,
    artifact: object,
    split_fingerprint: str,
) -> Path:
    return _write_classical_artifact(
        project_root,
        pipeline_config,
        "gaussian_naive_bayes",
        artifact,
        split_fingerprint,
    )


def _write_classical_artifact(
    project_root: Path,
    pipeline_config: dict,
    model_key: str,
    artifact: object,
    split_fingerprint: str,
) -> Path:
    model_directory = project_root / "models" / model_key
    model_directory.mkdir(parents=True)
    artifact_path = model_directory / "pipeline.joblib"
    joblib.dump(artifact, artifact_path)
    metadata = _valid_metadata(model_key, pipeline_config)
    metadata["artifact_sha256"] = hashlib.sha256(
        artifact_path.read_bytes()
    ).hexdigest()
    metadata["split_fingerprint"] = split_fingerprint
    manifest_metadata_path = (
        project_root / pipeline_config["paths"]["manifest_path"]
    ).with_suffix(".json")
    metadata["manifest_fingerprint"] = json.loads(
        manifest_metadata_path.read_text(encoding="utf-8")
    )["manifest_fingerprint"]
    (model_directory / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    return artifact_path


def _write_cnn_artifact(
    project_root: Path,
    pipeline_config: dict,
    state_dict: object,
    split_fingerprint: str,
) -> Path:
    model_directory = project_root / "models" / "cnn"
    model_directory.mkdir(parents=True)
    artifact_path = model_directory / "weights.pt"
    torch.save(state_dict, artifact_path)
    metadata = _valid_metadata("cnn", pipeline_config)
    metadata["artifact_sha256"] = hashlib.sha256(
        artifact_path.read_bytes()
    ).hexdigest()
    metadata["source_checkpoint_sha256"] = metadata["artifact_sha256"]
    metadata["split_fingerprint"] = split_fingerprint
    manifest_metadata_path = (
        project_root / pipeline_config["paths"]["manifest_path"]
    ).with_suffix(".json")
    metadata["manifest_fingerprint"] = json.loads(
        manifest_metadata_path.read_text(encoding="utf-8")
    )["manifest_fingerprint"]
    (model_directory / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    return artifact_path


def test_resolve_trusted_artifact_paths_returns_fixed_existing_pair(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    model_directory = tmp_path / "models" / "gaussian_naive_bayes"
    model_directory.mkdir(parents=True)
    artifact_path = model_directory / "pipeline.joblib"
    metadata_path = model_directory / "metadata.json"
    artifact_path.touch()
    metadata_path.touch()

    resolved = resolve_trusted_artifact_paths(
        "gaussian_naive_bayes",
        pipeline_config,
        tmp_path,
    )

    assert resolved.artifact == artifact_path.resolve()
    assert resolved.metadata == metadata_path.resolve()


def test_resolve_trusted_artifact_paths_rejects_unknown_model(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    with pytest.raises(ValueError, match="Unknown artifact model key"):
        resolve_trusted_artifact_paths(
            "logistic_regression",
            pipeline_config,
            tmp_path,
        )


def test_resolve_trusted_artifact_paths_rejects_incomplete_pair(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    model_directory = tmp_path / "models" / "cnn"
    model_directory.mkdir(parents=True)
    (model_directory / "weights.pt").touch()

    with pytest.raises(FileNotFoundError, match="metadata.json"):
        resolve_trusted_artifact_paths("cnn", pipeline_config, tmp_path)


def test_resolve_trusted_artifact_paths_rejects_models_directory_escape(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    pipeline_config["paths"]["models_dir"] = "../external-models"

    with pytest.raises(ValueError, match="Models directory"):
        resolve_trusted_artifact_paths(
            "gaussian_naive_bayes",
            pipeline_config,
            tmp_path,
        )


def test_configured_artifact_paths_separates_development_and_final_profiles(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    development = configured_artifact_paths(
        "cnn",
        pipeline_config,
        tmp_path,
    )
    pending = configured_artifact_paths(
        "cnn",
        pipeline_config,
        tmp_path,
        lifecycle_profile="final_refit_pending_test",
    )
    evaluated = configured_artifact_paths(
        "cnn",
        pipeline_config,
        tmp_path,
        lifecycle_profile="final_evaluated",
    )

    assert development.artifact == tmp_path / "models/cnn/weights.pt"
    assert pending.artifact == tmp_path / "models/final/cnn/weights.pt"
    assert evaluated == pending


def test_configured_artifact_paths_rejects_unknown_lifecycle_profile(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    with pytest.raises(ValueError, match="Unknown artifact lifecycle profile"):
        configured_artifact_paths(
            "cnn",
            pipeline_config,
            tmp_path,
            lifecycle_profile="final_best_test_checkpoint",
        )


def test_load_authenticated_artifact_metadata_accepts_matching_identity(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    metadata = _valid_metadata("svm", pipeline_config)
    paths = _artifact_paths(tmp_path, metadata)

    loaded = load_authenticated_artifact_metadata(
        "svm",
        pipeline_config,
        paths,
        expected_dataset_identity=DATASET_IDENTITY,
    )

    assert loaded == metadata


@pytest.mark.parametrize(
    ("field_name", "mismatched_value"),
    [
        ("schema_version", 1),
        ("artifact_type", "pytorch_state_dict_weights_only"),
        ("model_key", "svm"),
        ("classes", ["Parasitized", "Uninfected"]),
        ("positive_class", "Uninfected"),
        ("manifest_fingerprint", "0" * 64),
        ("split_fingerprint", "0" * 64),
        ("score_type", "decision_margin"),
        ("decision_boundary", 0.5),
        (
            "lifecycle",
            {
                "artifact_role": "final_refit",
                "training_scope": "train_plus_validation",
                "evaluation_evidence_scope": "heldout_test",
                "final_test_evidence_present": True,
            },
        ),
    ],
)
def test_load_authenticated_artifact_metadata_rejects_identity_mismatch(
    field_name: str,
    mismatched_value: object,
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    model_key = "gaussian_naive_bayes"
    metadata = _valid_metadata(model_key, pipeline_config)
    metadata[field_name] = mismatched_value
    paths = _artifact_paths(tmp_path, metadata)

    with pytest.raises(ValueError, match=field_name):
        load_authenticated_artifact_metadata(
            model_key,
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


def test_load_authenticated_artifact_metadata_rejects_missing_identity_field(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    metadata = _valid_metadata("cnn", pipeline_config)
    del metadata["classes"]
    paths = _artifact_paths(tmp_path, metadata)

    with pytest.raises(ValueError, match="classes"):
        load_authenticated_artifact_metadata(
            "cnn",
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


def test_load_authenticated_artifact_metadata_rejects_non_dictionary_json(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    paths = _artifact_paths(tmp_path, [])

    with pytest.raises(TypeError, match="dictionary"):
        load_authenticated_artifact_metadata(
            "random_forest",
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


def test_load_authenticated_artifact_metadata_rejects_malformed_json(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    paths = _artifact_paths(tmp_path, {})
    paths.metadata.write_text("{not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="valid UTF-8 JSON"):
        load_authenticated_artifact_metadata(
            "random_forest",
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


def test_load_authenticated_artifact_metadata_rejects_changed_artifact_bytes(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    model_key = "cnn"
    metadata = _valid_metadata(model_key, pipeline_config)
    paths = _artifact_paths(tmp_path, metadata)
    paths.artifact.write_bytes(b"changed after metadata publication")

    with pytest.raises(ValueError, match="Artifact bytes"):
        load_authenticated_artifact_metadata(
            model_key,
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


@pytest.mark.parametrize("invalid_sha256", ["short", "z" * 64, 123])
def test_load_authenticated_artifact_metadata_rejects_invalid_artifact_hash(
    invalid_sha256: object,
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    model_key = "cnn"
    metadata = _valid_metadata(model_key, pipeline_config)
    metadata["artifact_sha256"] = invalid_sha256
    paths = _artifact_paths(tmp_path, metadata)

    with pytest.raises(ValueError, match="SHA-256"):
        load_authenticated_artifact_metadata(
            model_key,
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


@pytest.mark.parametrize(
    ("field_name", "mismatched_value"),
    [
        ("feature_schema_version", 2),
        ("feature_fingerprint", "0" * 64),
        ("expected_feature_count", 1837),
    ],
)
def test_load_authenticated_classical_metadata_rejects_feature_mismatch(
    field_name: str,
    mismatched_value: object,
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    model_key = "random_forest"
    metadata = _valid_metadata(model_key, pipeline_config)
    metadata[field_name] = mismatched_value
    paths = _artifact_paths(tmp_path, metadata)

    with pytest.raises(ValueError, match=field_name):
        load_authenticated_artifact_metadata(
            model_key,
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


def test_load_authenticated_classical_metadata_recomputes_feature_fingerprint(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    model_key = "svm"
    metadata = _valid_metadata(model_key, pipeline_config)
    paths = _artifact_paths(tmp_path, metadata)
    pipeline_config["features"]["hog"]["orientations"] = 8

    with pytest.raises(ValueError, match="feature_fingerprint"):
        load_authenticated_artifact_metadata(
            model_key,
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


def test_load_authenticated_classical_metadata_requires_feature_identity_fields(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    model_key = "gaussian_naive_bayes"
    metadata = _valid_metadata(model_key, pipeline_config)
    del metadata["feature_fingerprint"]
    paths = _artifact_paths(tmp_path, metadata)

    with pytest.raises(ValueError, match="feature_fingerprint"):
        load_authenticated_artifact_metadata(
            model_key,
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


def test_load_authenticated_split_fingerprint_recomputes_persisted_assignment(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    expected = _write_authenticated_manifest(tmp_path, pipeline_config)

    assert (
        load_authenticated_split_fingerprint(pipeline_config, tmp_path) == expected
    )


def test_load_authenticated_dataset_identity_returns_manifest_and_split(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    expected_split = _write_authenticated_manifest(tmp_path, pipeline_config)
    manifest_metadata_path = (
        tmp_path / pipeline_config["paths"]["manifest_path"]
    ).with_suffix(".json")
    expected_manifest = json.loads(
        manifest_metadata_path.read_text(encoding="utf-8")
    )["manifest_fingerprint"]

    assert load_authenticated_dataset_identity(
        pipeline_config, tmp_path
    ) == DatasetIdentity(expected_manifest, expected_split)


def test_load_authenticated_split_fingerprint_rejects_changed_assignment(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    _write_authenticated_manifest(tmp_path, pipeline_config)
    manifest_path = tmp_path / pipeline_config["paths"]["manifest_path"]
    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest_path.write_text(
        manifest_text.replace(",validation,", ",test,"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="split assignments"):
        load_authenticated_split_fingerprint(pipeline_config, tmp_path)


def test_load_trusted_gaussian_naive_bayes_pipeline_returns_fitted_pipeline(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = build_classical_pipeline(
        "gaussian_naive_bayes",
        pipeline_config,
    )
    pipeline.set_params(classifier__var_smoothing=1e-7)
    features = np.zeros((4, pipeline_config["features"]["total_values"]))
    labels = np.asarray([0, 1, 0, 1])
    pipeline.fit(features, labels)
    _write_gaussian_naive_bayes_artifact(
        tmp_path,
        pipeline_config,
        pipeline,
        split_fingerprint,
    )

    loaded = load_trusted_gaussian_naive_bayes_pipeline(
        pipeline_config,
        tmp_path,
    )

    assert isinstance(loaded, Pipeline)
    assert loaded.n_features_in_ == 1838
    assert loaded.classes_.tolist() == [0, 1]


def test_loader_rejects_changed_manifest_with_unchanged_split(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = build_classical_pipeline("gaussian_naive_bayes", pipeline_config)
    pipeline.set_params(classifier__var_smoothing=1e-7)
    features = np.zeros((4, pipeline_config["features"]["total_values"]))
    pipeline.fit(features, np.asarray([0, 1, 0, 1]))
    _write_gaussian_naive_bayes_artifact(
        tmp_path,
        pipeline_config,
        pipeline,
        split_fingerprint,
    )

    rewritten_split = _write_authenticated_manifest(
        tmp_path,
        pipeline_config,
        train_class_name="Uninfected",
        train_label=0,
    )

    assert rewritten_split == split_fingerprint
    with pytest.raises(ValueError, match="manifest_fingerprint"):
        load_trusted_gaussian_naive_bayes_pipeline(pipeline_config, tmp_path)


def test_load_trusted_gaussian_naive_bayes_pipeline_rejects_non_pipeline(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    _write_gaussian_naive_bayes_artifact(
        tmp_path,
        pipeline_config,
        {"not": "a pipeline"},
        split_fingerprint,
    )

    with pytest.raises(TypeError, match="must contain a Pipeline"):
        load_trusted_gaussian_naive_bayes_pipeline(pipeline_config, tmp_path)


def test_load_trusted_gaussian_naive_bayes_pipeline_rejects_unfitted_pipeline(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = build_classical_pipeline(
        "gaussian_naive_bayes",
        pipeline_config,
    )
    _write_gaussian_naive_bayes_artifact(
        tmp_path,
        pipeline_config,
        pipeline,
        split_fingerprint,
    )

    with pytest.raises(ValueError, match="must be fitted"):
        load_trusted_gaussian_naive_bayes_pipeline(pipeline_config, tmp_path)


def test_load_trusted_gaussian_naive_bayes_pipeline_rejects_wrong_structure(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = Pipeline([("classifier", GaussianNB())])
    features = np.zeros((4, pipeline_config["features"]["total_values"]))
    pipeline.fit(features, np.asarray([0, 1, 0, 1]))
    _write_gaussian_naive_bayes_artifact(
        tmp_path,
        pipeline_config,
        pipeline,
        split_fingerprint,
    )

    with pytest.raises(ValueError, match="scaler then classifier"):
        load_trusted_gaussian_naive_bayes_pipeline(pipeline_config, tmp_path)


def test_load_trusted_random_forest_pipeline_returns_unscaled_fitted_pipeline(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = build_classical_pipeline(
        "random_forest",
        pipeline_config,
    )
    pipeline.set_params(
        classifier__class_weight=None,
        classifier__max_depth=30,
        classifier__max_features=None,
        classifier__min_samples_leaf=2,
        classifier__min_samples_split=5,
        classifier__n_estimators=200,
    )
    features = np.zeros((4, pipeline_config["features"]["total_values"]))
    pipeline.fit(features, np.asarray([0, 1, 0, 1]))
    _write_classical_artifact(
        tmp_path,
        pipeline_config,
        "random_forest",
        pipeline,
        split_fingerprint,
    )

    loaded = load_trusted_random_forest_pipeline(pipeline_config, tmp_path)

    assert list(loaded.named_steps) == ["classifier"]
    assert isinstance(loaded.named_steps["classifier"], RandomForestClassifier)
    assert loaded.n_features_in_ == 1838
    assert loaded.classes_.tolist() == [0, 1]


def test_load_trusted_random_forest_pipeline_rejects_scaled_structure(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(n_estimators=1, random_state=42),
            ),
        ]
    )
    features = np.zeros((4, pipeline_config["features"]["total_values"]))
    pipeline.fit(features, np.asarray([0, 1, 0, 1]))
    _write_classical_artifact(
        tmp_path,
        pipeline_config,
        "random_forest",
        pipeline,
        split_fingerprint,
    )

    with pytest.raises(ValueError, match="only the unscaled classifier"):
        load_trusted_random_forest_pipeline(pipeline_config, tmp_path)


def test_load_trusted_random_forest_pipeline_rejects_unfitted_pipeline(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = Pipeline(
        [("classifier", RandomForestClassifier(n_estimators=1, random_state=42))]
    )
    _write_classical_artifact(
        tmp_path,
        pipeline_config,
        "random_forest",
        pipeline,
        split_fingerprint,
    )

    with pytest.raises(ValueError, match="must be fitted"):
        load_trusted_random_forest_pipeline(pipeline_config, tmp_path)


def test_load_trusted_svm_pipeline_returns_frozen_rbf_candidate(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = build_classical_pipeline("svm", pipeline_config, svm_branch="rbf")
    pipeline.set_params(classifier__C=10, classifier__gamma=0.01)
    features = np.zeros((4, pipeline_config["features"]["total_values"]))
    pipeline.fit(features, np.asarray([0, 1, 0, 1]))
    _write_classical_artifact(
        tmp_path,
        pipeline_config,
        "svm",
        pipeline,
        split_fingerprint,
    )

    loaded = load_trusted_svm_pipeline(pipeline_config, tmp_path)

    classifier = loaded.named_steps["classifier"]
    assert isinstance(classifier, SVC)
    assert classifier.kernel == "rbf"
    assert classifier.C == 10
    assert classifier.gamma == 0.01
    assert classifier.probability is False


@pytest.mark.parametrize(
    ("field_name", "mismatched_value"),
    [
        ("candidate_id", "svm-rbf-16"),
        ("svm_branch", "linear"),
        ("hyperparameters", {"C": 100, "gamma": 0.01}),
    ],
)
def test_load_authenticated_svm_metadata_rejects_nonselected_candidate(
    field_name: str,
    mismatched_value: object,
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    metadata = _valid_metadata("svm", pipeline_config)
    metadata[field_name] = mismatched_value
    paths = _artifact_paths(tmp_path, metadata)

    with pytest.raises(ValueError, match=field_name):
        load_authenticated_artifact_metadata(
            "svm",
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


def test_load_trusted_svm_pipeline_rejects_linear_search_branch(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LinearSVC(dual="auto")),
        ]
    )
    features = np.zeros((4, pipeline_config["features"]["total_values"]))
    pipeline.fit(features, np.asarray([0, 1, 0, 1]))
    _write_classical_artifact(
        tmp_path,
        pipeline_config,
        "svm",
        pipeline,
        split_fingerprint,
    )

    with pytest.raises(TypeError, match="frozen RBF SVC"):
        load_trusted_svm_pipeline(pipeline_config, tmp_path)


def test_load_trusted_svm_pipeline_rejects_different_rbf_parameters(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    pipeline = build_classical_pipeline("svm", pipeline_config, svm_branch="rbf")
    pipeline.set_params(classifier__C=100, classifier__gamma=0.01)
    features = np.zeros((4, pipeline_config["features"]["total_values"]))
    pipeline.fit(features, np.asarray([0, 1, 0, 1]))
    _write_classical_artifact(
        tmp_path,
        pipeline_config,
        "svm",
        pipeline,
        split_fingerprint,
    )

    with pytest.raises(ValueError, match="svm-rbf-12"):
        load_trusted_svm_pipeline(pipeline_config, tmp_path)


@pytest.mark.parametrize(
    ("field_name", "mismatched_value"),
    [
        ("backbone", "resnet50"),
        ("output_logits", 2),
        ("transform_fingerprint", "0" * 64),
        ("input_tensor_shape", [3, 224, 224]),
    ],
)
def test_load_authenticated_cnn_metadata_rejects_incompatible_identity(
    field_name: str,
    mismatched_value: object,
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    metadata = _valid_metadata("cnn", pipeline_config)
    metadata[field_name] = mismatched_value
    paths = _artifact_paths(tmp_path, metadata)

    with pytest.raises(ValueError, match=field_name):
        load_authenticated_artifact_metadata(
            "cnn",
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


@pytest.mark.parametrize(
    ("field_name", "mismatched_value", "error_match"),
    [
        ("training_seed", 43, "seed 42"),
        ("source_checkpoint_role", "final_refit", "stability seed checkpoint"),
        ("source_checkpoint_sha256", "1" * 64, "checksum"),
    ],
)
def test_load_authenticated_cnn_metadata_rejects_false_development_provenance(
    field_name: str,
    mismatched_value: object,
    error_match: str,
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    metadata = _valid_metadata("cnn", pipeline_config)
    metadata[field_name] = mismatched_value
    paths = _artifact_paths(tmp_path, metadata)

    with pytest.raises(ValueError, match=error_match):
        load_authenticated_artifact_metadata(
            "cnn",
            pipeline_config,
            paths,
            expected_dataset_identity=DATASET_IDENTITY,
        )


def test_load_trusted_cnn_model_reconstructs_offline_on_cpu(
    tmp_path: Path,
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    source_model = nn.Sequential(nn.Linear(2, 1))
    _write_cnn_artifact(
        tmp_path,
        pipeline_config,
        source_model.state_dict(),
        split_fingerprint,
    )
    observed: dict[str, object] = {}

    def fake_build_stage1_model(backbone: str, *, pretrained: bool) -> nn.Module:
        observed["backbone"] = backbone
        observed["pretrained"] = pretrained
        return nn.Sequential(nn.Linear(2, 1))

    monkeypatch.setattr(artifacts, "build_stage1_model", fake_build_stage1_model)

    loaded = load_trusted_cnn_model(pipeline_config, tmp_path)

    assert observed == {"backbone": "efficientnet_b0", "pretrained": False}
    assert loaded.training is False
    assert all(parameter.device.type == "cpu" for parameter in loaded.parameters())
    for name, value in source_model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)


def test_load_trusted_cnn_model_rejects_incompatible_state_dictionary(
    tmp_path: Path,
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    _write_cnn_artifact(
        tmp_path,
        pipeline_config,
        {"wrong.weight": torch.zeros((1, 2))},
        split_fingerprint,
    )
    monkeypatch.setattr(
        artifacts,
        "build_stage1_model",
        lambda _backbone, *, pretrained: nn.Sequential(nn.Linear(2, 1)),
    )

    with pytest.raises(ValueError, match="keys or tensor shapes"):
        load_trusted_cnn_model(pipeline_config, tmp_path)


def test_load_trusted_cnn_model_rejects_nonfinite_state_tensor(
    tmp_path: Path,
    pipeline_config: dict,
) -> None:
    split_fingerprint = _write_authenticated_manifest(tmp_path, pipeline_config)
    _write_cnn_artifact(
        tmp_path,
        pipeline_config,
        {"weight": torch.tensor([float("nan")])},
        split_fingerprint,
    )

    with pytest.raises(ValueError, match="non-finite"):
        load_trusted_cnn_model(pipeline_config, tmp_path)
