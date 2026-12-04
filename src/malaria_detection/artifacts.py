"""Resolve fixed, trusted local model-artifact paths."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted
from torch import nn

from malaria_detection.classical.feature_cache import fingerprint_feature_configuration
from malaria_detection.classical.feature_extraction import (
    load_authenticated_manifest_rows,
)
from malaria_detection.cnn.cnn_feasibility import build_stage1_model
from malaria_detection.dataset.manifest import fingerprint_split_assignments
from malaria_detection.finalization.final_refit import (
    FinalRefitPlan,
    build_final_refit_plan,
)

Config = Mapping[str, Any]


@dataclass(frozen=True)
class ArtifactPaths:
    """The allowlisted artifact and metadata files for one model."""

    artifact: Path
    metadata: Path


@dataclass(frozen=True)
class DatasetIdentity:
    """Authenticated identities for dataset contents and split assignments."""

    manifest_fingerprint: str
    split_fingerprint: str


REQUIRED_METADATA_IDENTITY_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_sha256",
        "artifact_type",
        "model_key",
        "display_name",
        "classes",
        "positive_class",
        "manifest_fingerprint",
        "split_fingerprint",
        "score_type",
        "decision_boundary",
        "lifecycle",
    }
)
REQUIRED_CLASSICAL_COMPATIBILITY_FIELDS = frozenset(
    {
        "feature_schema_version",
        "feature_fingerprint",
        "expected_feature_count",
    }
)
REQUIRED_CLASSICAL_SELECTION_FIELDS = frozenset(
    {
        "candidate_id",
        "svm_branch",
        "hyperparameters",
    }
)
REQUIRED_CNN_COMPATIBILITY_FIELDS = frozenset(
    {
        "backbone",
        "pretrained_weight_identifier",
        "output_logits",
        "transform_fingerprint",
        "input_tensor_shape",
    }
)
REQUIRED_CNN_DEVELOPMENT_PROVENANCE_FIELDS = frozenset(
    {
        "training_seed",
        "source_checkpoint_role",
        "source_checkpoint_sha256",
    }
)
REQUIRED_FINAL_REFIT_PROVENANCE_FIELDS = frozenset(
    {
        "fit_scope",
        "fit_ids_sha256",
        "fit_record_count",
        "training_rows_fit",
        "validation_rows_fit",
        "test_rows_fit",
    }
)
REQUIRED_CNN_FINAL_REFIT_PROVENANCE_FIELDS = frozenset(
    {
        "training_seed",
        "stage1_epochs",
        "stage2_epochs",
        "early_stopping",
        "epoch_count_source",
        "augmentation_scope",
    }
)
EXPECTED_CNN_DEVELOPMENT_SEED = 42
EXPECTED_CNN_SOURCE_CHECKPOINT_ROLE = "stability_seed_checkpoint"
EXPECTED_SVM_CANDIDATE_ID = "svm-rbf-12"
EXPECTED_SVM_BRANCH = "rbf"
EXPECTED_SVM_HYPERPARAMETERS = {"C": 10, "gamma": 0.01}
EXPECTED_CLASSICAL_SELECTIONS = {
    "gaussian_naive_bayes": {
        "candidate_id": "gaussian_naive_bayes-06",
        "svm_branch": None,
        "hyperparameters": {"var_smoothing": 1e-7},
    },
    "random_forest": {
        "candidate_id": "random_forest-22",
        "svm_branch": None,
        "hyperparameters": {
            "class_weight": None,
            "max_depth": 30,
            "max_features": None,
            "min_samples_leaf": 2,
            "min_samples_split": 5,
            "n_estimators": 200,
        },
    },
    "svm": {
        "candidate_id": EXPECTED_SVM_CANDIDATE_ID,
        "svm_branch": EXPECTED_SVM_BRANCH,
        "hyperparameters": EXPECTED_SVM_HYPERPARAMETERS,
    },
}


def _require_within(path: Path, parent: Path, name: str) -> None:
    """Reject a resolved path that escapes its trusted parent directory."""
    if not path.is_relative_to(parent):
        raise ValueError(f"{name} must remain inside {parent}")


def configured_artifact_paths(
    model_key: str,
    config: Config,
    project_root: Path,
    *,
    lifecycle_profile: str = "development_demo",
) -> ArtifactPaths:
    """Resolve one allowlisted model's fixed paths without requiring existence."""
    resolved_project_root = project_root.resolve()
    models_root = (resolved_project_root / config["paths"]["models_dir"]).resolve()
    _require_within(models_root, resolved_project_root, "Models directory")

    lifecycle_profiles = config["artifacts"]["lifecycle_profiles"]
    if lifecycle_profile not in lifecycle_profiles:
        allowed = ", ".join(sorted(lifecycle_profiles))
        raise ValueError(
            f"Unknown artifact lifecycle profile {lifecycle_profile!r}; "
            f"expected one of: {allowed}"
        )
    if lifecycle_profile != "development_demo":
        models_root = (
            models_root / config["artifacts"]["final_artifact_subdirectory"]
        ).resolve()
        _require_within(models_root, resolved_project_root, "Final models directory")

    registry = config["artifacts"]["registry"]
    try:
        registry_entry = registry[model_key]
    except KeyError as error:
        allowed = ", ".join(sorted(registry))
        raise ValueError(
            f"Unknown artifact model key {model_key!r}; expected one of: {allowed}"
        ) from error

    model_directory = (models_root / model_key).resolve()
    _require_within(model_directory, models_root, "Model artifact directory")

    artifact_path = (model_directory / registry_entry["artifact_filename"]).resolve()
    metadata_path = (
        model_directory / config["artifacts"]["metadata_filename"]
    ).resolve()
    _require_within(artifact_path, model_directory, "Artifact path")
    _require_within(metadata_path, model_directory, "Artifact metadata path")

    return ArtifactPaths(artifact=artifact_path, metadata=metadata_path)


def resolve_trusted_artifact_paths(
    model_key: str,
    config: Config,
    project_root: Path,
    *,
    lifecycle_profile: str = "development_demo",
) -> ArtifactPaths:
    """Resolve one allowlisted model's existing local artifact pair."""
    paths = configured_artifact_paths(
        model_key,
        config,
        project_root,
        lifecycle_profile=lifecycle_profile,
    )
    missing = [
        path.name
        for path in (paths.artifact, paths.metadata)
        if not path.is_file()
    ]
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(
            f"Trusted artifact pair for {model_key!r} is incomplete; missing: "
            f"{missing_text}"
        )

    return paths


def _values_match_exactly(actual: object, expected: object) -> bool:
    """Compare identity values without treating booleans as integers."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _values_match_exactly(actual_item, expected_item)
            for actual_item, expected_item in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _values_match_exactly(actual[key], expected[key]) for key in expected
        )
    return actual == expected


def _sha256_file(path: Path) -> str:
    """Hash one artifact as raw bytes without interpreting its format."""
    digest = hashlib.sha256()
    with path.open("rb") as artifact_file:
        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_cnn_transform_configuration(config: Config) -> str:
    """Fingerprint deterministic CNN preprocessing used outside augmentation."""
    serialized = json.dumps(
        config["image_preprocessing"],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_authenticated_dataset_identity(
    config: Config,
    project_root: Path,
) -> DatasetIdentity:
    """Authenticate and return dataset-content and split-assignment identities."""
    resolved_root = project_root.resolve()
    manifest_path = (resolved_root / config["paths"]["manifest_path"]).resolve()
    manifest_metadata_path = manifest_path.with_suffix(".json").resolve()
    _require_within(manifest_path, resolved_root, "Dataset manifest path")
    _require_within(
        manifest_metadata_path,
        resolved_root,
        "Dataset manifest metadata path",
    )

    try:
        manifest_metadata = json.loads(
            manifest_metadata_path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Dataset manifest metadata is not valid UTF-8 JSON") from error
    if not isinstance(manifest_metadata, dict):
        raise TypeError("Dataset manifest metadata must be a dictionary")

    manifest_fingerprint = manifest_metadata.get("manifest_fingerprint")
    split_fingerprint = manifest_metadata.get("split_fingerprint")
    if not isinstance(manifest_fingerprint, str) or not isinstance(
        split_fingerprint,
        str,
    ):
        raise TypeError("Dataset manifest metadata fingerprints must be strings")

    rows = load_authenticated_manifest_rows(
        manifest_path,
        manifest_fingerprint,
    )
    declared_split_fingerprints = {row.get("split_fingerprint") for row in rows}
    if declared_split_fingerprints != {split_fingerprint}:
        raise ValueError(
            "Dataset manifest rows disagree with the trusted split fingerprint"
        )

    recomputed_split_fingerprint = fingerprint_split_assignments(
        {
            Path(str(row["relative_path"])): str(row["partition"])
            for row in rows
            if row["partition"] != "excluded"
        }
    )
    if not hmac.compare_digest(recomputed_split_fingerprint, split_fingerprint):
        raise ValueError(
            "Dataset manifest split assignments do not match their fingerprint"
        )
    return DatasetIdentity(
        manifest_fingerprint=manifest_fingerprint,
        split_fingerprint=recomputed_split_fingerprint,
    )


def load_authenticated_split_fingerprint(
    config: Config,
    project_root: Path,
) -> str:
    """Authenticate the manifest and return its split-assignment identity."""
    return load_authenticated_dataset_identity(config, project_root).split_fingerprint


def load_authenticated_artifact_metadata(
    model_key: str,
    config: Config,
    paths: ArtifactPaths,
    *,
    expected_dataset_identity: DatasetIdentity,
    lifecycle_profile: str = "development_demo",
    expected_final_refit_plan: FinalRefitPlan | None = None,
) -> dict[str, Any]:
    """Load and authenticate loader-routing metadata without model loading."""
    try:
        decoded = json.loads(paths.metadata.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Artifact metadata for {model_key!r} is not valid UTF-8 JSON"
        ) from error

    if not isinstance(decoded, dict):
        raise TypeError(f"Artifact metadata for {model_key!r} must be a dictionary")

    missing_fields = REQUIRED_METADATA_IDENTITY_FIELDS - decoded.keys()
    if missing_fields:
        missing_text = ", ".join(sorted(missing_fields))
        raise ValueError(
            f"Artifact metadata for {model_key!r} is missing required identity "
            f"field(s): {missing_text}"
        )

    registry_entry = config["artifacts"]["registry"][model_key]
    lifecycle_profiles = config["artifacts"]["lifecycle_profiles"]
    if lifecycle_profile not in lifecycle_profiles:
        raise ValueError(f"Unknown artifact lifecycle profile {lifecycle_profile!r}")
    model_config = config["models"][model_key]
    class_mapping = config["data"]["class_mapping"]
    expected_classes = [
        class_name
        for class_name, _label in sorted(
            class_mapping.items(),
            key=lambda item: item[1],
        )
    ]
    expected_identity = {
        "schema_version": registry_entry["metadata_schema_version"],
        "artifact_type": registry_entry["artifact_type"],
        "model_key": model_key,
        "display_name": model_config["display_name"],
        "classes": expected_classes,
        "positive_class": config["data"]["positive_class"],
        "manifest_fingerprint": expected_dataset_identity.manifest_fingerprint,
        "split_fingerprint": expected_dataset_identity.split_fingerprint,
        "score_type": model_config["score"]["type"],
        "decision_boundary": model_config["score"]["decision_boundary"],
        "lifecycle": lifecycle_profiles[lifecycle_profile],
    }

    for field_name, expected_value in expected_identity.items():
        if not _values_match_exactly(decoded[field_name], expected_value):
            raise ValueError(
                f"Artifact metadata {field_name!r} does not match the "
                f"configured identity for {model_key!r}"
            )

    if lifecycle_profile != "development_demo":
        if expected_final_refit_plan is None:
            raise ValueError(
                "Final artifact authentication requires final-refit plan evidence"
            )
        missing_final_fields = (
            REQUIRED_FINAL_REFIT_PROVENANCE_FIELDS - decoded.keys()
        )
        if missing_final_fields:
            missing_text = ", ".join(sorted(missing_final_fields))
            raise ValueError(
                "Final artifact metadata is missing refit provenance field(s): "
                f"{missing_text}"
            )
        expected_final_provenance = {
            "fit_scope": "train_plus_validation",
            "fit_ids_sha256": expected_final_refit_plan.fit_ids_sha256,
            "fit_record_count": (
                expected_final_refit_plan.training_record_count
                + expected_final_refit_plan.validation_record_count
            ),
            "training_rows_fit": expected_final_refit_plan.training_record_count,
            "validation_rows_fit": (
                expected_final_refit_plan.validation_record_count
            ),
            "test_rows_fit": 0,
        }
        for field_name, expected_value in expected_final_provenance.items():
            if not _values_match_exactly(decoded[field_name], expected_value):
                raise ValueError(
                    f"Final artifact metadata {field_name!r} does not match the "
                    "authenticated final-refit plan"
                )

    artifact_sha256 = decoded["artifact_sha256"]
    if not isinstance(artifact_sha256, str) or len(artifact_sha256) != 64:
        raise ValueError("Artifact metadata 'artifact_sha256' must be a SHA-256 hash")
    try:
        bytes.fromhex(artifact_sha256)
    except ValueError as error:
        raise ValueError(
            "Artifact metadata 'artifact_sha256' must be a SHA-256 hash"
        ) from error
    recomputed_artifact_sha256 = _sha256_file(paths.artifact)
    if not hmac.compare_digest(
        recomputed_artifact_sha256,
        artifact_sha256.lower(),
    ):
        raise ValueError("Artifact bytes do not match metadata 'artifact_sha256'")

    if registry_entry["model_family"] == "classical":
        missing_compatibility_fields = (
            REQUIRED_CLASSICAL_COMPATIBILITY_FIELDS - decoded.keys()
        )
        if missing_compatibility_fields:
            missing_text = ", ".join(sorted(missing_compatibility_fields))
            raise ValueError(
                f"Artifact metadata for {model_key!r} is missing classical "
                f"compatibility field(s): {missing_text}"
            )

        expected_classical_compatibility = {
            "feature_schema_version": registry_entry["compatibility"][
                "feature_schema_version"
            ],
            "feature_fingerprint": fingerprint_feature_configuration(
                config["image_preprocessing"]["shared"],
                config["image_preprocessing"]["classical"],
                config["features"],
            ),
            "expected_feature_count": config["features"]["total_values"],
        }
        for field_name, expected_value in expected_classical_compatibility.items():
            if not _values_match_exactly(decoded[field_name], expected_value):
                raise ValueError(
                    f"Artifact metadata {field_name!r} does not match the "
                    f"current classical feature configuration for {model_key!r}"
                )
        missing_selection_fields = (
            REQUIRED_CLASSICAL_SELECTION_FIELDS - decoded.keys()
        )
        if missing_selection_fields:
            missing_text = ", ".join(sorted(missing_selection_fields))
            raise ValueError(
                f"Artifact metadata for {model_key!r} is missing frozen selection "
                f"field(s): {missing_text}"
            )
        for field_name, expected_value in EXPECTED_CLASSICAL_SELECTIONS[
            model_key
        ].items():
            if not _values_match_exactly(decoded[field_name], expected_value):
                raise ValueError(
                    f"Artifact metadata {field_name!r} does not match the frozen "
                    f"{model_key!r} selection"
                )

    if model_key == "cnn":
        required_cnn_provenance = (
            REQUIRED_CNN_DEVELOPMENT_PROVENANCE_FIELDS
            if lifecycle_profile == "development_demo"
            else REQUIRED_CNN_FINAL_REFIT_PROVENANCE_FIELDS
        )
        missing_cnn_fields = (
            REQUIRED_CNN_COMPATIBILITY_FIELDS | required_cnn_provenance
        ) - decoded.keys()
        if missing_cnn_fields:
            missing_text = ", ".join(sorted(missing_cnn_fields))
            raise ValueError(
                "Artifact metadata for 'cnn' is missing compatibility "
                f"field(s): {missing_text}"
            )
        cnn_image_config = config["image_preprocessing"]["cnn"]
        expected_cnn_compatibility = {
            "backbone": model_config["backbone"],
            "pretrained_weight_identifier": model_config[
                "pretrained_weight_identifier"
            ],
            "output_logits": 1,
            "transform_fingerprint": fingerprint_cnn_transform_configuration(config),
            "input_tensor_shape": [
                3,
                cnn_image_config["height"],
                cnn_image_config["width"],
            ],
        }
        for field_name, expected_value in expected_cnn_compatibility.items():
            if not _values_match_exactly(decoded[field_name], expected_value):
                raise ValueError(
                    f"Artifact metadata {field_name!r} does not match the "
                    "configured CNN identity"
                )

        if lifecycle_profile == "development_demo":
            if decoded["training_seed"] != EXPECTED_CNN_DEVELOPMENT_SEED:
                raise ValueError("CNN artifact training_seed must identify seed 42")
            if (
                decoded["source_checkpoint_role"]
                != EXPECTED_CNN_SOURCE_CHECKPOINT_ROLE
            ):
                raise ValueError(
                    "CNN artifact source_checkpoint_role must identify a stability "
                    "seed checkpoint"
                )
            source_checkpoint_sha256 = decoded["source_checkpoint_sha256"]
            if not isinstance(source_checkpoint_sha256, str):
                raise ValueError("CNN source_checkpoint_sha256 must be a SHA-256 hash")
            if not hmac.compare_digest(
                source_checkpoint_sha256.lower(),
                artifact_sha256.lower(),
            ):
                raise ValueError(
                    "CNN source checkpoint checksum must match the published weights"
                )
        else:
            final_cnn_contract = config["training"]["final_refit"]["cnn"]
            expected_final_cnn_provenance = {
                "training_seed": final_cnn_contract["random_seed"],
                "stage1_epochs": final_cnn_contract["stage1_epochs"],
                "stage2_epochs": final_cnn_contract["stage2_epochs"],
                "early_stopping": final_cnn_contract["early_stopping"],
                "epoch_count_source": final_cnn_contract["epoch_count_source"],
                "augmentation_scope": final_cnn_contract["augmentation_scope"],
            }
            for field_name, expected_value in (
                expected_final_cnn_provenance.items()
            ):
                if not _values_match_exactly(decoded[field_name], expected_value):
                    raise ValueError(
                        f"Final CNN metadata {field_name!r} does not match the "
                        "frozen final-refit contract"
                    )

    return decoded


def _final_refit_plan_for_profile(
    config: Config,
    project_root: Path,
    dataset_identity: DatasetIdentity,
    lifecycle_profile: str,
) -> FinalRefitPlan | None:
    if lifecycle_profile == "development_demo":
        return None
    manifest_path = project_root.resolve() / str(config["paths"]["manifest_path"])
    rows = load_authenticated_manifest_rows(
        manifest_path,
        dataset_identity.manifest_fingerprint,
    )
    return build_final_refit_plan(rows)


def load_trusted_gaussian_naive_bayes_pipeline(
    config: Config,
    project_root: Path,
    *,
    lifecycle_profile: str = "development_demo",
) -> Pipeline:
    """Authenticate and load the fixed fitted Gaussian Naive Bayes pipeline."""
    model_key = "gaussian_naive_bayes"
    paths = resolve_trusted_artifact_paths(
        model_key,
        config,
        project_root,
        lifecycle_profile=lifecycle_profile,
    )
    dataset_identity = load_authenticated_dataset_identity(config, project_root)
    final_refit_plan = _final_refit_plan_for_profile(
        config,
        project_root,
        dataset_identity,
        lifecycle_profile,
    )
    load_authenticated_artifact_metadata(
        model_key,
        config,
        paths,
        expected_dataset_identity=dataset_identity,
        lifecycle_profile=lifecycle_profile,
        expected_final_refit_plan=final_refit_plan,
    )

    try:
        loaded = joblib.load(paths.artifact)
    except Exception as error:
        raise ValueError(
            "Gaussian Naive Bayes artifact could not be deserialized"
        ) from error

    if not isinstance(loaded, Pipeline):
        raise TypeError("Gaussian Naive Bayes artifact must contain a Pipeline")
    if list(loaded.named_steps) != ["scaler", "classifier"]:
        raise ValueError(
            "Gaussian Naive Bayes pipeline must contain scaler then classifier"
        )
    if not isinstance(loaded.named_steps["scaler"], StandardScaler):
        raise TypeError("Gaussian Naive Bayes pipeline scaler must be StandardScaler")
    if not isinstance(loaded.named_steps["classifier"], GaussianNB):
        raise TypeError("Gaussian Naive Bayes pipeline classifier must be GaussianNB")
    try:
        check_is_fitted(loaded)
    except Exception as error:
        raise ValueError("Gaussian Naive Bayes pipeline must be fitted") from error
    if loaded.named_steps["classifier"].var_smoothing != 1e-7:
        raise ValueError(
            "Gaussian Naive Bayes parameters do not match gaussian_naive_bayes-06"
        )

    expected_feature_count = config["features"]["total_values"]
    if loaded.n_features_in_ != expected_feature_count:
        raise ValueError(
            "Gaussian Naive Bayes pipeline input dimension does not match the "
            "configured feature count"
        )
    if not np.array_equal(loaded.classes_, np.asarray([0, 1])):
        raise ValueError(
            "Gaussian Naive Bayes pipeline classes must remain ordered as [0, 1]"
        )
    return loaded


def load_trusted_random_forest_pipeline(
    config: Config,
    project_root: Path,
    *,
    lifecycle_profile: str = "development_demo",
) -> Pipeline:
    """Authenticate and load the fixed fitted Random Forest pipeline."""
    model_key = "random_forest"
    paths = resolve_trusted_artifact_paths(
        model_key,
        config,
        project_root,
        lifecycle_profile=lifecycle_profile,
    )
    dataset_identity = load_authenticated_dataset_identity(config, project_root)
    final_refit_plan = _final_refit_plan_for_profile(
        config,
        project_root,
        dataset_identity,
        lifecycle_profile,
    )
    load_authenticated_artifact_metadata(
        model_key,
        config,
        paths,
        expected_dataset_identity=dataset_identity,
        lifecycle_profile=lifecycle_profile,
        expected_final_refit_plan=final_refit_plan,
    )

    try:
        loaded = joblib.load(paths.artifact)
    except Exception as error:
        raise ValueError("Random Forest artifact could not be deserialized") from error

    if not isinstance(loaded, Pipeline):
        raise TypeError("Random Forest artifact must contain a Pipeline")
    if list(loaded.named_steps) != ["classifier"]:
        raise ValueError(
            "Random Forest pipeline must contain only the unscaled classifier"
        )
    if not isinstance(loaded.named_steps["classifier"], RandomForestClassifier):
        raise TypeError(
            "Random Forest pipeline classifier must be RandomForestClassifier"
        )
    try:
        check_is_fitted(loaded)
    except Exception as error:
        raise ValueError("Random Forest pipeline must be fitted") from error
    classifier = loaded.named_steps["classifier"]
    actual_hyperparameters = {
        name: getattr(classifier, name)
        for name in EXPECTED_CLASSICAL_SELECTIONS["random_forest"][
            "hyperparameters"
        ]
    }
    if not _values_match_exactly(
        actual_hyperparameters,
        EXPECTED_CLASSICAL_SELECTIONS["random_forest"]["hyperparameters"],
    ):
        raise ValueError("Random Forest parameters do not match random_forest-22")

    expected_feature_count = config["features"]["total_values"]
    if loaded.n_features_in_ != expected_feature_count:
        raise ValueError(
            "Random Forest pipeline input dimension does not match the configured "
            "feature count"
        )
    if not np.array_equal(loaded.classes_, np.asarray([0, 1])):
        raise ValueError("Random Forest pipeline classes must remain ordered as [0, 1]")
    return loaded


def load_trusted_svm_pipeline(
    config: Config,
    project_root: Path,
    *,
    lifecycle_profile: str = "development_demo",
) -> Pipeline:
    """Authenticate and load the frozen fitted RBF SVM pipeline."""
    model_key = "svm"
    paths = resolve_trusted_artifact_paths(
        model_key,
        config,
        project_root,
        lifecycle_profile=lifecycle_profile,
    )
    dataset_identity = load_authenticated_dataset_identity(config, project_root)
    final_refit_plan = _final_refit_plan_for_profile(
        config,
        project_root,
        dataset_identity,
        lifecycle_profile,
    )
    load_authenticated_artifact_metadata(
        model_key,
        config,
        paths,
        expected_dataset_identity=dataset_identity,
        lifecycle_profile=lifecycle_profile,
        expected_final_refit_plan=final_refit_plan,
    )

    try:
        loaded = joblib.load(paths.artifact)
    except Exception as error:
        raise ValueError("SVM artifact could not be deserialized") from error

    if not isinstance(loaded, Pipeline):
        raise TypeError("SVM artifact must contain a Pipeline")
    if list(loaded.named_steps) != ["scaler", "classifier"]:
        raise ValueError("SVM pipeline must contain scaler then classifier")
    if not isinstance(loaded.named_steps["scaler"], StandardScaler):
        raise TypeError("SVM pipeline scaler must be StandardScaler")
    classifier = loaded.named_steps["classifier"]
    if not isinstance(classifier, SVC) or classifier.kernel != "rbf":
        raise TypeError("SVM pipeline classifier must be the frozen RBF SVC branch")
    if classifier.probability is not False:
        raise ValueError("Frozen RBF SVC probability estimation must remain disabled")
    actual_hyperparameters = {"C": classifier.C, "gamma": classifier.gamma}
    if not _values_match_exactly(
        actual_hyperparameters,
        EXPECTED_SVM_HYPERPARAMETERS,
    ):
        raise ValueError("RBF SVC parameters do not match svm-rbf-12")

    try:
        check_is_fitted(loaded)
    except Exception as error:
        raise ValueError("SVM pipeline must be fitted") from error

    expected_feature_count = config["features"]["total_values"]
    if loaded.n_features_in_ != expected_feature_count:
        raise ValueError(
            "SVM pipeline input dimension does not match the configured feature count"
        )
    if not np.array_equal(loaded.classes_, np.asarray([0, 1])):
        raise ValueError("SVM pipeline classes must remain ordered as [0, 1]")
    return loaded


def load_trusted_cnn_model(
    config: Config,
    project_root: Path,
    *,
    lifecycle_profile: str = "development_demo",
) -> nn.Module:
    """Reconstruct the frozen CNN offline and load its weights-only state."""
    model_key = "cnn"
    paths = resolve_trusted_artifact_paths(
        model_key,
        config,
        project_root,
        lifecycle_profile=lifecycle_profile,
    )
    dataset_identity = load_authenticated_dataset_identity(config, project_root)
    final_refit_plan = _final_refit_plan_for_profile(
        config,
        project_root,
        dataset_identity,
        lifecycle_profile,
    )
    metadata = load_authenticated_artifact_metadata(
        model_key,
        config,
        paths,
        expected_dataset_identity=dataset_identity,
        lifecycle_profile=lifecycle_profile,
        expected_final_refit_plan=final_refit_plan,
    )

    try:
        state_dict = torch.load(
            paths.artifact,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as error:
        raise ValueError("CNN artifact could not be loaded as weights-only state") from error
    if not isinstance(state_dict, dict) or not state_dict:
        raise TypeError("CNN artifact must contain a non-empty state dictionary")
    if any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in state_dict.items()
    ):
        raise TypeError("CNN state dictionary must map string keys to tensors")
    if any(not bool(torch.isfinite(value).all()) for value in state_dict.values()):
        raise ValueError("CNN state dictionary contains non-finite tensors")

    model = build_stage1_model(str(metadata["backbone"]), pretrained=False)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ValueError(
            "CNN state dictionary keys or tensor shapes are incompatible"
        ) from error
    model.to("cpu")
    model.eval()
    return model
