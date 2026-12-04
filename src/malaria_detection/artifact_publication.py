"""Publish reviewed development artifacts to fixed trusted local paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import torch

from malaria_detection.artifacts import (
    EXPECTED_CNN_DEVELOPMENT_SEED,
    EXPECTED_CNN_SOURCE_CHECKPOINT_ROLE,
    DatasetIdentity,
    configured_artifact_paths,
    fingerprint_cnn_transform_configuration,
    load_authenticated_dataset_identity,
    load_trusted_cnn_model,
    load_trusted_gaussian_naive_bayes_pipeline,
    load_trusted_random_forest_pipeline,
    load_trusted_svm_pipeline,
)
from malaria_detection.classical.classical_search import load_classical_search_evidence
from malaria_detection.classical.classical_validation import (
    load_frozen_classical_candidates,
)
from malaria_detection.classical.feature_cache import (
    fingerprint_feature_configuration,
    load_feature_cache,
)
from malaria_detection.classical.feature_extraction import (
    load_authenticated_manifest_rows,
)
from malaria_detection.classical.registry import build_classical_pipeline
from malaria_detection.cnn.cnn_feasibility import build_stage1_model
from malaria_detection.cnn.cnn_training import FinalCnnRefitResult
from malaria_detection.config import load_config
from malaria_detection.dataset.manifest import fingerprint_split_assignments
from malaria_detection.finalization.final_refit import (
    ClassicalFinalRefitResult,
    FinalRefitPlan,
)

Config = Mapping[str, Any]
CNN_STABILITY_REVIEW_RELATIVE_PATH = Path(
    "reports/experiments/phase6_cnn_stability_review.json"
)
CLASSICAL_MODEL_ORDER = ("gaussian_naive_bayes", "random_forest", "svm")
FINAL_REFIT_LIFECYCLE_PROFILE = "final_refit_pending_test"


@dataclass(frozen=True)
class ReviewedCnnIdentity:
    checkpoint_sha256: str
    review_sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_cnn_checkpoint(path: Path, backbone: str) -> None:
    try:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(
            "CNN development source could not be loaded as weights-only state"
        ) from error
    if not isinstance(state_dict, dict) or not state_dict:
        raise TypeError("CNN development source must be a non-empty state dictionary")
    if any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in state_dict.items()
    ):
        raise TypeError("CNN development state dictionary must map names to tensors")
    if any(not bool(torch.isfinite(value).all()) for value in state_dict.values()):
        raise ValueError("CNN development state dictionary contains non-finite tensors")

    model = build_stage1_model(backbone, pretrained=False)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ValueError(
            "CNN development state dictionary is incompatible with the backbone"
        ) from error


def load_reviewed_seed42_identity(
    project_root: Path,
    current_dataset_identity: DatasetIdentity,
    current_transform_fingerprint: str,
) -> ReviewedCnnIdentity:
    review_path = (project_root.resolve() / CNN_STABILITY_REVIEW_RELATIVE_PATH).resolve()
    try:
        review = json.loads(review_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("CNN stability review is not valid UTF-8 JSON") from error
    data_guard = review.get("data_guard", {})
    if data_guard.get("test_partition_opened") is not False:
        raise ValueError("CNN stability review must keep the test partition sealed")
    expected_review_identity = {
        "manifest_fingerprint": current_dataset_identity.manifest_fingerprint,
        "split_fingerprint": current_dataset_identity.split_fingerprint,
        "cnn_transform_fingerprint": current_transform_fingerprint,
    }
    for field_name, expected_value in expected_review_identity.items():
        reviewed_value = data_guard.get(field_name)
        if not isinstance(reviewed_value, str) or reviewed_value != expected_value:
            raise ValueError(
                f"CNN stability review {field_name!r} does not match the "
                "authenticated publication identity"
            )
    matching_records = [
        record
        for record in review.get("checkpoint_evidence", [])
        if isinstance(record, dict)
        and record.get("seed") == EXPECTED_CNN_DEVELOPMENT_SEED
    ]
    if len(matching_records) != 1:
        raise ValueError(
            "CNN stability review must identify exactly one seed-42 checkpoint"
        )
    record = matching_records[0]
    expected_sha256 = record.get("sha256")
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or record.get("weights_only_load_verified") is not True
    ):
        raise ValueError("CNN stability review has invalid seed-42 checkpoint evidence")
    try:
        bytes.fromhex(expected_sha256)
    except ValueError as error:
        raise ValueError(
            "CNN stability review seed-42 checksum is not hexadecimal"
        ) from error
    return ReviewedCnnIdentity(
        checkpoint_sha256=expected_sha256.lower(),
        review_sha256=_sha256_file(review_path),
    )


def _cnn_development_metadata(
    config: Config,
    *,
    artifact_sha256: str,
    dataset_identity: DatasetIdentity,
    source_review_sha256: str,
) -> dict[str, Any]:
    model_key = "cnn"
    model_config = config["models"][model_key]
    registry_entry = config["artifacts"]["registry"][model_key]
    class_mapping = config["data"]["class_mapping"]
    cnn_config = config["image_preprocessing"]["cnn"]
    return {
        "schema_version": registry_entry["metadata_schema_version"],
        "artifact_sha256": artifact_sha256,
        "artifact_type": registry_entry["artifact_type"],
        "model_key": model_key,
        "display_name": model_config["display_name"],
        "classes": [
            class_name
            for class_name, _label in sorted(
                class_mapping.items(),
                key=lambda item: item[1],
            )
        ],
        "positive_class": config["data"]["positive_class"],
        "manifest_fingerprint": dataset_identity.manifest_fingerprint,
        "split_fingerprint": dataset_identity.split_fingerprint,
        "score_type": model_config["score"]["type"],
        "decision_boundary": model_config["score"]["decision_boundary"],
        "lifecycle": config["artifacts"]["lifecycle"],
        "backbone": model_config["backbone"],
        "pretrained_weight_identifier": model_config[
            "pretrained_weight_identifier"
        ],
        "output_logits": 1,
        "transform_fingerprint": fingerprint_cnn_transform_configuration(config),
        "input_tensor_shape": [
            3,
            cnn_config["height"],
            cnn_config["width"],
        ],
        "training_seed": EXPECTED_CNN_DEVELOPMENT_SEED,
        "source_checkpoint_role": EXPECTED_CNN_SOURCE_CHECKPOINT_ROLE,
        "source_checkpoint_sha256": artifact_sha256,
        "source_review_path": CNN_STABILITY_REVIEW_RELATIVE_PATH.as_posix(),
        "source_review_sha256": source_review_sha256,
    }


def publish_cnn_development_artifact(
    source_checkpoint: Path,
    config: Config,
    project_root: Path,
) -> Path:
    """Publish one reviewed seed-42 checkpoint as a development-demo pair."""
    lifecycle = config["artifacts"]["lifecycle"]
    if lifecycle != {
        "artifact_role": "development_demo",
        "training_scope": "training_partition",
        "evaluation_evidence_scope": "validation_only",
        "final_test_evidence_present": False,
    }:
        raise ValueError("CNN development publication requires development lifecycle")

    resolved_source = source_checkpoint.resolve()
    if not resolved_source.is_file():
        raise FileNotFoundError("CNN development source checkpoint is missing")
    dataset_identity = load_authenticated_dataset_identity(config, project_root)
    reviewed_identity = load_reviewed_seed42_identity(
        project_root,
        dataset_identity,
        fingerprint_cnn_transform_configuration(config),
    )
    actual_source_sha256 = _sha256_file(resolved_source)
    if actual_source_sha256 != reviewed_identity.checkpoint_sha256:
        raise ValueError(
            "CNN development source does not match reviewed seed-42 checkpoint"
        )
    validate_cnn_checkpoint(resolved_source, str(config["models"]["cnn"]["backbone"]))

    paths = configured_artifact_paths("cnn", config, project_root)
    if paths.artifact.exists() or paths.metadata.exists():
        raise FileExistsError(
            "CNN development artifact pair already exists; refusing to overwrite it"
        )
    paths.artifact.parent.mkdir(parents=True, exist_ok=True)

    token = uuid4().hex
    temporary_artifact = paths.artifact.with_name(f".{paths.artifact.name}.{token}.tmp")
    temporary_metadata = paths.metadata.with_name(f".{paths.metadata.name}.{token}.tmp")
    try:
        shutil.copyfile(resolved_source, temporary_artifact)
        artifact_sha256 = _sha256_file(temporary_artifact)
        metadata = _cnn_development_metadata(
            config,
            artifact_sha256=artifact_sha256,
            dataset_identity=dataset_identity,
            source_review_sha256=reviewed_identity.review_sha256,
        )
        temporary_metadata.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        os.replace(temporary_artifact, paths.artifact)
        os.replace(temporary_metadata, paths.metadata)
    finally:
        temporary_artifact.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)

    return paths.artifact


def _cnn_final_refit_metadata(
    config: Config,
    *,
    artifact_sha256: str,
    dataset_identity: DatasetIdentity,
    plan: FinalRefitPlan,
    result: FinalCnnRefitResult,
) -> dict[str, Any]:
    model_key = "cnn"
    model_config = config["models"][model_key]
    registry_entry = config["artifacts"]["registry"][model_key]
    class_mapping = config["data"]["class_mapping"]
    cnn_config = config["image_preprocessing"]["cnn"]
    final_cnn = config["training"]["final_refit"]["cnn"]
    return {
        "schema_version": registry_entry["metadata_schema_version"],
        "artifact_sha256": artifact_sha256,
        "artifact_type": registry_entry["artifact_type"],
        "model_key": model_key,
        "display_name": model_config["display_name"],
        "classes": [
            class_name
            for class_name, _label in sorted(
                class_mapping.items(),
                key=lambda item: item[1],
            )
        ],
        "positive_class": config["data"]["positive_class"],
        "manifest_fingerprint": dataset_identity.manifest_fingerprint,
        "split_fingerprint": dataset_identity.split_fingerprint,
        "score_type": model_config["score"]["type"],
        "decision_boundary": model_config["score"]["decision_boundary"],
        "lifecycle": config["artifacts"]["lifecycle_profiles"][
            FINAL_REFIT_LIFECYCLE_PROFILE
        ],
        "backbone": model_config["backbone"],
        "pretrained_weight_identifier": model_config[
            "pretrained_weight_identifier"
        ],
        "output_logits": 1,
        "transform_fingerprint": fingerprint_cnn_transform_configuration(config),
        "input_tensor_shape": [3, cnn_config["height"], cnn_config["width"]],
        "fit_scope": "train_plus_validation",
        "fit_ids_sha256": plan.fit_ids_sha256,
        "fit_record_count": (
            plan.training_record_count + plan.validation_record_count
        ),
        "training_rows_fit": plan.training_record_count,
        "validation_rows_fit": plan.validation_record_count,
        "test_rows_fit": 0,
        "training_seed": final_cnn["random_seed"],
        "stage1_epochs": final_cnn["stage1_epochs"],
        "stage2_epochs": final_cnn["stage2_epochs"],
        "early_stopping": final_cnn["early_stopping"],
        "epoch_count_source": final_cnn["epoch_count_source"],
        "augmentation_scope": final_cnn["augmentation_scope"],
        "stage1_history": [
            {
                "epoch": record.epoch,
                "training_loss": record.training_loss,
                "duration_seconds": record.duration_seconds,
            }
            for record in result.stage1.history
        ],
        "stage2_history": [
            {
                "epoch": record.epoch,
                "training_loss": record.training_loss,
                "duration_seconds": record.duration_seconds,
            }
            for record in result.stage2.history
        ],
    }


def publish_cnn_final_refit_artifact(
    model: torch.nn.Module,
    result: FinalCnnRefitResult,
    config: Config,
    project_root: Path,
    *,
    dataset_identity: DatasetIdentity,
    plan: FinalRefitPlan,
) -> Path:
    """Publish final CNN weights and provenance without opening test images."""
    final_cnn = config["training"]["final_refit"]["cnn"]
    expected_stage1_epochs = int(final_cnn["stage1_epochs"])
    expected_stage2_epochs = int(final_cnn["stage2_epochs"])
    if result.stage1.completed_epochs != expected_stage1_epochs:
        raise ValueError("Final CNN result does not contain all Stage-1 epochs")
    if result.stage2.completed_epochs != expected_stage2_epochs:
        raise ValueError("Final CNN result does not contain all Stage-2 epochs")
    if tuple(record.epoch for record in result.stage1.history) != tuple(
        range(1, expected_stage1_epochs + 1)
    ):
        raise ValueError("Final CNN Stage-1 history is not contiguous")
    if tuple(record.epoch for record in result.stage2.history) != tuple(
        range(1, expected_stage2_epochs + 1)
    ):
        raise ValueError("Final CNN Stage-2 history is not contiguous")

    paths = configured_artifact_paths(
        "cnn",
        config,
        project_root.resolve(),
        lifecycle_profile=FINAL_REFIT_LIFECYCLE_PROFILE,
    )
    if paths.artifact.exists() or paths.metadata.exists():
        raise FileExistsError(
            "Final CNN artifact pair already exists; refusing to overwrite it"
        )
    paths.artifact.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    if not state_dict:
        raise ValueError("Final CNN model has an empty state dictionary")
    if any(not bool(torch.isfinite(value).all()) for value in state_dict.values()):
        raise ValueError("Final CNN model contains non-finite tensors")

    token = uuid4().hex
    temporary_artifact = paths.artifact.with_name(
        f".{paths.artifact.name}.{token}.tmp"
    )
    temporary_metadata = paths.metadata.with_name(
        f".{paths.metadata.name}.{token}.tmp"
    )
    try:
        torch.save(state_dict, temporary_artifact)
        validate_cnn_checkpoint(
            temporary_artifact,
            str(config["models"]["cnn"]["backbone"]),
        )
        artifact_sha256 = _sha256_file(temporary_artifact)
        metadata = _cnn_final_refit_metadata(
            config,
            artifact_sha256=artifact_sha256,
            dataset_identity=dataset_identity,
            plan=plan,
            result=result,
        )
        temporary_metadata.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_artifact, paths.artifact)
        os.replace(temporary_metadata, paths.metadata)
    finally:
        temporary_artifact.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
    return paths.artifact


def _classical_development_metadata(
    model_key: str,
    candidate: Any,
    config: Config,
    *,
    artifact_sha256: str,
    dataset_identity: DatasetIdentity,
    fit_record_count: int,
    selection_evidence_sha256: str,
) -> dict[str, Any]:
    model_config = config["models"][model_key]
    registry_entry = config["artifacts"]["registry"][model_key]
    class_mapping = config["data"]["class_mapping"]
    return {
        "schema_version": registry_entry["metadata_schema_version"],
        "artifact_sha256": artifact_sha256,
        "artifact_type": registry_entry["artifact_type"],
        "model_key": model_key,
        "display_name": model_config["display_name"],
        "classes": [
            class_name
            for class_name, _label in sorted(
                class_mapping.items(),
                key=lambda item: item[1],
            )
        ],
        "positive_class": config["data"]["positive_class"],
        "manifest_fingerprint": dataset_identity.manifest_fingerprint,
        "split_fingerprint": dataset_identity.split_fingerprint,
        "score_type": model_config["score"]["type"],
        "decision_boundary": model_config["score"]["decision_boundary"],
        "lifecycle": config["artifacts"]["lifecycle"],
        "feature_schema_version": registry_entry["compatibility"][
            "feature_schema_version"
        ],
        "feature_fingerprint": fingerprint_feature_configuration(
            config["image_preprocessing"]["shared"],
            config["image_preprocessing"]["classical"],
            config["features"],
        ),
        "expected_feature_count": config["features"]["total_values"],
        "candidate_id": candidate.candidate_id,
        "svm_branch": candidate.svm_branch,
        "hyperparameters": candidate.parameters,
        "fit_record_count": fit_record_count,
        "fit_scope": "training_partition",
        "validation_rows_fit": 0,
        "test_rows_fit": 0,
        "selection_evidence_sha256": selection_evidence_sha256,
        "project_random_seed": config["project"]["random_seed"],
    }


def publish_classical_development_artifacts(
    project_root: Path,
    config: Config,
    *,
    search_results_path: Path,
    search_checksum_path: Path,
    selection_path: Path,
    selection_checksum_path: Path,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, object]]:
    """Fit frozen classical winners on training rows and publish trusted pairs."""
    lifecycle = config["artifacts"]["lifecycle"]
    if lifecycle.get("training_scope") != "training_partition":
        raise ValueError("Classical development publication requires training scope")

    resolved_root = project_root.resolve()
    paths_config = config["paths"]
    manifest_path = resolved_root / str(paths_config["manifest_path"])
    manifest_metadata_path = manifest_path.with_suffix(".json")
    manifest_metadata = json.loads(manifest_metadata_path.read_text(encoding="utf-8"))
    expected_manifest_fingerprint = manifest_metadata["manifest_fingerprint"]
    expected_split_fingerprint = manifest_metadata["split_fingerprint"]
    manifest_rows = load_authenticated_manifest_rows(
        manifest_path,
        expected_manifest_fingerprint,
    )
    recomputed_split_fingerprint = fingerprint_split_assignments(
        {
            Path(str(row["relative_path"])): str(row["partition"])
            for row in manifest_rows
            if row["partition"] != "excluded"
        }
    )
    if recomputed_split_fingerprint != expected_split_fingerprint:
        raise ValueError("Manifest split fingerprint does not match persisted rows")

    feature_fingerprint = fingerprint_feature_configuration(
        config["image_preprocessing"]["shared"],
        config["image_preprocessing"]["classical"],
        config["features"],
    )
    feature_cache = load_feature_cache(
        resolved_root / str(paths_config["feature_cache_path"]),
        resolved_root / str(paths_config["feature_metadata_path"]),
        expected_feature_fingerprint=feature_fingerprint,
        expected_manifest_rows=manifest_rows,
        expected_feature_count=int(config["features"]["total_values"]),
        expected_feature_schema_version=int(config["features"]["schema_version"]),
    )
    search_results = load_classical_search_evidence(
        search_results_path,
        search_checksum_path,
        config,
    )
    expected_search_identities = {
        "manifest_fingerprint": expected_manifest_fingerprint,
        "split_fingerprint": recomputed_split_fingerprint,
        "feature_fingerprint": feature_cache.metadata["feature_fingerprint"],
        "feature_cache_key": feature_cache.metadata["cache_key"],
        "feature_content_fingerprint": feature_cache.metadata[
            "content_fingerprint"
        ],
    }
    for field_name, expected_value in expected_search_identities.items():
        if search_results[field_name] != expected_value:
            raise ValueError(
                f"Classical publication {field_name} does not match search evidence"
            )
    frozen_candidates = load_frozen_classical_candidates(
        selection_path,
        selection_checksum_path,
        search_results,
        config,
    )
    if tuple(candidate.model_key for candidate in frozen_candidates) != (
        CLASSICAL_MODEL_ORDER
    ):
        raise ValueError("Frozen classical candidates are not in the required order")

    output_paths = {
        model_key: configured_artifact_paths(model_key, config, resolved_root)
        for model_key in CLASSICAL_MODEL_ORDER
    }
    existing_outputs = [
        path
        for paths in output_paths.values()
        for path in (paths.artifact, paths.metadata)
        if path.exists()
    ]
    if existing_outputs:
        names = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(
            f"Classical development outputs already exist; refusing overwrite: {names}"
        )

    positions = {
        record_id: index
        for index, record_id in enumerate(feature_cache.manifest_ids)
    }
    training_indices = np.asarray(
        [
            positions[str(row["relative_path"])]
            for row in manifest_rows
            if row["partition"] == "train"
        ],
        dtype=np.int64,
    )
    if training_indices.size == 0:
        raise ValueError("Classical publication found no training rows")
    training_features = feature_cache.features[training_indices]
    training_labels = feature_cache.labels[training_indices]
    if set(np.unique(training_labels)) != {0, 1}:
        raise ValueError("Classical publication training rows require both classes")

    selection_evidence_sha256 = _sha256_file(selection_path)
    staged: list[tuple[Path, Path, Path, Path]] = []
    records: list[dict[str, object]] = []
    try:
        for candidate in frozen_candidates:
            if progress is not None:
                progress(f"Fitting {candidate.candidate_id}")
            pipeline = build_classical_pipeline(
                candidate.model_key,
                config,
                svm_branch=candidate.svm_branch,
            )
            pipeline.set_params(**candidate.pipeline_parameters)
            started = time.perf_counter()
            pipeline.fit(training_features, training_labels)
            fit_duration = time.perf_counter() - started

            paths = output_paths[candidate.model_key]
            paths.artifact.parent.mkdir(parents=True, exist_ok=True)
            token = uuid4().hex
            temporary_artifact = paths.artifact.with_name(
                f".{paths.artifact.name}.{token}.tmp"
            )
            temporary_metadata = paths.metadata.with_name(
                f".{paths.metadata.name}.{token}.tmp"
            )
            joblib.dump(
                pipeline,
                temporary_artifact,
                compress=int(
                    config["artifacts"]["registry"][candidate.model_key][
                        "joblib_compression"
                    ]
                ),
            )
            artifact_sha256 = _sha256_file(temporary_artifact)
            metadata = _classical_development_metadata(
                candidate.model_key,
                candidate,
                config,
                artifact_sha256=artifact_sha256,
                dataset_identity=DatasetIdentity(
                    manifest_fingerprint=expected_manifest_fingerprint,
                    split_fingerprint=expected_split_fingerprint,
                ),
                fit_record_count=int(training_indices.size),
                selection_evidence_sha256=selection_evidence_sha256,
            )
            temporary_metadata.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            staged.append(
                (
                    temporary_artifact,
                    temporary_metadata,
                    paths.artifact,
                    paths.metadata,
                )
            )
            records.append(
                {
                    "model_key": candidate.model_key,
                    "candidate_id": candidate.candidate_id,
                    "fit_record_count": int(training_indices.size),
                    "validation_rows_fit": 0,
                    "test_rows_fit": 0,
                    "fit_duration_seconds": fit_duration,
                    "artifact_sha256": artifact_sha256,
                }
            )
            del pipeline

        for temporary_artifact, temporary_metadata, artifact_path, metadata_path in staged:
            os.replace(temporary_artifact, artifact_path)
            os.replace(temporary_metadata, metadata_path)
    finally:
        for temporary_artifact, temporary_metadata, _artifact, _metadata in staged:
            temporary_artifact.unlink(missing_ok=True)
            temporary_metadata.unlink(missing_ok=True)

    return records


def _classical_final_refit_metadata(
    result: ClassicalFinalRefitResult,
    candidate: Any,
    config: Config,
    *,
    artifact_sha256: str,
    dataset_identity: DatasetIdentity,
    plan: FinalRefitPlan,
    selection_evidence_sha256: str,
) -> dict[str, Any]:
    metadata = _classical_development_metadata(
        result.model_key,
        candidate,
        config,
        artifact_sha256=artifact_sha256,
        dataset_identity=dataset_identity,
        fit_record_count=result.fit_record_count,
        selection_evidence_sha256=selection_evidence_sha256,
    )
    metadata.update(
        {
            "lifecycle": config["artifacts"]["lifecycle_profiles"][
                FINAL_REFIT_LIFECYCLE_PROFILE
            ],
            "fit_scope": "train_plus_validation",
            "fit_ids_sha256": result.fit_ids_sha256,
            "fit_record_count": result.fit_record_count,
            "training_rows_fit": plan.training_record_count,
            "validation_rows_fit": plan.validation_record_count,
            "test_rows_fit": 0,
        }
    )
    return metadata


def publish_classical_final_refit_artifacts(
    results: Sequence[ClassicalFinalRefitResult],
    candidates: Sequence[Any],
    config: Config,
    project_root: Path,
    *,
    dataset_identity: DatasetIdentity,
    plan: FinalRefitPlan,
    selection_evidence_sha256: str,
) -> list[dict[str, object]]:
    """Atomically stage and publish all three final classical artifact pairs."""
    expected_fit_count = plan.training_record_count + plan.validation_record_count
    if tuple(result.model_key for result in results) != CLASSICAL_MODEL_ORDER:
        raise ValueError("Final classical results are not in the required order")
    if tuple(candidate.model_key for candidate in candidates) != CLASSICAL_MODEL_ORDER:
        raise ValueError("Final classical candidates are not in the required order")
    if len(results) != len(candidates):
        raise ValueError("Final classical results and candidates do not align")
    for result, candidate in zip(results, candidates, strict=True):
        if result.candidate_id != candidate.candidate_id:
            raise ValueError("Final classical result candidate identity mismatch")
        if result.fit_record_count != expected_fit_count:
            raise ValueError("Final classical result fit count mismatch")
        if result.fit_ids_sha256 != plan.fit_ids_sha256:
            raise ValueError("Final classical result fit-ID fingerprint mismatch")

    resolved_root = project_root.resolve()
    output_paths = {
        model_key: configured_artifact_paths(
            model_key,
            config,
            resolved_root,
            lifecycle_profile=FINAL_REFIT_LIFECYCLE_PROFILE,
        )
        for model_key in CLASSICAL_MODEL_ORDER
    }
    existing_outputs = [
        path
        for paths in output_paths.values()
        for path in (paths.artifact, paths.metadata)
        if path.exists()
    ]
    if existing_outputs:
        names = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(
            f"Final classical outputs already exist; refusing overwrite: {names}"
        )

    staged: list[tuple[Path, Path, Path, Path]] = []
    records: list[dict[str, object]] = []
    try:
        for result, candidate in zip(results, candidates, strict=True):
            paths = output_paths[result.model_key]
            paths.artifact.parent.mkdir(parents=True, exist_ok=True)
            token = uuid4().hex
            temporary_artifact = paths.artifact.with_name(
                f".{paths.artifact.name}.{token}.tmp"
            )
            temporary_metadata = paths.metadata.with_name(
                f".{paths.metadata.name}.{token}.tmp"
            )
            staged.append(
                (
                    temporary_artifact,
                    temporary_metadata,
                    paths.artifact,
                    paths.metadata,
                )
            )
            joblib.dump(
                result.pipeline,
                temporary_artifact,
                compress=int(
                    config["artifacts"]["registry"][result.model_key][
                        "joblib_compression"
                    ]
                ),
            )
            artifact_sha256 = _sha256_file(temporary_artifact)
            metadata = _classical_final_refit_metadata(
                result,
                candidate,
                config,
                artifact_sha256=artifact_sha256,
                dataset_identity=dataset_identity,
                plan=plan,
                selection_evidence_sha256=selection_evidence_sha256,
            )
            temporary_metadata.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            records.append(
                {
                    "model_key": result.model_key,
                    "candidate_id": result.candidate_id,
                    "fit_record_count": result.fit_record_count,
                    "fit_ids_sha256": result.fit_ids_sha256,
                    "fit_duration_seconds": result.fit_duration_seconds,
                    "artifact_sha256": artifact_sha256,
                }
            )

        for temporary_artifact, temporary_metadata, artifact_path, metadata_path in staged:
            os.replace(temporary_artifact, artifact_path)
            os.replace(temporary_metadata, metadata_path)
    finally:
        for temporary_artifact, temporary_metadata, _artifact, _metadata in staged:
            temporary_artifact.unlink(missing_ok=True)
            temporary_metadata.unlink(missing_ok=True)

    return records


def run_configured_development_publication(
    project_root: Path,
    config_path: Path,
    source_checkpoint: Path,
    search_results_path: Path,
    search_checksum_path: Path,
    selection_path: Path,
    selection_checksum_path: Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Publish and freshly reload all four development-demo artifacts."""
    resolved_root = project_root.resolve()

    def under_root(path: Path) -> Path:
        resolved = path.resolve() if path.is_absolute() else (resolved_root / path).resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValueError("Development publication input escapes the project root")
        return resolved

    resolved_config = under_root(config_path)
    resolved_source_checkpoint = under_root(source_checkpoint)
    resolved_search_results = under_root(search_results_path)
    resolved_search_checksum = under_root(search_checksum_path)
    resolved_selection = under_root(selection_path)
    resolved_selection_checksum = under_root(selection_checksum_path)
    config = load_config(resolved_config)

    all_output_paths = {
        model_key: configured_artifact_paths(model_key, config, resolved_root)
        for model_key in (*CLASSICAL_MODEL_ORDER, "cnn")
    }
    existing_outputs = [
        path
        for paths in all_output_paths.values()
        for path in (paths.artifact, paths.metadata)
        if path.exists()
    ]
    if existing_outputs:
        names = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(
            f"Development artifact outputs already exist; refusing overwrite: {names}"
        )

    dataset_identity = load_authenticated_dataset_identity(config, resolved_root)
    reviewed_identity = load_reviewed_seed42_identity(
        resolved_root,
        dataset_identity,
        fingerprint_cnn_transform_configuration(config),
    )
    if _sha256_file(resolved_source_checkpoint) != reviewed_identity.checkpoint_sha256:
        raise ValueError(
            "CNN development source does not match reviewed seed-42 checkpoint"
        )
    validate_cnn_checkpoint(
        resolved_source_checkpoint,
        str(config["models"]["cnn"]["backbone"]),
    )
    classical_records = publish_classical_development_artifacts(
        resolved_root,
        config,
        search_results_path=resolved_search_results,
        search_checksum_path=resolved_search_checksum,
        selection_path=resolved_selection,
        selection_checksum_path=resolved_selection_checksum,
        progress=progress,
    )
    cnn_artifact_path = publish_cnn_development_artifact(
        resolved_source_checkpoint,
        config,
        resolved_root,
    )

    loaders = {
        "gaussian_naive_bayes": load_trusted_gaussian_naive_bayes_pipeline,
        "random_forest": load_trusted_random_forest_pipeline,
        "svm": load_trusted_svm_pipeline,
        "cnn": load_trusted_cnn_model,
    }
    reloaded_models = []
    for model_key, loader in loaders.items():
        if progress is not None:
            progress(f"Reloading {model_key}")
        loader(config, resolved_root)
        reloaded_models.append(model_key)

    return {
        "status": "completed",
        "artifact_role": config["artifacts"]["lifecycle"]["artifact_role"],
        "classical_models": classical_records,
        "cnn_artifact_path": cnn_artifact_path.relative_to(resolved_root).as_posix(),
        "reloaded_models": reloaded_models,
        "validation_rows_fit": 0,
        "test_rows_fit": 0,
        "test_rows_scored": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish all four training-only development-demo artifacts."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    parser.add_argument(
        "--cnn-checkpoint",
        type=Path,
        default=Path("reports/experiments/phase6_cnn_seed_42_weights.pt"),
    )
    parser.add_argument(
        "--search-results",
        type=Path,
        default=Path("reports/experiments/phase5_classical_search_results.json"),
    )
    parser.add_argument(
        "--search-checksum",
        type=Path,
        default=Path("reports/experiments/phase5_classical_search_results.sha256"),
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path("reports/experiments/phase5_classical_selection.json"),
    )
    parser.add_argument(
        "--selection-checksum",
        type=Path,
        default=Path("reports/experiments/phase5_classical_selection.sha256"),
    )
    args = parser.parse_args()
    report = run_configured_development_publication(
        args.project_root,
        args.config,
        args.cnn_checkpoint,
        args.search_results,
        args.search_checksum,
        args.selection,
        args.selection_checksum,
        progress=lambda message: print(message, flush=True),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
