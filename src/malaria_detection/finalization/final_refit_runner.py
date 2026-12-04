"""Authenticated preflight for the sealed Phase 10 final refit."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from malaria_detection.artifact_publication import (
    load_reviewed_seed42_identity,
    publish_classical_final_refit_artifacts,
    publish_cnn_final_refit_artifact,
    validate_cnn_checkpoint,
)
from malaria_detection.artifacts import (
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
    FeatureCache,
    fingerprint_feature_configuration,
    load_feature_cache,
)
from malaria_detection.classical.feature_extraction import (
    load_authenticated_manifest_rows,
)
from malaria_detection.cnn.cnn_data import build_cnn_final_refit_loader
from malaria_detection.cnn.cnn_feasibility import build_stage1_model
from malaria_detection.config import load_config
from malaria_detection.finalization.final_refit import (
    build_final_refit_plan,
    fit_frozen_classical_candidates,
    select_classical_final_refit_data,
)
from malaria_detection.finalization.final_refit_checkpoint import (
    FinalRefitCheckpointIdentity,
    complete_final_refit_progress,
    completed_final_cnn_artifact_sha256,
    initialize_final_refit_progress,
    load_active_final_refit_checkpoint,
    read_final_refit_progress,
)
from malaria_detection.finalization.final_refit_training import (
    train_cnn_final_refit_resumable,
)

FINAL_LIFECYCLE_PROFILE = "final_refit_pending_test"
CLASSICAL_MODEL_ORDER = ("gaussian_naive_bayes", "random_forest", "svm")
DEFAULT_PROGRESS_PATH = Path("reports/experiments/phase10_final_refit_progress.json")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_code_fingerprint(project_root: Path) -> str:
    source_paths = sorted(
        (project_root / "src" / "malaria_detection").rglob("*.py"),
        key=lambda path: path.relative_to(project_root).as_posix(),
    )
    digest = hashlib.sha256()
    for path in source_paths:
        digest.update(path.relative_to(project_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _require_under_root(path: Path, project_root: Path, name: str) -> Path:
    resolved = path.resolve() if path.is_absolute() else (project_root / path).resolve()
    if not resolved.is_relative_to(project_root):
        raise ValueError(f"{name} escapes the project root")
    return resolved


def run_final_refit_preflight(
    project_root: Path,
    config_path: Path,
    search_results_path: Path,
    search_checksum_path: Path,
    selection_path: Path,
    selection_checksum_path: Path,
    cnn_checkpoint_path: Path,
    *,
    allow_existing_outputs: bool = False,
) -> dict[str, Any]:
    """Authenticate final-refit inputs without fitting or opening images."""
    resolved_root = project_root.resolve()
    resolved_config = _require_under_root(config_path, resolved_root, "Config path")
    resolved_search = _require_under_root(
        search_results_path,
        resolved_root,
        "Classical search path",
    )
    resolved_search_checksum = _require_under_root(
        search_checksum_path,
        resolved_root,
        "Classical search checksum path",
    )
    resolved_selection = _require_under_root(
        selection_path,
        resolved_root,
        "Classical selection path",
    )
    resolved_selection_checksum = _require_under_root(
        selection_checksum_path,
        resolved_root,
        "Classical selection checksum path",
    )
    resolved_cnn_checkpoint = _require_under_root(
        cnn_checkpoint_path,
        resolved_root,
        "CNN checkpoint path",
    )
    config = load_config(resolved_config)

    dataset_identity = load_authenticated_dataset_identity(config, resolved_root)
    manifest_path = resolved_root / str(config["paths"]["manifest_path"])
    manifest_rows = load_authenticated_manifest_rows(
        manifest_path,
        dataset_identity.manifest_fingerprint,
    )
    plan = build_final_refit_plan(manifest_rows)

    feature_cache_path = resolved_root / str(config["paths"]["feature_cache_path"])
    feature_metadata_path = resolved_root / str(
        config["paths"]["feature_metadata_path"]
    )
    if feature_cache_path.is_file() != feature_metadata_path.is_file():
        raise ValueError("Final refit feature cache pair is incomplete")
    if not feature_cache_path.is_file():
        raise FileNotFoundError("Final refit feature cache pair is missing")

    search_results = load_classical_search_evidence(
        resolved_search,
        resolved_search_checksum,
        config,
    )
    for field_name, expected_value in (
        ("manifest_fingerprint", dataset_identity.manifest_fingerprint),
        ("split_fingerprint", dataset_identity.split_fingerprint),
    ):
        if search_results.get(field_name) != expected_value:
            raise ValueError(
                f"Classical search {field_name} does not match the dataset identity"
            )
    candidates = load_frozen_classical_candidates(
        resolved_selection,
        resolved_selection_checksum,
        search_results,
        config,
    )
    expected_candidates = config["training"]["final_refit"][
        "classical_candidates"
    ]
    actual_candidates = {
        candidate.model_key: candidate.candidate_id for candidate in candidates
    }
    if actual_candidates != expected_candidates:
        raise ValueError("Frozen classical candidates do not match the final contract")
    if tuple(candidate.model_key for candidate in candidates) != CLASSICAL_MODEL_ORDER:
        raise ValueError("Frozen classical candidates are not in the required order")

    if not resolved_cnn_checkpoint.is_file():
        raise FileNotFoundError("Reviewed seed-42 CNN checkpoint is missing")
    transform_fingerprint = fingerprint_cnn_transform_configuration(config)
    reviewed_cnn = load_reviewed_seed42_identity(
        resolved_root,
        dataset_identity,
        transform_fingerprint,
    )
    checkpoint_sha256 = _sha256_file(resolved_cnn_checkpoint)
    if checkpoint_sha256 != reviewed_cnn.checkpoint_sha256:
        raise ValueError("CNN checkpoint does not match reviewed seed-42 evidence")
    validate_cnn_checkpoint(
        resolved_cnn_checkpoint,
        str(config["models"]["cnn"]["backbone"]),
    )

    final_outputs = {
        model_key: configured_artifact_paths(
            model_key,
            config,
            resolved_root,
            lifecycle_profile=FINAL_LIFECYCLE_PROFILE,
        )
        for model_key in (*CLASSICAL_MODEL_ORDER, "cnn")
    }
    existing_outputs = [
        path
        for paths in final_outputs.values()
        for path in (paths.artifact, paths.metadata)
        if path.exists()
    ]
    if existing_outputs and not allow_existing_outputs:
        names = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(
            "Final-refit outputs already exist; refusing overwrite: " + names
        )

    cnn_contract = config["training"]["final_refit"]["cnn"]
    return {
        "status": "ready",
        "lifecycle_profile": FINAL_LIFECYCLE_PROFILE,
        "manifest_fingerprint": dataset_identity.manifest_fingerprint,
        "split_fingerprint": dataset_identity.split_fingerprint,
        "config_sha256": _sha256_file(resolved_config),
        "source_code_fingerprint": _source_code_fingerprint(resolved_root),
        "fit_ids_sha256": plan.fit_ids_sha256,
        "partition_counts": {
            "train": plan.training_record_count,
            "validation": plan.validation_record_count,
            "test": plan.test_record_count,
            "excluded": plan.excluded_record_count,
        },
        "classical_candidates": actual_candidates,
        "cnn": {
            "backbone": cnn_contract["backbone"],
            "random_seed": cnn_contract["random_seed"],
            "stage1_epochs": cnn_contract["stage1_epochs"],
            "stage2_epochs": cnn_contract["stage2_epochs"],
            "checkpoint_sha256": checkpoint_sha256,
            "review_sha256": reviewed_cnn.review_sha256,
            "transform_fingerprint": transform_fingerprint,
        },
        "final_output_directories": {
            model_key: paths.artifact.parent.relative_to(resolved_root).as_posix()
            for model_key, paths in final_outputs.items()
        },
        "test_partition_opened": False,
        "training_started": False,
    }


def _final_checkpoint_identity(preflight: dict[str, Any]) -> FinalRefitCheckpointIdentity:
    cnn = preflight["cnn"]
    return FinalRefitCheckpointIdentity(
        manifest_fingerprint=str(preflight["manifest_fingerprint"]),
        split_fingerprint=str(preflight["split_fingerprint"]),
        fit_ids_sha256=str(preflight["fit_ids_sha256"]),
        config_sha256=str(preflight["config_sha256"]),
        source_code_fingerprint=str(preflight["source_code_fingerprint"]),
        transform_fingerprint=str(cnn["transform_fingerprint"]),
        backbone=str(cnn["backbone"]),
        random_seed=int(cnn["random_seed"]),
        stage1_epochs=int(cnn["stage1_epochs"]),
        stage2_epochs=int(cnn["stage2_epochs"]),
    )


def _classical_output_state(
    config: dict[str, Any],
    project_root: Path,
) -> str:
    paths = _classical_output_paths(config, project_root)
    present = sum(path.is_file() for path in paths)
    if present == 0:
        return "missing"
    if present == len(paths):
        return "complete"
    return "incomplete"


def _classical_output_paths(
    config: dict[str, Any],
    project_root: Path,
) -> list[Path]:
    return [
        path
        for model_key in CLASSICAL_MODEL_ORDER
        for artifact_paths in (
            configured_artifact_paths(
                model_key,
                config,
                project_root,
                lifecycle_profile=FINAL_LIFECYCLE_PROFILE,
            ),
        )
        for path in (artifact_paths.artifact, artifact_paths.metadata)
    ]


def _recover_incomplete_classical_outputs(
    config: dict[str, Any],
    project_root: Path,
    progress: dict[str, object],
) -> None:
    if progress.get("status") == "complete_pending_test":
        raise ValueError("Completed final classical artifact lineup is incomplete")
    for path in _classical_output_paths(config, project_root):
        path.unlink(missing_ok=True)


def _recover_incomplete_cnn_outputs(
    artifact_path: Path,
    metadata_path: Path,
    progress: dict[str, object],
    resume_checkpoint: dict[str, object] | None,
    identity: FinalRefitCheckpointIdentity,
) -> None:
    if progress.get("status") == "complete_pending_test":
        raise ValueError("Completed final CNN artifact pair is incomplete")
    if (
        resume_checkpoint is None
        or resume_checkpoint.get("stage") != 2
        or resume_checkpoint.get("completed_epoch") != identity.stage2_epochs
        or resume_checkpoint.get("stage_complete") is not True
    ):
        raise ValueError(
            "Incomplete final CNN publication requires an authenticated "
            "completed Stage-2 checkpoint"
        )
    artifact_path.unlink(missing_ok=True)
    metadata_path.unlink(missing_ok=True)


def _reload_final_classical_artifacts(
    config: dict[str, Any],
    project_root: Path,
) -> None:
    for loader in (
        load_trusted_gaussian_naive_bayes_pipeline,
        load_trusted_random_forest_pipeline,
        load_trusted_svm_pipeline,
    ):
        loader(
            config,
            project_root,
            lifecycle_profile=FINAL_LIFECYCLE_PROFILE,
        )


def _progress_printer(stage: int, record: Any) -> None:
    print(
        f"CNN Stage {stage} epoch {record.epoch}: "
        f"training_loss={record.training_loss:.6f} "
        f"duration_seconds={record.duration_seconds:.1f}",
        flush=True,
    )


def _verify_completed_cnn_artifact(
    progress: dict[str, object],
    artifact_path: Path,
) -> None:
    expected_sha256 = completed_final_cnn_artifact_sha256(progress)
    actual_sha256 = _sha256_file(artifact_path)
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise ValueError(
            "Final CNN artifact checksum does not match the completed ledger"
        )


def _validate_feature_cache_search_evidence(
    feature_cache: FeatureCache,
    search_results: dict[str, Any],
) -> None:
    expected_search_identities = {
        "feature_fingerprint": feature_cache.metadata["feature_fingerprint"],
        "feature_cache_key": feature_cache.metadata["cache_key"],
        "feature_content_fingerprint": feature_cache.metadata[
            "content_fingerprint"
        ],
    }
    for field_name, expected_value in expected_search_identities.items():
        if search_results[field_name] != expected_value:
            raise ValueError(
                f"Final-refit {field_name} does not match search evidence"
            )


def run_final_refit(
    project_root: Path,
    config_path: Path,
    search_results_path: Path,
    search_checksum_path: Path,
    selection_path: Path,
    selection_checksum_path: Path,
    cnn_checkpoint_path: Path,
    progress_path: Path,
    *,
    resume: bool,
) -> dict[str, Any]:
    """Run or resume the sealed final refit without evaluating test rows."""
    resolved_root = project_root.resolve()
    resolved_progress = _require_under_root(
        progress_path,
        resolved_root,
        "Final-refit progress path",
    )
    preflight = run_final_refit_preflight(
        project_root,
        config_path,
        search_results_path,
        search_checksum_path,
        selection_path,
        selection_checksum_path,
        cnn_checkpoint_path,
        allow_existing_outputs=resume,
    )
    identity = _final_checkpoint_identity(preflight)
    if resume:
        progress = read_final_refit_progress(
            resolved_progress,
            identity,
            allow_completed_source_drift=True,
        )
        if progress.get("status") == "complete_pending_test":
            resume_checkpoint = None
        else:
            resume_checkpoint = load_active_final_refit_checkpoint(
                progress,
                resolved_progress,
                identity,
            )
    else:
        progress = initialize_final_refit_progress(resolved_progress, identity)
        resume_checkpoint = None

    resolved_config = _require_under_root(config_path, resolved_root, "Config path")
    resolved_search = _require_under_root(
        search_results_path,
        resolved_root,
        "Classical search path",
    )
    resolved_search_checksum = _require_under_root(
        search_checksum_path,
        resolved_root,
        "Classical search checksum path",
    )
    resolved_selection = _require_under_root(
        selection_path,
        resolved_root,
        "Classical selection path",
    )
    resolved_selection_checksum = _require_under_root(
        selection_checksum_path,
        resolved_root,
        "Classical selection checksum path",
    )
    config = load_config(resolved_config)
    dataset_identity = load_authenticated_dataset_identity(config, resolved_root)
    manifest_path = resolved_root / str(config["paths"]["manifest_path"])
    manifest_rows = load_authenticated_manifest_rows(
        manifest_path,
        dataset_identity.manifest_fingerprint,
    )
    plan = build_final_refit_plan(manifest_rows)
    search_results = load_classical_search_evidence(
        resolved_search,
        resolved_search_checksum,
        config,
    )
    candidates = load_frozen_classical_candidates(
        resolved_selection,
        resolved_selection_checksum,
        search_results,
        config,
    )

    classical_state = _classical_output_state(config, resolved_root)
    if (
        progress.get("status") == "complete_pending_test"
        and classical_state != "complete"
    ):
        raise FileNotFoundError(
            "Completed final-refit ledger is missing the final classical "
            "artifact lineup"
        )
    if classical_state == "incomplete":
        if not resume:
            raise ValueError("Fresh final classical artifact lineup is incomplete")
        _recover_incomplete_classical_outputs(config, resolved_root, progress)
        classical_state = "missing"
    if classical_state == "complete":
        if not resume:
            raise FileExistsError("Fresh final refit found existing classical outputs")
        _reload_final_classical_artifacts(config, resolved_root)
    else:
        feature_fingerprint = fingerprint_feature_configuration(
            config["image_preprocessing"]["shared"],
            config["image_preprocessing"]["classical"],
            config["features"],
        )
        feature_cache = load_feature_cache(
            resolved_root / str(config["paths"]["feature_cache_path"]),
            resolved_root / str(config["paths"]["feature_metadata_path"]),
            expected_feature_fingerprint=feature_fingerprint,
            expected_manifest_rows=manifest_rows,
            expected_feature_count=int(config["features"]["total_values"]),
            expected_feature_schema_version=int(config["features"]["schema_version"]),
        )
        _validate_feature_cache_search_evidence(feature_cache, search_results)
        classical_data = select_classical_final_refit_data(plan, feature_cache)
        classical_results = fit_frozen_classical_candidates(
            classical_data,
            candidates,
            config,
        )
        publish_classical_final_refit_artifacts(
            classical_results,
            candidates,
            config,
            resolved_root,
            dataset_identity=dataset_identity,
            plan=plan,
            selection_evidence_sha256=_sha256_file(resolved_selection),
        )
        _reload_final_classical_artifacts(config, resolved_root)

    cnn_paths = configured_artifact_paths(
        "cnn",
        config,
        resolved_root,
        lifecycle_profile=FINAL_LIFECYCLE_PROFILE,
    )
    cnn_outputs_present = (cnn_paths.artifact.is_file(), cnn_paths.metadata.is_file())
    if any(cnn_outputs_present) and not all(cnn_outputs_present):
        if not resume:
            raise ValueError("Fresh final CNN artifact pair is incomplete")
        _recover_incomplete_cnn_outputs(
            cnn_paths.artifact,
            cnn_paths.metadata,
            progress,
            resume_checkpoint,
            identity,
        )
        cnn_outputs_present = (False, False)
    if all(cnn_outputs_present):
        if not resume:
            raise FileExistsError("Fresh final refit found existing CNN outputs")
        load_trusted_cnn_model(
            config,
            resolved_root,
            lifecycle_profile=FINAL_LIFECYCLE_PROFILE,
        )
        if progress.get("status") == "complete_pending_test":
            _verify_completed_cnn_artifact(progress, cnn_paths.artifact)
        elif progress.get("active_progress") is not None:
            progress = complete_final_refit_progress(
                progress,
                resolved_progress,
                identity,
                final_artifact_sha256=_sha256_file(cnn_paths.artifact),
            )
    else:
        if progress.get("status") == "complete_pending_test":
            raise FileNotFoundError(
                "Completed final-refit ledger is missing the final CNN artifact pair"
            )
        cnn_config = config["models"]["cnn"]
        batch_size = int(cnn_config["training_protocol"]["batch_size"])
        training_loader, loader_identity = build_cnn_final_refit_loader(
            manifest_rows,
            resolved_root,
            config["image_preprocessing"],
            str(cnn_config["backbone"]),
            batch_size=batch_size,
            seed=identity.random_seed,
        )
        if loader_identity["fit_ids_sha256"] != identity.fit_ids_sha256:
            raise ValueError("CNN final-refit loader identity mismatch")
        random.seed(identity.random_seed)
        np.random.seed(identity.random_seed)
        torch.manual_seed(identity.random_seed)
        model = build_stage1_model(
            identity.backbone,
            pretrained=resume_checkpoint is None,
        )
        torch_directml = importlib.import_module("torch_directml")
        if torch_directml.device_count() < 1:
            raise RuntimeError("DirectML did not detect a GPU")
        device = torch_directml.device(0)
        model, cnn_result, progress = train_cnn_final_refit_resumable(
            model,
            training_loader,
            device,
            identity=identity,
            progress=progress,
            progress_path=resolved_progress,
            resume_checkpoint=resume_checkpoint,
            progress_callback=_progress_printer,
        )
        publish_cnn_final_refit_artifact(
            model,
            cnn_result,
            config,
            resolved_root,
            dataset_identity=dataset_identity,
            plan=plan,
        )
        load_trusted_cnn_model(
            config,
            resolved_root,
            lifecycle_profile=FINAL_LIFECYCLE_PROFILE,
        )
        progress = complete_final_refit_progress(
            progress,
            resolved_progress,
            identity,
            final_artifact_sha256=_sha256_file(cnn_paths.artifact),
        )

    return {
        **preflight,
        "status": progress["status"],
        "training_started": True,
        "resumed": resume,
        "test_partition_opened": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preflight, run, or resume the sealed Phase 10 final refit."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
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
    parser.add_argument(
        "--cnn-checkpoint",
        type=Path,
        default=Path("reports/experiments/phase6_cnn_seed_42_weights.pt"),
    )
    parser.add_argument(
        "--progress-path",
        type=Path,
        default=DEFAULT_PROGRESS_PATH,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        report = run_final_refit_preflight(
            args.project_root,
            args.config,
            args.search_results,
            args.search_checksum,
            args.selection,
            args.selection_checksum,
            args.cnn_checkpoint,
        )
    else:
        report = run_final_refit(
            args.project_root,
            args.config,
            args.search_results,
            args.search_checksum,
            args.selection,
            args.selection_checksum,
            args.cnn_checkpoint,
            args.progress_path,
            resume=args.resume,
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
