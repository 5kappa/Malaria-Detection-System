"""Run the locked classical searches on one persisted training-fold map."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler

from malaria_detection.config import load_config
from malaria_detection.feature_cache import (
    FeatureCache,
    fingerprint_feature_configuration,
    load_feature_cache,
)
from malaria_detection.feature_extraction import load_authenticated_manifest_rows
from malaria_detection.folds import FoldAssignments, load_fold_artifacts
from malaria_detection.registry import build_classical_pipeline

Config = Mapping[str, Any]
ProgressCallback = Callable[[int, int, str, int], None]


@dataclass(frozen=True)
class SearchCandidate:
    """One stable classical candidate in the locked search plan."""

    candidate_id: str
    model_key: str
    svm_branch: str | None
    parameters: dict[str, object]

    @property
    def pipeline_parameters(self) -> dict[str, object]:
        return {
            f"classifier__{key}": value for key, value in self.parameters.items()
        }


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _candidate_record(candidate: SearchCandidate) -> dict[str, object]:
    return {
        "candidate_id": candidate.candidate_id,
        "model_key": candidate.model_key,
        "svm_branch": candidate.svm_branch,
        "parameters": candidate.parameters,
    }


def enumerate_classical_candidates(config: Config) -> tuple[SearchCandidate, ...]:
    """Return the exact 7/30/21 candidate plan in deterministic order."""
    models_config = config["models"]
    candidates: list[SearchCandidate] = []

    gnb_space = models_config["gaussian_naive_bayes"]["search"]["parameter_space"]
    for index, value in enumerate(gnb_space["var_smoothing"], start=1):
        candidates.append(
            SearchCandidate(
                candidate_id=f"gaussian_naive_bayes-{index:02d}",
                model_key="gaussian_naive_bayes",
                svm_branch=None,
                parameters={"var_smoothing": value},
            )
        )

    rf_search = models_config["random_forest"]["search"]
    rf_space = rf_search["parameter_space"]
    sampled_rf_parameters = ParameterSampler(
        rf_space,
        n_iter=rf_search["candidate_count"],
        random_state=rf_search["random_seed"],
    )
    for index, parameters in enumerate(sampled_rf_parameters, start=1):
        candidates.append(
            SearchCandidate(
                candidate_id=f"random_forest-{index:02d}",
                model_key="random_forest",
                svm_branch=None,
                parameters=dict(parameters),
            )
        )

    svm_space = models_config["svm"]["search"]["parameter_space"]
    for index, value in enumerate(svm_space["linear"]["C"], start=1):
        candidates.append(
            SearchCandidate(
                candidate_id=f"svm-linear-{index:02d}",
                model_key="svm",
                svm_branch="linear",
                parameters={"C": value},
            )
        )
    rbf_index = 0
    for c_value in svm_space["rbf"]["C"]:
        for gamma in svm_space["rbf"]["gamma"]:
            rbf_index += 1
            candidates.append(
                SearchCandidate(
                    candidate_id=f"svm-rbf-{rbf_index:02d}",
                    model_key="svm",
                    svm_branch="rbf",
                    parameters={"C": c_value, "gamma": gamma},
                )
            )

    expected_counts = {
        "gaussian_naive_bayes": 7,
        "random_forest": 30,
        "svm": 21,
    }
    actual_counts = {
        model_key: sum(candidate.model_key == model_key for candidate in candidates)
        for model_key in expected_counts
    }
    if actual_counts != expected_counts or len(candidates) != 58:
        raise ValueError("Classical candidate plan does not match the locked 7/30/21 counts")
    if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
        raise ValueError("Classical candidate IDs must be unique")
    return tuple(candidates)


def _prediction_scores(pipeline: object, features: np.ndarray) -> np.ndarray:
    classifier = pipeline.named_steps["classifier"]  # type: ignore[attr-defined]
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(features)  # type: ignore[attr-defined]
        positive_index = list(classifier.classes_).index(1)
        return np.asarray(probabilities[:, positive_index], dtype=np.float64)
    return np.asarray(pipeline.decision_function(features), dtype=np.float64)  # type: ignore[attr-defined]


def _fold_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    return {
        "recall": float(recall_score(labels, predictions, pos_label=1)),
        "precision": float(
            precision_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "f1": float(f1_score(labels, predictions, pos_label=1)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "specificity": float(recall_score(labels, predictions, pos_label=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def _summarize_candidate(folds: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    successful = [fold for fold in folds if fold["status"] == "completed"]
    if len(successful) != len(folds):
        return {"status": "failed", "successful_fold_count": len(successful)}

    metric_names = tuple(successful[0]["metrics"])
    summary: dict[str, object] = {
        "status": "completed",
        "successful_fold_count": len(successful),
        "mean_fit_duration_seconds": float(
            np.mean([fold["fit_duration_seconds"] for fold in successful])
        ),
        "mean_score_duration_seconds": float(
            np.mean([fold["score_duration_seconds"] for fold in successful])
        ),
        "convergence_warning_count": sum(
            warning_record["category"] == ConvergenceWarning.__name__
            for fold in successful
            for warning_record in fold["warnings"]
        ),
    }
    for metric_name in metric_names:
        values = [fold["metrics"][metric_name] for fold in successful]
        summary[f"mean_{metric_name}"] = float(np.mean(values))
        summary[f"std_{metric_name}"] = float(np.std(values, ddof=0))
    summary["recall_variability"] = summary["std_recall"]
    return summary


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            output_file.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _filesystem_identity(path: Path) -> tuple[int, int] | None:
    """Return the device/inode identity for one existing filesystem object."""
    try:
        stat_result = path.stat()
    except FileNotFoundError:
        return None
    return stat_result.st_dev, stat_result.st_ino


def _paths_alias(first_path: Path, second_path: Path) -> bool:
    first_resolved = first_path.resolve()
    second_resolved = second_path.resolve()
    if first_resolved == second_resolved:
        return True

    first_identity = _filesystem_identity(first_resolved)
    return (
        first_identity is not None
        and first_identity == _filesystem_identity(second_resolved)
    )


def _validate_results_path(
    results_path: Path,
    protected_inputs: Mapping[str, Path],
) -> None:
    """Reject a search destination that resolves or aliases any trusted input."""
    for input_name, input_path in protected_inputs.items():
        if _paths_alias(results_path, input_path):
            raise ValueError(
                "Classical-search results path must be distinct from "
                f"the {input_name} input"
            )


RESUME_IDENTITY_KEYS = (
    "schema_version",
    "source_identity",
    "environment",
    "manifest_fingerprint",
    "split_fingerprint",
    "feature_fingerprint",
    "feature_cache_key",
    "feature_content_fingerprint",
    "fold_content_fingerprint",
    "candidate_plan_fingerprint",
    "candidate_count",
    "fit_count",
    "training_record_count",
    "candidate_plan",
)


def _load_resume_payload(
    results_path: Path,
    expected_payload: Mapping[str, object],
) -> dict[str, object]:
    """Load a compatible checkpoint without trusting candidate names alone."""
    if not results_path.exists():
        raise FileNotFoundError("Cannot resume because the search checkpoint is missing")
    checkpoint_object = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(checkpoint_object, dict):
        raise TypeError("Classical-search checkpoint must be a JSON object")
    checkpoint: dict[str, object] = checkpoint_object
    for key in RESUME_IDENTITY_KEYS:
        if checkpoint.get(key) != expected_payload[key]:
            raise ValueError(
                "Cannot resume a checkpoint with a different "
                f"{key.replace('_', ' ')}"
            )

    raw_results = checkpoint.get("candidates")
    if not isinstance(raw_results, list):
        raise TypeError("Classical-search checkpoint candidates must be a list")
    candidate_plan = expected_payload["candidate_plan"]
    if len(raw_results) > len(candidate_plan):  # type: ignore[arg-type]
        raise ValueError("Checkpoint contains more candidates than the locked plan")
    for index, result in enumerate(raw_results):
        if not isinstance(result, dict):
            raise TypeError("Checkpoint candidate results must be objects")
        expected_candidate = candidate_plan[index]  # type: ignore[index]
        for key in ("candidate_id", "model_key", "svm_branch", "parameters"):
            if result.get(key) != expected_candidate[key]:
                raise ValueError(
                    "Checkpoint candidate result does not match the locked plan at "
                    f"index {index}"
                )
        fold_results = result.get("folds")
        if not isinstance(fold_results, list):
            raise TypeError("Checkpoint candidate folds must be a list")
        if any(not isinstance(fold, dict) for fold in fold_results):
            raise TypeError("Checkpoint fold records must be objects")
        fold_numbers = [fold.get("fold") for fold in fold_results]
        if len(set(fold_numbers)) != len(fold_numbers):
            raise ValueError("Checkpoint candidate contains duplicate fold records")
        if any(fold not in range(5) for fold in fold_numbers):
            raise ValueError("Checkpoint candidate contains an invalid fold index")
    return checkpoint


def run_classical_searches(
    feature_cache: FeatureCache,
    fold_artifact: FoldAssignments,
    config: Config,
    results_path: Path,
    *,
    candidates: Sequence[SearchCandidate] | None = None,
    source_identity: Mapping[str, object] | None = None,
    progress_callback: ProgressCallback | None = None,
    resume: bool = False,
) -> dict[str, object]:
    """Fit every candidate on the exact persisted training-fold assignment."""
    if candidates is None:
        candidates = enumerate_classical_candidates(config)
    candidate_plan = [_candidate_record(candidate) for candidate in candidates]
    manifest_index = {
        record_id: index for index, record_id in enumerate(feature_cache.manifest_ids)
    }
    assignment_ids = tuple(fold_artifact.assignments)
    missing_ids = sorted(set(assignment_ids) - set(manifest_index))
    if missing_ids:
        raise ValueError(
            "Fold assignments contain an ID missing from the feature cache: "
            f"{missing_ids[0]}"
        )

    fold_indices: dict[int, np.ndarray] = {}
    for fold in range(int(config["cross_validation"]["folds"])):
        fold_indices[fold] = np.asarray(
            [
                manifest_index[record_id]
                for record_id, assigned_fold in fold_artifact.assignments.items()
                if assigned_fold == fold
            ],
            dtype=np.int64,
        )
    training_indices = np.asarray(
        [manifest_index[record_id] for record_id in assignment_ids],
        dtype=np.int64,
    )

    started_at = datetime.now(UTC).isoformat()
    current_source_identity = dict(source_identity or {})
    fresh_payload: dict[str, object] = {
        "schema_version": 1,
        "status": "running",
        "started_at_utc": started_at,
        "completed_at_utc": None,
        "source_identity": current_source_identity,
        "execution_source_identities": [current_source_identity],
        "resume_events": [],
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scikit_learn": version("scikit-learn"),
        },
        "manifest_fingerprint": fold_artifact.metadata["manifest_fingerprint"],
        "split_fingerprint": fold_artifact.metadata["split_fingerprint"],
        "feature_fingerprint": feature_cache.metadata["feature_fingerprint"],
        "feature_cache_key": feature_cache.metadata["cache_key"],
        "feature_content_fingerprint": feature_cache.metadata[
            "content_fingerprint"
        ],
        "fold_content_fingerprint": fold_artifact.metadata["content_fingerprint"],
        "candidate_plan_fingerprint": _sha256_json(candidate_plan),
        "candidate_count": len(candidates),
        "fit_count": len(candidates) * len(fold_indices),
        "training_record_count": int(training_indices.size),
        "candidate_plan": candidate_plan,
        "candidates": [],
    }
    if resume:
        payload = _load_resume_payload(results_path, fresh_payload)
        execution_identities = payload.get("execution_source_identities")
        if not isinstance(execution_identities, list):
            execution_identities = [payload.get("source_identity", {})]
        if current_source_identity not in execution_identities:
            execution_identities.append(current_source_identity)
        payload["execution_source_identities"] = execution_identities
        resume_events = payload.get("resume_events")
        if not isinstance(resume_events, list):
            resume_events = []
        resume_events.append(datetime.now(UTC).isoformat())
        payload["resume_events"] = resume_events
        payload["status"] = "running"
        payload["completed_at_utc"] = None
    else:
        payload = fresh_payload
    _write_json_atomic(results_path, payload)

    candidate_results: list[dict[str, object]] = list(payload["candidates"])
    candidate_positions = {
        str(result["candidate_id"]): index
        for index, result in enumerate(candidate_results)
    }
    existing_results = {
        result["candidate_id"]: result
        for result in candidate_results
    }
    completed_fits = 0
    total_fits = int(payload["fit_count"])
    for candidate in candidates:
        existing_result = existing_results.get(candidate.candidate_id, {})
        existing_folds = existing_result.get("folds", [])
        reusable_folds = {
            int(fold_result["fold"]): fold_result
            for fold_result in existing_folds
            if fold_result.get("status") == "completed"
        }
        candidate_result: dict[str, object] = {
            **_candidate_record(candidate),
            "folds": [reusable_folds[fold] for fold in sorted(reusable_folds)],
            "summary": None,
        }
        fold_results: list[dict[str, object]] = list(candidate_result["folds"])
        for fold, validation_indices in fold_indices.items():
            fit_indices = training_indices[
                ~np.isin(training_indices, validation_indices, assume_unique=True)
            ]
            if fold in reusable_folds:
                reusable_fold = reusable_folds[fold]
                if reusable_fold.get("fit_record_count") != int(fit_indices.size):
                    raise ValueError("Checkpoint fit row count does not match the fold")
                if reusable_fold.get("validation_record_count") != int(
                    validation_indices.size
                ):
                    raise ValueError(
                        "Checkpoint validation row count does not match the fold"
                    )
                completed_fits += 1
                continue
            pipeline = build_classical_pipeline(
                candidate.model_key,
                config,
                svm_branch=candidate.svm_branch,
            )
            pipeline.set_params(**candidate.pipeline_parameters)
            fold_result: dict[str, object] = {
                "fold": fold,
                "status": "running",
                "fit_record_count": int(fit_indices.size),
                "validation_record_count": int(validation_indices.size),
                "fit_duration_seconds": None,
                "score_duration_seconds": None,
                "metrics": None,
                "warnings": [],
                "error": None,
            }
            try:
                with warnings.catch_warnings(record=True) as caught_warnings:
                    warnings.simplefilter("always")
                    fit_started = time.perf_counter()
                    pipeline.fit(
                        feature_cache.features[fit_indices],
                        feature_cache.labels[fit_indices],
                    )
                    fold_result["fit_duration_seconds"] = (
                        time.perf_counter() - fit_started
                    )
                    score_started = time.perf_counter()
                    predictions = pipeline.predict(
                        feature_cache.features[validation_indices]
                    )
                    scores = _prediction_scores(
                        pipeline,
                        feature_cache.features[validation_indices],
                    )
                    fold_result["metrics"] = _fold_metrics(
                        feature_cache.labels[validation_indices],
                        np.asarray(predictions),
                        scores,
                    )
                    fold_result["score_duration_seconds"] = (
                        time.perf_counter() - score_started
                    )
                    fold_result["warnings"] = [
                        {
                            "category": warning.category.__name__,
                            "message": str(warning.message),
                        }
                        for warning in caught_warnings
                    ]
                fold_result["status"] = "completed"
            except Exception as error:  # noqa: BLE001 - errors are experiment evidence
                fold_result["status"] = "failed"
                fold_result["error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                }
            fold_results = [
                result for result in fold_results if result["fold"] != fold
            ]
            fold_results.append(fold_result)
            fold_results.sort(key=lambda result: int(result["fold"]))
            candidate_result["folds"] = fold_results
            completed_fits += 1
            candidate_position = candidate_positions.get(candidate.candidate_id)
            if candidate_position is None:
                candidate_positions[candidate.candidate_id] = len(candidate_results)
                candidate_results.append(candidate_result)
            else:
                candidate_results[candidate_position] = candidate_result
            payload["candidates"] = candidate_results
            _write_json_atomic(results_path, payload)
            if progress_callback is not None:
                progress_callback(
                    completed_fits,
                    total_fits,
                    candidate.candidate_id,
                    fold,
                )

        candidate_result["summary"] = _summarize_candidate(fold_results)
        candidate_position = candidate_positions.get(candidate.candidate_id)
        if candidate_position is None:
            candidate_positions[candidate.candidate_id] = len(candidate_results)
            candidate_results.append(candidate_result)
        else:
            candidate_results[candidate_position] = candidate_result
        payload["candidates"] = candidate_results
        _write_json_atomic(results_path, payload)

    payload["status"] = (
        "completed"
        if all(
            candidate["summary"]["status"] == "completed"  # type: ignore[index]
            for candidate in candidate_results
        )
        else "completed_with_errors"
    )
    payload["completed_at_utc"] = datetime.now(UTC).isoformat()
    _write_json_atomic(results_path, payload)
    return payload


def _source_identity_paths(project_root: Path) -> list[Path]:
    source_paths = sorted((project_root / "src" / "malaria_detection").glob("*.py"))
    source_paths.extend(
        [
            project_root / "configs" / "pipeline.json",
            project_root / "requirements.txt",
        ]
    )
    return source_paths


def _source_code_identity(project_root: Path) -> dict[str, object]:
    source_paths = _source_identity_paths(project_root)
    digest = hashlib.sha256()
    for path in source_paths:
        relative_path = path.relative_to(project_root).as_posix()
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "source_code_fingerprint": digest.hexdigest(),
        "source_file_count": len(source_paths),
    }


def run_configured_classical_searches(
    project_root: Path,
    config_path: Path,
    *,
    progress_callback: ProgressCallback | None = None,
    resume: bool = False,
) -> dict[str, object]:
    """Load authenticated local artifacts and run the configured searches."""
    resolved_root = project_root.resolve()
    config = load_config(config_path)
    paths = config["paths"]
    manifest_path = resolved_root / str(paths["manifest_path"])
    manifest_metadata_path = manifest_path.with_suffix(".json")
    fold_assignments_path = resolved_root / str(paths["fold_assignments_path"])
    fold_metadata_path = resolved_root / str(paths["fold_metadata_path"])
    feature_cache_path = resolved_root / str(paths["feature_cache_path"])
    feature_metadata_path = resolved_root / str(paths["feature_metadata_path"])
    results_path = resolved_root / str(paths["classical_search_results_path"])
    protected_inputs = {
        "configuration": config_path.resolve(),
        "manifest": manifest_path,
        "manifest metadata": manifest_metadata_path,
        "fold assignments": fold_assignments_path,
        "fold metadata": fold_metadata_path,
        "feature cache": feature_cache_path,
        "feature metadata": feature_metadata_path,
    }
    protected_inputs.update(
        {
            f"source identity file {path.relative_to(resolved_root).as_posix()}": path
            for path in _source_identity_paths(resolved_root)
        }
    )
    _validate_results_path(results_path, protected_inputs)
    manifest_metadata = json.loads(
        manifest_metadata_path.read_text(encoding="utf-8")
    )
    expected_manifest_fingerprint = str(manifest_metadata["manifest_fingerprint"])
    expected_split_fingerprint = str(manifest_metadata["split_fingerprint"])
    manifest_rows = load_authenticated_manifest_rows(
        manifest_path,
        expected_manifest_fingerprint,
    )
    fold_artifact = load_fold_artifacts(
        fold_assignments_path,
        fold_metadata_path,
        expected_manifest_rows=manifest_rows,
        cross_validation_config=config["cross_validation"],
        expected_manifest_fingerprint=expected_manifest_fingerprint,
        expected_split_fingerprint=expected_split_fingerprint,
    )
    feature_fingerprint = fingerprint_feature_configuration(
        config["image_preprocessing"]["shared"],
        config["image_preprocessing"]["classical"],
        config["features"],
    )
    feature_cache = load_feature_cache(
        feature_cache_path,
        feature_metadata_path,
        expected_feature_fingerprint=feature_fingerprint,
        expected_manifest_rows=manifest_rows,
        expected_feature_count=int(config["features"]["total_values"]),
        expected_feature_schema_version=int(config["features"]["schema_version"]),
    )
    return run_classical_searches(
        feature_cache,
        fold_artifact,
        config,
        results_path,
        source_identity=_source_code_identity(resolved_root),
        progress_callback=progress_callback,
        resume=resume,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the locked classical searches.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pipeline.json"),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a compatible checkpoint and rerun only unfinished folds.",
    )
    args = parser.parse_args()

    def report_progress(completed: int, total: int, candidate_id: str, fold: int) -> None:
        print(f"[{completed}/{total}] {candidate_id} fold={fold}", flush=True)

    result = run_configured_classical_searches(
        args.project_root,
        args.config,
        progress_callback=report_progress,
        resume=args.resume,
    )
    print(json.dumps({"status": result["status"]}, indent=2))


if __name__ == "__main__":
    main()
