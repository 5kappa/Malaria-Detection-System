"""Evaluate the three frozen classical baselines on validation exactly once."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import platform
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from malaria_detection.classical.classical_search import (
    FOLD_METRIC_NAMES,
    SearchCandidate,
    _source_code_identity,
    enumerate_classical_candidates,
    load_classical_search_evidence,
    select_advancing_classical_model_key,
    select_classical_family_candidate,
    select_svm_candidate,
)
from malaria_detection.classical.feature_cache import (
    FeatureCache,
    fingerprint_feature_configuration,
    load_feature_cache,
)
from malaria_detection.classical.feature_extraction import (
    load_authenticated_manifest_rows,
)
from malaria_detection.classical.registry import build_classical_pipeline
from malaria_detection.config import load_config
from malaria_detection.dataset.manifest import fingerprint_split_assignments

Config = Mapping[str, Any]
MODEL_ORDER = ("gaussian_naive_bayes", "random_forest", "svm")
SELECTION_KEYS = frozenset(
    {
        "schema_version",
        "selection_scope",
        "source_evidence",
        "selected_candidates",
        "advancing_classical_model",
        "benchmark_limitations",
        "validation_evidence_consulted",
        "test_evidence_consulted",
    }
)
SOURCE_EVIDENCE_FILES = {
    "search_results": "phase5_classical_search_results.json",
    "gnb_benchmark": "phase5_gnb_selection_benchmark.json",
    "svm_selection": "phase5_svm_selection.json",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_hashed_json(path: Path, checksum_path: Path, evidence_name: str) -> dict:
    checksum_parts = checksum_path.read_text(encoding="utf-8").split()
    if len(checksum_parts) != 2 or checksum_parts[1] != path.name:
        raise ValueError(f"{evidence_name} checksum record is malformed")
    actual_digest = _sha256_file(path)
    if not hmac.compare_digest(actual_digest, checksum_parts[0].lower()):
        raise ValueError(f"{evidence_name} does not match its SHA-256 record")
    decoded = json.loads(path.read_bytes())
    if not isinstance(decoded, dict):
        raise TypeError(f"{evidence_name} must be a JSON object")
    return decoded


def _require_equal(name: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise ValueError(f"Classical validation {name} does not match frozen evidence")


def _source_evidence_path(
    evidence_dir: Path,
    declared_name: object,
    expected_name: str,
) -> Path:
    if declared_name != expected_name:
        raise ValueError("Classical selection references an unexpected evidence file")
    path = (evidence_dir / expected_name).resolve()
    if path.parent != evidence_dir.resolve():
        raise ValueError("Classical selection evidence path escapes its directory")
    return path


def load_frozen_classical_candidates(
    selection_path: Path,
    selection_checksum_path: Path,
    search_results: Mapping[str, Any],
    config: Config,
) -> tuple[SearchCandidate, ...]:
    """Authenticate selection evidence and return its exact frozen candidates."""
    selection = _load_hashed_json(
        selection_path,
        selection_checksum_path,
        "Classical-selection evidence",
    )
    if set(selection) != SELECTION_KEYS or selection.get("schema_version") != 1:
        raise ValueError("Classical-selection evidence schema is incompatible")
    if selection.get("selection_scope") != "training_partition_grouped_cross_validation":
        raise ValueError("Classical-selection evidence has an invalid selection scope")
    if selection.get("validation_evidence_consulted") is not False:
        raise ValueError("Classical selection must precede validation evidence")
    if selection.get("test_evidence_consulted") is not False:
        raise ValueError("Classical selection must not consult test evidence")

    source_evidence = selection.get("source_evidence")
    if not isinstance(source_evidence, dict):
        raise TypeError("Classical-selection source evidence must be an object")
    evidence_dir = selection_path.resolve().parent
    search_path = _source_evidence_path(
        evidence_dir,
        source_evidence.get("search_results_path"),
        SOURCE_EVIDENCE_FILES["search_results"],
    )
    gnb_path = _source_evidence_path(
        evidence_dir,
        source_evidence.get("gnb_benchmark_path"),
        SOURCE_EVIDENCE_FILES["gnb_benchmark"],
    )
    svm_path = _source_evidence_path(
        evidence_dir,
        source_evidence.get("svm_selection_path"),
        SOURCE_EVIDENCE_FILES["svm_selection"],
    )
    for path, digest_key in (
        (search_path, "search_results_sha256"),
        (gnb_path, "gnb_benchmark_sha256"),
        (svm_path, "svm_selection_sha256"),
    ):
        _require_equal(digest_key, _sha256_file(path), source_evidence.get(digest_key))

    _require_equal(
        "search evidence payload",
        dict(search_results),
        json.loads(search_path.read_bytes()),
    )
    gnb_evidence = _load_hashed_json(
        gnb_path,
        gnb_path.with_suffix(".sha256"),
        "GNB-selection benchmark",
    )
    svm_evidence = _load_hashed_json(
        svm_path,
        svm_path.with_suffix(".sha256"),
        "SVM-selection evidence",
    )
    search_digest = _sha256_file(search_path)
    _require_equal(
        "GNB search evidence identity",
        gnb_evidence.get("search_evidence_sha256"),
        search_digest,
    )
    if gnb_evidence.get("validation_rows_used") != 0 or gnb_evidence.get(
        "test_rows_used"
    ) != 0:
        raise ValueError("GNB selection benchmark used holdout rows")
    svm_source = svm_evidence.get("source_evidence")
    if not isinstance(svm_source, dict):
        raise TypeError("SVM-selection source evidence must be an object")
    _require_equal("SVM search evidence identity", svm_source.get("sha256"), search_digest)
    clarification = svm_evidence.get("protocol_clarification")
    if not isinstance(clarification, dict):
        raise TypeError("SVM protocol clarification must be an object")
    if clarification.get("validation_evidence_consulted") is not False or clarification.get(
        "test_evidence_consulted"
    ) is not False:
        raise ValueError("SVM protocol clarification consulted holdout evidence")

    plan = {candidate.candidate_id: candidate for candidate in enumerate_classical_candidates(config)}
    evidence_candidates = search_results.get("candidates")
    if not isinstance(evidence_candidates, list):
        raise TypeError("Classical-search candidates must be a list")
    search_by_id = {
        str(candidate["candidate_id"]): candidate for candidate in evidence_candidates
    }
    selected_records = selection.get("selected_candidates")
    if not isinstance(selected_records, dict) or set(selected_records) != set(MODEL_ORDER):
        raise ValueError("Classical selection must freeze exactly three model families")

    frozen: list[SearchCandidate] = []
    selected_search_records: list[Mapping[str, Any]] = []
    for model_key in MODEL_ORDER:
        record = selected_records[model_key]
        if not isinstance(record, dict):
            raise TypeError("Frozen classical candidate records must be objects")
        candidate_id = record.get("candidate_id")
        if not isinstance(candidate_id, str) or candidate_id not in plan:
            raise ValueError("Frozen classical candidate ID is not in the locked plan")
        candidate = plan[candidate_id]
        _require_equal("candidate family", candidate.model_key, model_key)
        _require_equal("candidate parameters", record.get("parameters"), candidate.parameters)
        search_record = search_by_id.get(candidate_id)
        if search_record is None:
            raise ValueError("Frozen candidate is absent from authenticated search evidence")
        summary = search_record.get("summary")
        if not isinstance(summary, dict):
            raise TypeError("Frozen candidate search summary must be an object")
        for report_key, summary_key in (
            ("mean_recall", "mean_recall"),
            ("mean_f1", "mean_f1"),
            ("recall_variability", "recall_variability"),
        ):
            _require_equal(report_key, record.get(report_key), summary.get(summary_key))
        frozen.append(candidate)
        selected_search_records.append(search_record)

    svm_candidates = [
        candidate for candidate in evidence_candidates if candidate.get("model_key") == "svm"
    ]
    selected_svm = select_svm_candidate(svm_candidates, config)
    _require_equal("selected SVM", selected_svm["candidate_id"], frozen[2].candidate_id)
    _require_equal(
        "SVM decision record",
        svm_evidence.get("selected_candidate", {}).get("candidate_id"),
        frozen[2].candidate_id,
    )

    rf_candidates = [
        candidate
        for candidate in evidence_candidates
        if candidate.get("model_key") == "random_forest"
    ]
    selected_rf = select_classical_family_candidate(rf_candidates, "random_forest", config)
    _require_equal("selected Random Forest", selected_rf["candidate_id"], frozen[1].candidate_id)
    gnb_selected = gnb_evidence.get("selected_candidate")
    if not isinstance(gnb_selected, dict):
        raise TypeError("GNB-selection benchmark has no selected candidate")
    _require_equal("selected GNB", gnb_selected.get("candidate_id"), frozen[0].candidate_id)
    gnb_benchmark = gnb_selected.get("selection_benchmark")
    if not isinstance(gnb_benchmark, dict):
        raise TypeError("GNB-selection benchmark metrics are missing")
    for key in (
        "mean_inference_latency_seconds",
        "inference_latency_std_seconds",
        "serialized_artifact_bytes",
    ):
        _require_equal(f"GNB {key}", selected_records[MODEL_ORDER[0]].get(key), gnb_benchmark.get(key))

    advancing_key = select_advancing_classical_model_key(selected_search_records, config)
    advancing = selection.get("advancing_classical_model")
    if not isinstance(advancing, dict):
        raise TypeError("Advancing classical model evidence must be an object")
    _require_equal("advancing model", advancing.get("model_key"), advancing_key)
    _require_equal("advancing candidate", advancing.get("candidate_id"), frozen[2].candidate_id)
    return tuple(frozen)


def _partition_indices(
    feature_cache: FeatureCache,
    manifest_rows: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    positions = {record_id: index for index, record_id in enumerate(feature_cache.manifest_ids)}
    partitions: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for row in manifest_rows:
        partition = str(row["partition"])
        if partition not in partitions:
            continue
        record_id = str(row["relative_path"])
        try:
            partitions[partition].append(positions[record_id])
        except KeyError as error:
            raise ValueError("Manifest partition row is absent from feature cache") from error
    if any(not indices for indices in partitions.values()):
        raise ValueError("Classical validation requires train, validation, and sealed test rows")
    arrays = {
        name: np.asarray(indices, dtype=np.int64) for name, indices in partitions.items()
    }
    if set(arrays["train"]) & set(arrays["validation"]):
        raise ValueError("Training and validation cache indices overlap")
    if (set(arrays["train"]) | set(arrays["validation"])) & set(arrays["test"]):
        raise ValueError("Sealed test cache indices overlap development partitions")
    return arrays


def _prediction_scores(pipeline: object, features: np.ndarray) -> np.ndarray:
    classifier = pipeline.named_steps["classifier"]  # type: ignore[attr-defined]
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(features)  # type: ignore[attr-defined]
        positive_index = list(classifier.classes_).index(1)
        return np.asarray(probabilities[:, positive_index], dtype=np.float64)
    return np.asarray(pipeline.decision_function(features), dtype=np.float64)  # type: ignore[attr-defined]


def _validation_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> tuple[dict[str, float], dict[str, int]]:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    metrics = {
        "recall": float(recall_score(labels, predictions, pos_label=1)),
        "precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(labels, predictions, pos_label=1)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "specificity": float(recall_score(labels, predictions, pos_label=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }
    if tuple(metrics) != FOLD_METRIC_NAMES:
        raise RuntimeError("Validation metric order drifted from the classical contract")
    counts = {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    return metrics, counts


def classify_prediction_behavior(
    predictions: np.ndarray,
    specificity: float,
    policy: Mapping[str, object],
) -> dict[str, object]:
    """Apply the predeclared report-only degeneracy investigation rule."""
    prediction_array = np.asarray(predictions, dtype=np.int64)
    predicted_positive_count = int(np.sum(prediction_array == 1))
    predicted_negative_count = int(np.sum(prediction_array == 0))
    predicted_positive_rate = predicted_positive_count / int(prediction_array.size)
    predicted_classes = sorted(np.unique(prediction_array).tolist())
    if len(predicted_classes) == 1:
        status = str(policy["one_class_prediction_status"])
    elif (
        specificity < float(policy["severe_positive_bias_specificity_below"])
        or predicted_positive_rate
        > float(policy["severe_positive_bias_predicted_positive_rate_above"])
    ):
        status = "severely_positive_biased"
    else:
        status = "not_flagged"
    return {
        "status": status,
        "predicted_classes": predicted_classes,
        "predicted_positive_count": predicted_positive_count,
        "predicted_negative_count": predicted_negative_count,
        "predicted_positive_rate": predicted_positive_rate,
        "predicted_negative_rate": predicted_negative_count / int(prediction_array.size),
        "selection_effect": "report_only_no_reselection",
    }


def evaluate_frozen_classical_baselines(
    feature_cache: FeatureCache,
    manifest_rows: Sequence[Mapping[str, Any]],
    frozen_candidates: Sequence[SearchCandidate],
    config: Config,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Fit on train and evaluate each frozen candidate once on validation."""
    if tuple(candidate.model_key for candidate in frozen_candidates) != MODEL_ORDER:
        raise ValueError("Frozen candidates must contain the three model families in order")
    partitions = _partition_indices(feature_cache, manifest_rows)
    train_indices = partitions["train"]
    validation_indices = partitions["validation"]
    train_features = feature_cache.features[train_indices]
    train_labels = feature_cache.labels[train_indices]
    validation_features = feature_cache.features[validation_indices]
    validation_labels = feature_cache.labels[validation_indices]
    if set(np.unique(train_labels)) != {0, 1} or set(np.unique(validation_labels)) != {0, 1}:
        raise ValueError("Training and validation partitions must each contain both labels")

    policy = config["evaluation"]["classical_validation"]["degeneracy_policy"]
    reports: list[dict[str, object]] = []
    for candidate in frozen_candidates:
        pipeline = build_classical_pipeline(
            candidate.model_key,
            config,
            svm_branch=candidate.svm_branch,
        )
        pipeline.set_params(**candidate.pipeline_parameters)
        fit_started = time.perf_counter()
        pipeline.fit(train_features, train_labels)
        fit_duration = time.perf_counter() - fit_started

        predict_started = time.perf_counter()
        predictions = np.asarray(pipeline.predict(validation_features), dtype=np.int64)
        predict_duration = time.perf_counter() - predict_started
        score_started = time.perf_counter()
        scores = _prediction_scores(pipeline, validation_features)
        score_duration = time.perf_counter() - score_started
        metrics, counts = _validation_metrics(validation_labels, predictions, scores)
        behavior = classify_prediction_behavior(predictions, metrics["specificity"], policy)
        score_config = config["models"][candidate.model_key]["score"]
        reports.append(
            {
                "model_key": candidate.model_key,
                "display_name": config["models"][candidate.model_key]["display_name"],
                "candidate_id": candidate.candidate_id,
                "svm_branch": candidate.svm_branch,
                "parameters": candidate.parameters,
                "fit_record_count": int(train_indices.size),
                "validation_record_count": int(validation_indices.size),
                "test_rows_fit": 0,
                "test_rows_scored": 0,
                "metrics": metrics,
                "confusion_matrix": counts,
                "native_score": {
                    "type": score_config["type"],
                    "calibrated": score_config["calibrated"],
                    "decision_rule": score_config["decision_rule"],
                    "decision_boundary": score_config["decision_boundary"],
                },
                "timing": {
                    "fit_duration_seconds": fit_duration,
                    "predict_duration_seconds": predict_duration,
                    "score_duration_seconds": score_duration,
                    "prediction_seconds_per_record": predict_duration
                    / int(validation_indices.size),
                    "score_seconds_per_record": score_duration
                    / int(validation_indices.size),
                },
                "prediction_behavior": behavior,
            }
        )
    return reports, {name: int(indices.size) for name, indices in partitions.items()}


def _environment() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            package: version(package)
            for package in ("numpy", "scikit-learn", "joblib")
        },
    }


def _write_frozen_report_pair(
    report_path: Path,
    checksum_path: Path,
    report: Mapping[str, object],
) -> str:
    if report_path.resolve() == checksum_path.resolve():
        raise ValueError("Validation report and checksum paths must be distinct")
    if report_path.exists() or checksum_path.exists():
        raise FileExistsError("Frozen validation report artifacts already exist")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    checksum_path.parent.mkdir(parents=True, exist_ok=True)
    report_temporary: Path | None = None
    checksum_temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=report_path.parent,
            prefix=f".{report_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as report_file:
            report_temporary = Path(report_file.name)
            report_file.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        digest = _sha256_file(report_temporary)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=checksum_path.parent,
            prefix=f".{checksum_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as checksum_file:
            checksum_temporary = Path(checksum_file.name)
            checksum_file.write(f"{digest}  {report_path.name}\n")
        if os.name == "nt":
            report_temporary.rename(report_path)
            checksum_temporary.rename(checksum_path)
        else:
            os.link(report_temporary, report_path)
            os.link(checksum_temporary, checksum_path)
        return digest
    finally:
        for temporary_path in (report_temporary, checksum_temporary):
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def run_configured_classical_validation(
    project_root: Path,
    config_path: Path,
    search_results_path: Path,
    search_checksum_path: Path,
    selection_path: Path,
    selection_checksum_path: Path,
    report_path: Path,
    report_checksum_path: Path,
    *,
    prior_interrupted_attempt: bool = False,
) -> dict[str, object]:
    """Authenticate all inputs, run validation once, and freeze the report."""
    resolved_root = project_root.resolve()
    resolved_config = config_path.resolve()
    resolved_report = report_path.resolve()
    resolved_report_checksum = report_checksum_path.resolve()
    protected_inputs = {
        resolved_config,
        search_results_path.resolve(),
        search_checksum_path.resolve(),
        selection_path.resolve(),
        selection_checksum_path.resolve(),
    }
    if resolved_report in protected_inputs or resolved_report_checksum in protected_inputs:
        raise ValueError("Validation outputs must be distinct from authenticated inputs")
    if resolved_report.exists() or resolved_report_checksum.exists():
        raise FileExistsError("Frozen validation report artifacts already exist")

    config = load_config(resolved_config)
    paths = config["paths"]
    manifest_path = resolved_root / str(paths["manifest_path"])
    manifest_metadata_path = manifest_path.with_suffix(".json")
    feature_cache_path = resolved_root / str(paths["feature_cache_path"])
    feature_metadata_path = resolved_root / str(paths["feature_metadata_path"])
    manifest_metadata = json.loads(manifest_metadata_path.read_bytes())
    if not isinstance(manifest_metadata, dict):
        raise TypeError("Manifest metadata must be a JSON object")
    expected_manifest_fingerprint = manifest_metadata.get("manifest_fingerprint")
    expected_split_fingerprint = manifest_metadata.get("split_fingerprint")
    if not isinstance(expected_manifest_fingerprint, str) or not isinstance(
        expected_split_fingerprint, str
    ):
        raise TypeError("Manifest metadata fingerprints must be strings")
    manifest_rows = load_authenticated_manifest_rows(
        manifest_path,
        expected_manifest_fingerprint,
    )
    split_assignments = {
        Path(str(row["relative_path"])): str(row["partition"])
        for row in manifest_rows
        if row["partition"] != "excluded"
    }
    recomputed_split_fingerprint = fingerprint_split_assignments(split_assignments)
    _require_equal(
        "manifest split fingerprint",
        recomputed_split_fingerprint,
        expected_split_fingerprint,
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
    search_results = load_classical_search_evidence(
        search_results_path,
        search_checksum_path,
        config,
    )
    current_identities = {
        "manifest fingerprint": expected_manifest_fingerprint,
        "split fingerprint": recomputed_split_fingerprint,
        "feature fingerprint": feature_cache.metadata["feature_fingerprint"],
        "feature-cache key": feature_cache.metadata["cache_key"],
        "feature-cache content fingerprint": feature_cache.metadata["content_fingerprint"],
    }
    evidence_keys = {
        "manifest fingerprint": "manifest_fingerprint",
        "split fingerprint": "split_fingerprint",
        "feature fingerprint": "feature_fingerprint",
        "feature-cache key": "feature_cache_key",
        "feature-cache content fingerprint": "feature_content_fingerprint",
    }
    for identity_name, current_value in current_identities.items():
        _require_equal(identity_name, current_value, search_results[evidence_keys[identity_name]])

    frozen_candidates = load_frozen_classical_candidates(
        selection_path,
        selection_checksum_path,
        search_results,
        config,
    )
    model_reports, partition_counts = evaluate_frozen_classical_baselines(
        feature_cache,
        manifest_rows,
        frozen_candidates,
        config,
    )
    report: dict[str, object] = {
        "schema_version": 1,
        "status": "completed",
        "evaluation_scope": "validation_partition_once",
        "selection_effect": "report_only_no_reselection",
        "execution_history": {
            "completed_report_attempts": 1,
            "prior_interrupted_unreported_attempts": int(
                prior_interrupted_attempt
            ),
            "protocol_deviation": (
                {
                    "occurred": True,
                    "type": "interrupted_unreported_validation_attempt",
                    "model_completion": "unknown",
                    "metrics_observed": False,
                    "artifacts_written": False,
                    "selection_changed": False,
                    "interpretation": (
                        "The completion run may re-evaluate models completed in "
                        "memory before the interrupted attempt; no prior metric was "
                        "observed or used for a decision."
                    ),
                }
                if prior_interrupted_attempt
                else {"occurred": False}
            ),
        },
        "advancing_classical_model": {
            "model_key": "svm",
            "candidate_id": "svm-rbf-12",
            "unchanged_by_validation": True,
        },
        "validation_investigation_policy": config["evaluation"][
            "classical_validation"
        ],
        "partition_counts": partition_counts,
        "partition_usage": {
            "fit": {"train": partition_counts["train"], "validation": 0, "test": 0},
            "evaluation": {
                "train": 0,
                "validation": partition_counts["validation"],
                "test": 0,
            },
        },
        "models": model_reports,
        "provenance": {
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "manifest_fingerprint": expected_manifest_fingerprint,
            "split_fingerprint": expected_split_fingerprint,
            "feature_fingerprint": feature_cache.metadata["feature_fingerprint"],
            "feature_cache_key": feature_cache.metadata["cache_key"],
            "feature_content_fingerprint": feature_cache.metadata[
                "content_fingerprint"
            ],
            "config_sha256": _sha256_file(resolved_config),
            "manifest_raw_sha256": _sha256_file(manifest_path),
            "manifest_metadata_sha256": _sha256_file(manifest_metadata_path),
            "feature_metadata_sha256": _sha256_file(feature_metadata_path),
            "search_evidence_sha256": _sha256_file(search_results_path),
            "selection_evidence_sha256": _sha256_file(selection_path),
            "source_identity": _source_code_identity(resolved_root),
            "environment": _environment(),
            "rerun_command": (
                ".venv/Scripts/python.exe -m malaria_detection.classical.classical_validation "
                "--project-root . --config configs/pipeline.json"
                + (
                    " --prior-interrupted-attempt"
                    if prior_interrupted_attempt
                    else ""
                )
            ),
        },
        "test_evidence_consulted": False,
    }
    _write_frozen_report_pair(
        resolved_report,
        resolved_report_checksum,
        report,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen classical baselines once on validation."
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
        "--report",
        type=Path,
        default=Path("reports/experiments/phase5_classical_validation.json"),
    )
    parser.add_argument(
        "--report-checksum",
        type=Path,
        default=Path("reports/experiments/phase5_classical_validation.sha256"),
    )
    parser.add_argument(
        "--prior-interrupted-attempt",
        action="store_true",
        help=(
            "Record that a prior run may have evaluated validation rows in memory "
            "but produced no visible metrics or artifacts."
        ),
    )
    args = parser.parse_args()
    report = run_configured_classical_validation(
        args.project_root,
        args.config,
        args.search_results,
        args.search_checksum,
        args.selection,
        args.selection_checksum,
        args.report,
        args.report_checksum,
        prior_interrupted_attempt=args.prior_interrupted_attempt,
    )
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
