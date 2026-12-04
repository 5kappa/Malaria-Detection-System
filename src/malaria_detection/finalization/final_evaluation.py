"""Fixed-prediction evidence for the authorized one-time final evaluation."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import roc_curve

from malaria_detection.artifacts import (
    load_trusted_cnn_model,
    load_trusted_gaussian_naive_bayes_pipeline,
    load_trusted_random_forest_pipeline,
    load_trusted_svm_pipeline,
)
from malaria_detection.classical.classical_validation import _validation_metrics
from malaria_detection.classical.feature_extraction import (
    _resolve_image_path,
    load_authenticated_manifest_rows,
)
from malaria_detection.dataset.manifest import (
    assert_partition_disjointness,
    fingerprint_split_assignments,
)
from malaria_detection.finalization.final_refit import build_final_refit_plan
from malaria_detection.inference import predict_classical_image, predict_cnn_image

MODEL_ORDER = ("cnn", "gaussian_naive_bayes", "random_forest", "svm")
OUTPUT_RELATIVE = Path("reports/experiments/phase10_final_evaluation")
PROTOCOL = {
    "device": "cpu",
    "torch_num_threads": 1,
    "prediction_order": "relative_path_ascending",
    "decision_rules": "native_frozen_no_reselection",
    "latency_probe": "synthetic_rgb_128_square_png",
    "score_absolute_tolerance": 1e-6,
    "repeated_opening": "refuse_existing_output_directory",
    "uncertainty_analysis": "deferred_fixed_predictions_only",
}


def write_evidence(path: Path, record: object) -> None:
    """Publish one immutable evidence file and flush it before continuing."""
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())


def load_test_rows(root: Path, config: dict, contract: dict) -> list[dict[str, str]]:
    """Authenticate membership only after the caller reserves an authorized run."""
    manifest_path = (root / config["paths"]["manifest_path"]).resolve()
    if not manifest_path.is_relative_to(root):
        raise ValueError("Manifest path escapes the project root")
    rows = load_authenticated_manifest_rows(
        manifest_path, contract["manifest_fingerprint"]
    )
    split = fingerprint_split_assignments(
        {
            Path(row["relative_path"]): row["partition"]
            for row in rows
            if row["partition"] != "excluded"
        }
    )
    if split != contract["split_fingerprint"]:
        raise ValueError("Final evaluation split fingerprint mismatch")
    if any(row.get("split_fingerprint") != split for row in rows):
        raise ValueError(
            "Final evaluation manifest declares inconsistent split identity"
        )
    assert_partition_disjointness(rows)
    plan = build_final_refit_plan(rows)
    actual_plan = asdict(plan)
    del actual_plan["fit_rows"]
    if actual_plan != contract["final_refit_plan"]:
        raise ValueError(
            "Final evaluation membership disagrees with the frozen refit plan"
        )
    test_rows = sorted(
        (row for row in rows if row["partition"] == "test"),
        key=lambda row: row["relative_path"],
    )
    if {row["label"] for row in test_rows} != {"0", "1"}:
        raise ValueError("Final evaluation requires both binary test classes")
    raw_root = (root / config["paths"]["raw_images_dir"]).resolve()
    for row in test_rows:
        _, path = _resolve_image_path(root, row["relative_path"])
        if not path.is_relative_to(raw_root):
            raise ValueError("Test image escapes the configured raw image directory")
    return test_rows


def load_final_model(model_key: str, config: dict, root: Path) -> Any:
    """Use the existing offline, fitted-artifact validation boundaries."""
    loaders = {
        "cnn": load_trusted_cnn_model,
        "gaussian_naive_bayes": load_trusted_gaussian_naive_bayes_pipeline,
        "random_forest": load_trusted_random_forest_pipeline,
        "svm": load_trusted_svm_pipeline,
    }
    return loaders[model_key](
        config, root, lifecycle_profile="final_refit_pending_test"
    )


def predict(model_key: str, model: Any, image_bytes: bytes, config: dict):
    """Preserve native class decisions and uncalibrated score semantics."""
    if model_key == "cnn":
        return predict_cnn_image(model, image_bytes, config)
    return predict_classical_image(model_key, model, image_bytes, config)


def prediction_record(
    root: Path,
    row: dict,
    model_key: str,
    model: Any,
    config: dict,
) -> dict:
    image_id, path = _resolve_image_path(root, row["relative_path"])
    image_bytes = path.read_bytes()
    if hashlib.sha256(image_bytes).hexdigest() != row["sha256"]:
        raise ValueError(f"Test image checksum mismatch: {image_id}")
    result = predict(model_key, model, image_bytes, config)
    record = asdict(result)
    if result.model_key != model_key or result.predicted_label not in (0, 1):
        raise ValueError("Final inference returned an invalid prediction identity")
    score_config = config["models"][model_key]["score"]
    if (
        result.score_type != score_config["type"]
        or result.decision_boundary != score_config["decision_boundary"]
        or result.calibrated is not False
        or not math.isfinite(result.model_score)
        or not math.isfinite(result.elapsed_seconds)
        or result.elapsed_seconds < 0
    ):
        raise ValueError(
            "Final inference score semantics drifted from the frozen contract"
        )
    record.update(
        {
            "image_id": image_id,
            "image_sha256": row["sha256"],
            "canonical_patient_id": row["canonical_patient_id"],
            "leakage_group_id": row["leakage_group_id"],
            "true_label": int(row["label"]),
        }
    )
    return record


def benchmark_synthetic(model_key: str, model: Any, config: dict) -> dict:
    """Measure the configured latency repetitions without reusing a test image."""
    buffer = io.BytesIO()
    Image.new("RGB", (128, 128), (127, 63, 191)).save(buffer, format="PNG")
    image_bytes = buffer.getvalue()
    for _ in range(config["evaluation"]["latency_warmup_runs"]):
        predict(model_key, model, image_bytes, config)
    durations = []
    for _ in range(config["evaluation"]["latency_measurement_runs"]):
        started = time.perf_counter()
        predict(model_key, model, image_bytes, config)
        durations.append(time.perf_counter() - started)
    return {
        "input": PROTOCOL["latency_probe"],
        "warmup_runs": config["evaluation"]["latency_warmup_runs"],
        "measurement_runs": len(durations),
        "mean_seconds": float(np.mean(durations)),
        "std_seconds": float(np.std(durations)),
        "includes": "decode_preprocess_features_and_native_prediction_no_file_io",
    }


def summarize_predictions(records: list[dict]) -> dict:
    labels = np.asarray([record["true_label"] for record in records])
    predictions = np.asarray([record["predicted_label"] for record in records])
    scores = np.asarray([record["model_score"] for record in records])
    metrics, counts = _validation_metrics(labels, predictions, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    durations = [record["elapsed_seconds"] for record in records]
    return {
        "record_count": len(records),
        "metrics": metrics,
        "confusion_matrix": {"label_order": [0, 1], **counts},
        "false_negative_ids": [
            record["image_id"]
            for record in records
            if record["true_label"] == 1 and record["predicted_label"] == 0
        ],
        "false_positive_ids": [
            record["image_id"]
            for record in records
            if record["true_label"] == 0 and record["predicted_label"] == 1
        ],
        "roc_curve": {
            "false_positive_rate": fpr.tolist(),
            "true_positive_rate": tpr.tolist(),
            "thresholds": [float(t) if math.isfinite(t) else None for t in thresholds],
            "null_threshold_means": "positive_infinity",
        },
        "test_single_pass_latency": {
            "mean_seconds": float(np.mean(durations)),
            "std_seconds": float(np.std(durations)),
            "includes": "decode_preprocess_features_and_native_prediction_no_file_io",
        },
    }


def evaluate_model(
    root: Path,
    rows: list[dict],
    model_key: str,
    config: dict,
    output: Path,
) -> dict:
    model = load_final_model(model_key, config, root)
    latency = benchmark_synthetic(model_key, model, config)
    records = []
    prediction_path = output / f"{model_key}_predictions.jsonl"
    with prediction_path.open("x", encoding="utf-8", newline="\n") as handle:
        for index, row in enumerate(rows, start=1):
            record = prediction_record(root, row, model_key, model, config)
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            records.append(record)
            if index % 100 == 0 or index == len(rows):
                print(f"{model_key}: saved {index}/{len(rows)} predictions", flush=True)
    report = summarize_predictions(records)
    report["synthetic_latency_benchmark"] = latency
    return report
