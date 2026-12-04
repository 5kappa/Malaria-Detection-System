"""Descriptive patient bootstrap of authenticated saved predictions; no inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import malaria_detection
from malaria_detection.dataset.data import compute_sha256
from malaria_detection.dataset.manifest import (
    assert_partition_disjointness,
    fingerprint_manifest,
    fingerprint_split_assignments,
)
from malaria_detection.reporting.environment_report import build_environment_report

COMPLETION = "reports/experiments/phase10_final_evaluation_completion.json"
LOCAL = "reports/experiments/phase10_final_evaluation"
METRICS = ("recall", "f1", "precision", "specificity", "balanced_accuracy", "roc_auc")
MODELS = ("gaussian_naive_bayes", "random_forest", "svm", "cnn")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def validate_protocol(protocol: dict) -> None:
    """Refuse settings the implementation does not implement."""
    fixed = {
        "schema_version": 1,
        "scope": "post_evaluation_descriptive_fixed_predictions",
        "resampling_unit": "canonical_patient_id",
        "sampling": "unstratified_with_replacement",
        "estimand": "pooled_cell_metrics",
        "rng": "PCG64",
        "interval_method": "percentile",
        "quantile_method": "linear",
        "confidence_level": 0.95,
        "metrics": list(METRICS),
        "model_order": list(MODELS),
        "patient_order": "canonical_patient_id_ascending",
        "shared_draws_across_models": True,
        "undefined_metrics": "omit_per_metric_report_valid_and_undefined_counts_no_redraw",
        "grouping_gate": "one_to_one_patient_leakage_groups_and_no_manifest_exact_duplicates",
    }
    _require(all(protocol.get(k) == v for k, v in fixed.items()), "Unsupported protocol")
    _require(type(protocol["repetitions"]) is int and protocol["repetitions"] >= 2,
             "At least two repetitions required")
    _require(type(protocol["seed"]) is int and protocol["seed"] >= 0, "Invalid seed")


def weighted_metrics(labels, predictions, scores, weights) -> tuple[dict, dict]:
    """Integer weights retain repeated patients exactly as repeated cell rows."""
    tn, fp, fn, tp = (
        int(weights[(labels == true) & (predictions == predicted)].sum())
        for true, predicted in ((0, 0), (0, 1), (1, 0), (1, 1))
    )

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else float("nan")

    recall, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    auc = float("nan")
    if tp + fn and tn + fp:
        auc = float(roc_auc_score(labels, scores, sample_weight=weights))
    return {
        "recall": recall, "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "precision": ratio(tp, tp + fp), "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "roc_auc": auc, "accuracy": ratio(tp + tn, tp + tn + fp + fn),
    }, dict(zip(("true_negative", "false_positive", "false_negative", "true_positive"),
                (tn, fp, fn, tp), strict=True))


def patient_draws(patient_count: int, repetitions: int, seed: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    selections = rng.integers(0, patient_count, size=(repetitions, patient_count))
    return np.asarray([np.bincount(row, minlength=patient_count) for row in selections])


def interval(values: np.ndarray) -> dict:
    valid = values[np.isfinite(values)]
    endpoints = np.quantile(valid, [0.025, 0.975], method="linear").tolist() \
        if len(valid) >= 2 else [None, None]
    return {"lower": endpoints[0], "upper": endpoints[1],
            "valid_repetitions": len(valid), "undefined_repetitions": len(values) - len(valid)}


def authenticate_inputs(root: Path, protocol: dict) -> tuple[dict, list, dict, dict]:
    """Read only evidence/manifest files and fail before any output or draws."""
    hashes = {}

    def read(relative: str, expected: str | None = None) -> bytes:
        path = (root / relative).resolve()
        _require(path.is_relative_to(root), "Evidence path escapes evidence root")
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        _require(expected is None or digest == expected, "Evidence checksum mismatch: " + relative)
        hashes[relative] = digest
        return payload

    completion = json.loads(read(COMPLETION, protocol["completion_sha256"]))
    _require(completion["status"] == "complete" and completion["replay"]["status"] == "verified",
             "Completed evaluation and replay required")
    _require(set(completion["models"]) == set(MODELS), "Frozen model set mismatch")
    evidence = {key: json.loads(read(value["path"], value["sha256"]))
                for key, value in completion["evidence"].items()}
    summary = evidence["summary.json"]
    membership = evidence["membership.json"]
    _require(evidence["summary_checksum.json"]["summary_sha256"] == hashes[f"{LOCAL}/summary.json"],
             "Primary summary checksum mismatch")
    _require(summary["membership_sha256"] == hashes[f"{LOCAL}/membership.json"],
             "Primary membership checksum mismatch")
    contract = json.loads(read("reports/experiments/phase10_final_evaluation_contract.json",
                               completion["contract_sha256"]))
    prepared = json.loads(read("reports/experiments/phase10_final_evaluation_preflight.json"))["preflight"]
    preflight = dict(prepared)
    preflight_hash = preflight.pop("preflight_sha256")
    _require(hashlib.sha256(json.dumps(preflight, sort_keys=True, allow_nan=False).encode()).hexdigest()
             == preflight_hash == completion["preflight_sha256"], "Preflight identity mismatch")
    _require(summary["preflight"] == prepared
             == evidence["started.json"]["authorized_preflight"], "Primary preflight mismatch")
    _require(evidence["replay_verification/verified.json"] == completion["replay"],
             "Replay completion mismatch")
    _require(evidence["replay_verification/started.json"]["preflight_sha256"] == preflight_hash,
             "Replay start mismatch")
    for key in ("manifest_fingerprint", "split_fingerprint", "final_refit_plan", "artifact_pairs"):
        _require(completion[key] == contract[key] == prepared[key], "Frozen identity mismatch: " + key)
    read("configs/pipeline.json", completion["config_sha256"])
    read("reports/experiments/phase10_final_refit_progress.json", contract["refit_ledger_sha256"])
    read("data/interim/dataset_manifest.json", contract["manifest_metadata_sha256"])
    rows = list(csv.DictReader(io.StringIO(read("data/interim/dataset_manifest.csv").decode("utf-8"))))
    _require(fingerprint_manifest(rows) == completion["manifest_fingerprint"], "Manifest mismatch")
    _require(len({r["relative_path"] for r in rows}) == len(rows), "Duplicate manifest IDs")
    split = fingerprint_split_assignments({Path(r["relative_path"]): r["partition"]
                                          for r in rows if r["partition"] != "excluded"})
    _require(split == completion["split_fingerprint"]
             and all(r["split_fingerprint"] == split for r in rows), "Split mismatch")
    assert_partition_disjointness(rows)
    _require(len({r["sha256"] for r in rows}) == len(rows), "Exact duplicates require protocol review")
    fields = ("canonical_patient_id", "label", "leakage_group_id", "relative_path", "sha256")
    expected = [{k: r[k] for k in fields} for r in sorted(rows, key=lambda r: r["relative_path"])
                if r["partition"] == "test"]
    _require(membership["rows"] == expected, "Saved membership differs from trusted manifest")
    ids_hash = hashlib.sha256("\n".join(r["relative_path"] for r in expected).encode()).hexdigest()
    _require(membership["test_ids_sha256"] == ids_hash, "Test membership ID fingerprint mismatch")
    groups, patients, patient_labels = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in expected:
        groups[row["leakage_group_id"]].add(row["canonical_patient_id"])
        patients[row["canonical_patient_id"]].add(row["leakage_group_id"])
        patient_labels[row["canonical_patient_id"]].add(row["label"])
    _require(all(len(v) == 1 for v in groups.values())
             and all(len(v) == 1 for v in patients.values()), "Patient/leakage grouping requires review")
    cohort = {
        "test_cells": len(expected), "patients": len(patients),
        "positive_cells": sum(r["label"] == "1" for r in expected),
        "negative_cells": sum(r["label"] == "0" for r in expected),
        "positive_contributing_patients": sum("1" in v for v in patient_labels.values()),
        "negative_only_patients": sum(v == {"0"} for v in patient_labels.values()),
    }
    _require(all(v == protocol["expected_" + k] for k, v in cohort.items()), "Cohort mismatch")
    arrays = {}
    for model in MODELS:
        saved = completion["models"][model]
        _require(saved["predictions_sha256"] == summary["models"][model]["predictions_sha256"],
                 "Prediction identity mismatch")
        records = [json.loads(line) for line in read(f"{LOCAL}/{model}_predictions.jsonl",
                   saved["predictions_sha256"]).splitlines()]
        _require(len(records) == len(expected) == saved["record_count"], "Prediction count mismatch")
        for record, row in zip(records, expected, strict=True):
            _require(all(record[a] == row[b] for a, b in (
                ("image_id", "relative_path"), ("image_sha256", "sha256"),
                ("canonical_patient_id", "canonical_patient_id"), ("leakage_group_id", "leakage_group_id")))
                and record["true_label"] == int(row["label"]), "Prediction row identity mismatch")
            _require(record["model_key"] == model and record["predicted_label"] in (0, 1)
                     and record["predicted_class"] == ("Parasitized" if record["predicted_label"] else "Uninfected")
                     and math.isfinite(record["model_score"]), "Invalid saved prediction")
            _require(record["calibrated"] is False
                     and record["score_type"] == saved["native_score"]["type"]
                     and record["decision_boundary"] == saved["native_score"]["decision_boundary"],
                     "Saved score semantics mismatch")
        labels, predictions, scores = (np.asarray([r[k] for r in records])
                                      for k in ("true_label", "predicted_label", "model_score"))
        metrics, counts = weighted_metrics(labels, predictions, scores, np.ones(len(labels), dtype=int))
        for report in (saved, summary["models"][model]):
            _require(all(math.isclose(v, report["metrics"][k], rel_tol=0, abs_tol=1e-12)
                         for k, v in metrics.items()), "Observed metric mismatch")
            _require(all(report["confusion_matrix"][k] == v for k, v in counts.items()),
                     "Observed confusion count mismatch")
        arrays[model] = (labels, predictions, scores)
    return completion, expected, arrays, {"input_sha256": hashes, "cohort": cohort}


def _source_snapshot_paths(project_root: Path) -> list[Path]:
    """List implementation sources, including the executing analysis module."""
    package = project_root / "src/malaria_detection"
    return [Path(__file__).resolve(), *(package / name for name in
            ("dataset/data.py", "config.py", "dataset/manifest.py", "reporting/environment_report.py"))]


def run_bootstrap(project_root: Path, evidence_root: Path) -> Path:
    root, evidence_root = project_root.resolve(), evidence_root.resolve()
    config_path = root / "configs/patient_bootstrap.json"
    protocol_bytes = config_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    validate_protocol(protocol)
    completion, rows, arrays, audit = authenticate_inputs(evidence_root, protocol)
    output = root / "reports/experiments/patient_bootstrap" / protocol["analysis_date_local"]
    _require(not output.exists(), "Derived output exists; preserve it, do not rerun for nicer intervals")
    output.mkdir(parents=True)
    source_paths = _source_snapshot_paths(root)
    source_hashes = {}
    for path in source_paths:
        payload = path.read_bytes()
        (output / path.name).write_bytes(payload)
        source_hashes[path.relative_to(root).as_posix()] = hashlib.sha256(payload).hexdigest()
    (output / "protocol.json").write_bytes(protocol_bytes)
    start = {
        "started_at_utc": datetime.now(UTC).isoformat(), "protocol": protocol,
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(), **audit,
        "source_sha256": source_hashes,
        "git_base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).splitlines(),
        "environment": build_environment_report(("numpy", "scikit-learn", "scipy")),
        "status": "authenticated_before_bootstrap_draws",
    }
    _write_json(output / "started.json", start)
    patients = sorted({r["canonical_patient_id"] for r in rows})
    indices = {patient: index for index, patient in enumerate(patients)}
    cell_patients = np.asarray([indices[r["canonical_patient_id"]] for r in rows])
    draws = patient_draws(len(patients), protocol["repetitions"], protocol["seed"])
    cell_counts = draws @ np.bincount(cell_patients, minlength=len(patients))
    positives = np.bincount(cell_patients, weights=arrays[MODELS[0]][0], minlength=len(patients)).astype(int)
    positive_counts = draws @ positives
    unique_counts = np.count_nonzero(draws, axis=1)
    results = {}
    with (output / "replicates.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["model", "replicate", "cell_count", "unique_patients", *METRICS])
        for model in MODELS:
            values = np.full((len(draws), len(METRICS)), np.nan)
            for index, draw in enumerate(draws):
                metrics, _ = weighted_metrics(*arrays[model], draw[cell_patients])
                values[index] = [metrics[k] for k in METRICS]
                writer.writerow([model, index, int(cell_counts[index]), int(unique_counts[index]),
                                 *(v if math.isfinite(v) else "" for v in values[index])])
            results[model] = {"observed": completion["models"][model]["metrics"],
                              "intervals": {k: interval(values[:, i]) for i, k in enumerate(METRICS)}}
            print(f"Completed {model}: {len(draws)} fixed patient-cluster resamples", flush=True)
    for relative, digest in audit["input_sha256"].items():
        _require(compute_sha256(evidence_root / relative) == digest, "Evidence changed during analysis")
    _require(config_path.read_bytes() == protocol_bytes
             and all(compute_sha256(root / p) == h for p, h in source_hashes.items()),
             "Protocol/source changed during analysis")
    report = {
        **start, "status": "complete", "completed_at_utc": datetime.now(UTC).isoformat(),
        "models": results,
        "draw_multiplicity_sha256": hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest(),
        "draw_diagnostics": {
            "cell_count_min": int(cell_counts.min()), "cell_count_max": int(cell_counts.max()),
            "unique_patients_min": int(unique_counts.min()), "unique_patients_max": int(unique_counts.max()),
            "draws_without_positive_cells": int(np.sum(positive_counts == 0)),
            "draws_without_negative_cells": int(np.sum(positive_counts == cell_counts)),
        },
        "inference_run": False, "models_loaded": False, "retraining_run": False,
        "limitations": ["Approximate marginal percentile intervals from only 29 patients.",
                        "Conditional on fitted models; excludes training and selection variability.",
                        "Unstratified empirical patient mixture and pooled cell weighting.",
                        "No superiority tests, model reselection, or clinical generalization.",
                        "Uncalibrated scores; intervals are not individual prediction probabilities."],
        "disclaimer": "Educational research only; not a diagnostic system.",
    }
    _write_json(output / "report.json", report)
    _write_json(output / "checksums.json", {p.name: compute_sha256(p) for p in sorted(output.iterdir())})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", required=True, type=Path)
    args = parser.parse_args()
    print(run_bootstrap(Path(malaria_detection.__file__).resolve().parents[2], args.evidence_root))


if __name__ == "__main__":
    main()
