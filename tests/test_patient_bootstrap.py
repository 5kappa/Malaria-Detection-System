import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score, recall_score, roc_auc_score

import malaria_detection
from malaria_detection.dataset.manifest import (
    fingerprint_manifest,
    fingerprint_split_assignments,
)
from malaria_detection.reporting import patient_bootstrap as bootstrap


def test_patient_multiplicity_matches_explicit_cell_copies():
    labels = np.array([1, 1, 0, 1, 0, 0])
    predictions = np.array([1, 0, 1, 1, 0, 0])
    scores = np.array([0.8, 0.4, 0.4, 0.9, 0.2, 0.2])  # Include score ties.
    patients = np.array([0, 0, 0, 1, 1, 2])
    draw = np.array([2, 1, 0])  # Sample patient zero twice, one once, two never.
    weights = draw[patients]
    repeated = np.repeat(np.arange(len(labels)), weights)
    metrics, counts = bootstrap.weighted_metrics(labels, predictions, scores, weights)
    explicit, explicit_counts = bootstrap.weighted_metrics(
        labels[repeated], predictions[repeated], scores[repeated], np.ones(len(repeated), dtype=int),
    )
    assert len(repeated) == 8  # Three patient selections need not preserve six cells.
    assert counts == explicit_counts
    assert metrics == pytest.approx(explicit)
    assert metrics["recall"] == recall_score(labels[repeated], predictions[repeated])
    assert metrics["f1"] == f1_score(labels[repeated], predictions[repeated])
    assert metrics["roc_auc"] == roc_auc_score(labels[repeated], scores[repeated])
    assert metrics["recall"] != (0.5 + 0.5 + 1) / 3  # Not mean patient recall.


def test_draws_are_reproducible_patient_selections_with_replacement():
    draws = bootstrap.patient_draws(3, 100, 42)
    assert np.array_equal(draws, bootstrap.patient_draws(3, 100, 42))
    assert np.all(draws.sum(axis=1) == 3)
    assert np.any(draws == 0) and np.any(draws > 1)
    assert not np.array_equal(draws, bootstrap.patient_draws(3, 100, 43))


@pytest.mark.parametrize("labels,predictions,undefined", [
    ([0, 0], [0, 0], {"recall", "precision", "f1", "balanced_accuracy", "roc_auc"}),
    ([1, 1], [0, 0], {"precision", "specificity", "balanced_accuracy", "roc_auc"}),
])
def test_undefined_metrics_are_not_fabricated(labels, predictions, undefined):
    metrics, _ = bootstrap.weighted_metrics(
        np.array(labels), np.array(predictions), np.array([0.2, 0.3]), np.ones(2, dtype=int),
    )
    assert {k for k, v in metrics.items() if np.isnan(v)} == undefined


def test_interval_discloses_omissions_without_redrawing():
    result = bootstrap.interval(np.array([0.0, 0.5, 1.0, np.nan]))
    assert result == {"lower": 0.025, "upper": 0.975,
                      "valid_repetitions": 3, "undefined_repetitions": 1}
    assert bootstrap.interval(np.array([np.nan, 0.5]))["lower"] is None


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def synthetic_run(tmp_path, request):
    root, evidence = tmp_path / "code", tmp_path / "evidence"
    root.mkdir()
    protocol = json.loads(Path("configs/patient_bootstrap.json").read_text())
    protocol.update(repetitions=20, expected_test_cells=6, expected_patients=3,
                    expected_positive_cells=3, expected_negative_cells=3,
                    expected_positive_contributing_patients=2, expected_negative_only_patients=1)
    rows = []
    for i, label in enumerate([1, 1, 0, 1, 0, 0]):
        patient = ["A", "A", "A", "B", "B", "C"][i]
        rows.append({"relative_path": f"cell-{i}", "label": str(label),
                     "canonical_patient_id": patient, "leakage_group_id": patient,
                     "sha256": hashlib.sha256(str(i).encode()).hexdigest(), "partition": "test"})
    variant = getattr(request, "param", None)
    if variant == "merged_patients":
        for row in rows[:5]:
            row["leakage_group_id"] = "merged"
    elif variant == "exact_duplicates":
        rows[1]["sha256"] = rows[0]["sha256"]
    manifest_hash = fingerprint_manifest(rows)
    split_hash = fingerprint_split_assignments({Path(r["relative_path"]): "test" for r in rows})
    for row in rows:
        row["manifest_fingerprint"], row["split_fingerprint"] = manifest_hash, split_hash
    manifest = evidence / "data/interim/dataset_manifest.csv"
    manifest.parent.mkdir(parents=True)
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata_hash = _write(manifest.with_suffix(".json"), {})
    config_hash = _write(evidence / "configs/pipeline.json", {})
    ledger_hash = _write(evidence / "reports/experiments/phase10_final_refit_progress.json", {})
    contract = {"manifest_fingerprint": manifest_hash, "split_fingerprint": split_hash,
                "artifact_pairs": {}, "final_refit_plan": {}, "refit_ledger_sha256": ledger_hash,
                "manifest_metadata_sha256": metadata_hash}
    contract_hash = _write(evidence / "reports/experiments/phase10_final_evaluation_contract.json", contract)
    preflight = {**contract, "contract_sha256": contract_hash}
    preflight["preflight_sha256"] = hashlib.sha256(
        json.dumps(preflight, sort_keys=True, allow_nan=False).encode(),
    ).hexdigest()
    _write(evidence / "reports/experiments/phase10_final_evaluation_preflight.json", {"preflight": preflight})
    local = evidence / bootstrap.LOCAL
    membership_rows = [{k: v for k, v in r.items() if k in
                        ("relative_path", "label", "canonical_patient_id", "leakage_group_id", "sha256")}
                       for r in rows]
    membership_hash = _write(local / "membership.json", {
        "rows": membership_rows,
        "test_ids_sha256": hashlib.sha256("\n".join(r["relative_path"] for r in rows).encode()).hexdigest(),
    })
    models = {}
    for model in bootstrap.MODELS:
        records = [{"image_id": r["relative_path"], "image_sha256": r["sha256"],
                    "canonical_patient_id": r["canonical_patient_id"],
                    "leakage_group_id": r["leakage_group_id"], "model_key": model,
                    "true_label": int(r["label"]), "predicted_label": int(r["label"]),
                    "predicted_class": "Parasitized" if r["label"] == "1" else "Uninfected",
                    "model_score": float(r["label"]), "calibrated": False,
                    "score_type": "decision_margin", "decision_boundary": 0.0} for r in rows]
        path = local / f"{model}_predictions.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        labels = np.array([int(r["label"]) for r in rows])
        metrics, counts = bootstrap.weighted_metrics(labels, labels, labels.astype(float), np.ones(6, dtype=int))
        models[model] = {"metrics": metrics, "confusion_matrix": counts, "record_count": 6,
                         "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "native_score": {"type": "decision_margin", "decision_boundary": 0.0}}
    summary = {"preflight": preflight, "membership_sha256": membership_hash, "models": models}
    summary_hash = _write(local / "summary.json", summary)
    _write(local / "summary_checksum.json", {"summary_sha256": summary_hash})
    _write(local / "started.json", {"authorized_preflight": preflight})
    replay = {"status": "verified", "preflight_sha256": preflight["preflight_sha256"]}
    _write(local / "replay_verification/verified.json", replay)
    _write(local / "replay_verification/started.json", {"preflight_sha256": preflight["preflight_sha256"]})
    completion = {**contract, "contract_sha256": contract_hash, "config_sha256": config_hash,
                  "preflight_sha256": preflight["preflight_sha256"], "status": "complete",
                  "models": models, "replay": replay,
                  "evidence": {p.relative_to(local).as_posix(): {
                      "path": p.relative_to(evidence).as_posix(),
                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                      for p in local.rglob("*.json")}}
    protocol["completion_sha256"] = _write(evidence / bootstrap.COMPLETION, completion)
    _write(root / "configs/patient_bootstrap.json", protocol)
    return root, evidence, protocol


def _prepare_source_tree(root, monkeypatch):
    source = root / "src/malaria_detection/reporting/patient_bootstrap.py"
    monkeypatch.setattr(bootstrap, "__file__", str(source))
    for path in bootstrap._source_snapshot_paths(root):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic source\n")


def test_source_snapshots_select_relocated_implementations():
    root = Path(malaria_detection.__file__).resolve().parents[2]
    paths = bootstrap._source_snapshot_paths(root)
    assert [path.relative_to(root).as_posix() for path in paths] == [
        "src/malaria_detection/reporting/patient_bootstrap.py",
        "src/malaria_detection/dataset/data.py",
        "src/malaria_detection/config.py",
        "src/malaria_detection/dataset/manifest.py",
        "src/malaria_detection/reporting/environment_report.py",
    ]
    assert all(path.is_file() for path in paths)


def test_authentication_and_run_need_no_models_or_images(synthetic_run, monkeypatch):
    root, evidence, _ = synthetic_run
    monkeypatch.setattr(bootstrap.subprocess, "check_output", lambda *a, **k: "synthetic\n")
    # Source snapshots are supplied separately from evidence; no raw/model tree exists.
    _prepare_source_tree(root, monkeypatch)
    before = {p: p.read_bytes() for p in evidence.rglob("*") if p.is_file()}
    output = bootstrap.run_bootstrap(root, evidence)
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "complete"
    assert report["models_loaded"] is False and report["inference_run"] is False
    for model in bootstrap.MODELS:
        assert report["models"][model]["intervals"]["f1"]["upper"] == 1
    assert all(p.read_bytes() == payload for p, payload in before.items())
    checksums = json.loads((output / "checksums.json").read_text())
    assert all(hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
               for name, digest in checksums.items())
    for relative, digest in report["source_sha256"].items():
        implementation = root / relative
        snapshot = output / implementation.name
        assert snapshot.read_bytes() == implementation.read_bytes()
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == digest
    with pytest.raises(ValueError, match="Derived output exists"):
        bootstrap.run_bootstrap(root, evidence)


def test_source_change_during_bootstrap_is_rejected(synthetic_run, monkeypatch):
    root, evidence, _ = synthetic_run
    _prepare_source_tree(root, monkeypatch)
    monkeypatch.setattr(bootstrap.subprocess, "check_output", lambda *a, **k: "synthetic\n")
    original_draws = bootstrap.patient_draws

    def change_source(*args):
        bootstrap._source_snapshot_paths(root)[1].write_bytes(b"# changed\r\n")
        return original_draws(*args)

    monkeypatch.setattr(bootstrap, "patient_draws", change_source)
    with pytest.raises(ValueError, match="Protocol/source changed"):
        bootstrap.run_bootstrap(root, evidence)
    assert not list((root / "reports").rglob("report.json"))


@pytest.mark.parametrize("target", ["prediction", "membership", "manifest", "completion"])
def test_altered_evidence_is_rejected_before_outputs(synthetic_run, target):
    root, evidence, _ = synthetic_run
    relative = {"prediction": bootstrap.LOCAL + "/cnn_predictions.jsonl",
                "membership": bootstrap.LOCAL + "/membership.json",
                "manifest": "data/interim/dataset_manifest.csv",
                "completion": bootstrap.COMPLETION}[target]
    path = evidence / relative
    if target == "manifest":
        path.write_text(path.read_text().replace("cell-0", "changed"))
    else:
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum mismatch|Manifest mismatch"):
        bootstrap.run_bootstrap(root, evidence)
    assert not (root / "reports").exists()


def test_unsupported_protocol_is_rejected(synthetic_run):
    _, _, protocol = synthetic_run
    protocol["sampling"] = "image_level"
    with pytest.raises(ValueError, match="Unsupported protocol"):
        bootstrap.validate_protocol(protocol)


@pytest.mark.parametrize("synthetic_run", ["merged_patients", "exact_duplicates"], indirect=True)
def test_grouping_conflicts_require_protocol_review(synthetic_run):
    root, evidence, _ = synthetic_run
    with pytest.raises(ValueError, match="grouping requires review|Exact duplicates require protocol review"):
        bootstrap.run_bootstrap(root, evidence)
    assert not (root / "reports").exists()


def test_saved_metric_mismatch_is_rejected(synthetic_run):
    root, evidence, protocol = synthetic_run
    path = evidence / bootstrap.COMPLETION
    completion = json.loads(path.read_text())
    completion["models"]["cnn"]["metrics"]["recall"] = 0.1
    protocol["completion_sha256"] = _write(path, completion)
    _write(root / "configs/patient_bootstrap.json", protocol)
    with pytest.raises(ValueError, match="Observed metric mismatch"):
        bootstrap.run_bootstrap(root, evidence)
    assert not (root / "reports").exists()
