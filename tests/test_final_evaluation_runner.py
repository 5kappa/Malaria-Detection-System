"""Synthetic contracts for the sealed final-evaluation preflight."""

import hashlib
import json
from pathlib import Path

import pytest

from malaria_detection.artifacts import (
    EXPECTED_CLASSICAL_SELECTIONS,
    fingerprint_cnn_transform_configuration,
)
from malaria_detection.classical.feature_cache import fingerprint_feature_configuration
from malaria_detection.finalization import final_evaluation as evaluation
from malaria_detection.finalization import final_evaluation_runner as runner
from malaria_detection.finalization.final_evaluation_runner import (
    run_final_evaluation_preflight,
)
from malaria_detection.inference import InferenceResult


def test_preflight_rejects_incomplete_refit_before_loading_other_inputs(
    tmp_path: Path,
) -> None:
    progress_path = tmp_path / "reports/experiments/phase10_final_refit_progress.json"
    progress_path.parent.mkdir(parents=True)
    progress_path.write_text(
        json.dumps({"status": "in_progress"}),
        encoding="utf-8",
    )

    # Missing config and dataset files make premature reads fail this test.
    config_path = tmp_path / "configs/pipeline.json"
    with pytest.raises(ValueError, match="not complete"):
        run_final_evaluation_preflight(tmp_path, config_path)


@pytest.mark.parametrize(
    ("progress", "error_type", "message"),
    [
        ([], TypeError, "must be a dictionary"),
        (
            {"status": "complete_pending_test", "final_cnn_artifact_sha256": "a" * 64},
            TypeError,
            "identity must be a dictionary",
        ),
        (
            {"status": "complete_pending_test", "final_cnn_artifact_sha256": "bad"},
            ValueError,
            "checksum",
        ),
    ],
)
def test_preflight_cannot_report_readiness_from_completion_status_alone(
    tmp_path: Path,
    progress: object,
    error_type: type[Exception],
    message: str,
) -> None:
    progress_path = tmp_path / "reports/experiments/phase10_final_refit_progress.json"
    progress_path.parent.mkdir(parents=True)
    progress_path.write_text(json.dumps(progress), encoding="utf-8")

    with pytest.raises(error_type, match=message):
        run_final_evaluation_preflight(tmp_path, tmp_path / "configs/pipeline.json")


def _write_completed_inputs(tmp_path: Path) -> Path:
    config_path = tmp_path / "configs/pipeline.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_bytes(Path("configs/pipeline.json").read_bytes())
    config = json.loads(config_path.read_bytes())
    training = config["training"]["final_refit"]["cnn"]
    manifest_path = tmp_path / config["paths"]["manifest_path"]
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_bytes(b"sealed placeholder; preflight must never parse this")
    (tmp_path / config["paths"]["raw_images_dir"]).mkdir(parents=True)
    progress_path = tmp_path / "reports/experiments/phase10_final_refit_progress.json"
    progress_path.parent.mkdir(parents=True)
    contract_path = progress_path.with_name("phase10_final_evaluation_contract.json")
    contract_bytes = Path(
        "reports/experiments/phase10_final_evaluation_contract.json"
    ).read_bytes()
    contract_path.write_bytes(contract_bytes)
    contract = json.loads(contract_bytes)
    sidecar_path = manifest_path.with_suffix(".json")
    sidecar_path.write_text(
        json.dumps(
            {
                key: contract[key]
                for key in ("manifest_fingerprint", "split_fingerprint")
            }
        ),
        encoding="utf-8",
    )
    contract["manifest_metadata_sha256"] = hashlib.sha256(
        sidecar_path.read_bytes()
    ).hexdigest()
    progress_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete_pending_test",
                "identity": {
                    "config_sha256": hashlib.sha256(
                        config_path.read_bytes()
                    ).hexdigest(),
                    "manifest_fingerprint": contract["manifest_fingerprint"],
                    "split_fingerprint": contract["split_fingerprint"],
                    "fit_ids_sha256": contract["final_refit_plan"]["fit_ids_sha256"],
                    "backbone": training["backbone"],
                    "random_seed": training["random_seed"],
                    "stage1_epochs": training["stage1_epochs"],
                    "stage2_epochs": training["stage2_epochs"],
                },
                "final_cnn_artifact_sha256": hashlib.sha256(
                    b"original weights"
                ).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    config = json.loads(config_path.read_bytes())
    plan = contract["final_refit_plan"]
    cnn = config["models"]["cnn"]
    training = config["training"]["final_refit"]["cnn"]
    metadata = {
        "schema_version": 3,
        "artifact_sha256": hashlib.sha256(b"original weights").hexdigest(),
        "artifact_type": "pytorch_state_dict_weights_only",
        "model_key": "cnn",
        "display_name": cnn["display_name"],
        "classes": ["Uninfected", "Parasitized"],
        "positive_class": "Parasitized",
        "score_type": cnn["score"]["type"],
        "decision_boundary": cnn["score"]["decision_boundary"],
        "lifecycle": config["artifacts"]["lifecycle_profiles"][
            "final_refit_pending_test"
        ],
        "manifest_fingerprint": contract["manifest_fingerprint"],
        "split_fingerprint": contract["split_fingerprint"],
        "fit_scope": "train_plus_validation",
        "fit_ids_sha256": plan["fit_ids_sha256"],
        "fit_record_count": plan["training_record_count"]
        + plan["validation_record_count"],
        "training_rows_fit": plan["training_record_count"],
        "validation_rows_fit": plan["validation_record_count"],
        "test_rows_fit": 0,
        "backbone": cnn["backbone"],
        "pretrained_weight_identifier": cnn["pretrained_weight_identifier"],
        "output_logits": 1,
        "transform_fingerprint": fingerprint_cnn_transform_configuration(config),
        "input_tensor_shape": [3, 128, 128],
        "training_seed": training["random_seed"],
        **{
            key: training[key]
            for key in (
                "stage1_epochs",
                "stage2_epochs",
                "early_stopping",
                "epoch_count_source",
                "augmentation_scope",
            )
        },
    }
    metadata_path = tmp_path / "models/final/cnn/metadata.json"
    metadata_path.parent.mkdir(parents=True)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    common_fields = (
        "schema_version",
        "classes",
        "positive_class",
        "lifecycle",
        "manifest_fingerprint",
        "split_fingerprint",
        "fit_scope",
        "fit_ids_sha256",
        "fit_record_count",
        "training_rows_fit",
        "validation_rows_fit",
        "test_rows_fit",
    )
    for model_key, selection in EXPECTED_CLASSICAL_SELECTIONS.items():
        model_config = config["models"][model_key]
        artifact_bytes = f"synthetic {model_key} pipeline".encode()
        classical_metadata = {
            **{field: metadata[field] for field in common_fields},
            **selection,
            "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
            "artifact_type": "sklearn_pipeline_joblib",
            "model_key": model_key,
            "display_name": model_config["display_name"],
            "score_type": model_config["score"]["type"],
            "decision_boundary": model_config["score"]["decision_boundary"],
            "feature_schema_version": config["artifacts"]["registry"][model_key][
                "compatibility"
            ]["feature_schema_version"],
            "feature_fingerprint": fingerprint_feature_configuration(
                config["image_preprocessing"]["shared"],
                config["image_preprocessing"]["classical"],
                config["features"],
            ),
            "expected_feature_count": config["features"]["total_values"],
        }
        model_dir = tmp_path / "models/final" / model_key
        model_dir.mkdir(parents=True)
        (model_dir / "pipeline.joblib").write_bytes(artifact_bytes)
        (model_dir / "metadata.json").write_text(
            json.dumps(classical_metadata), encoding="utf-8"
        )
    contract["artifact_pairs"] = {}
    contract["config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    contract["refit_ledger_sha256"] = hashlib.sha256(
        progress_path.read_bytes()
    ).hexdigest()
    for model_key in ("cnn", *EXPECTED_CLASSICAL_SELECTIONS):
        model_dir = tmp_path / "models/final" / model_key
        artifact_bytes = (
            b"original weights"
            if model_key == "cnn"
            else (model_dir / "pipeline.joblib").read_bytes()
        )
        contract["artifact_pairs"][model_key] = {
            "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
            "metadata_sha256": hashlib.sha256(
                (model_dir / "metadata.json").read_bytes()
            ).hexdigest(),
        }
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    return config_path


def _repin_fixture_metadata(tmp_path: Path, model_key: str) -> None:
    # Exercise semantic checks even when a draft contract pins incompatible metadata.
    contract_path = (
        tmp_path / "reports/experiments/phase10_final_evaluation_contract.json"
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    metadata_path = tmp_path / "models/final" / model_key / "metadata.json"
    contract["artifact_pairs"][model_key]["metadata_sha256"] = hashlib.sha256(
        metadata_path.read_bytes()
    ).hexdigest()
    contract_path.write_text(json.dumps(contract), encoding="utf-8")


@pytest.mark.parametrize(
    ("artifact_bytes", "error_type", "message"),
    [
        (b"original weights", None, None),
        (b"changed weights", ValueError, "checksum does not match"),
        (None, FileNotFoundError, None),
    ],
)
def test_preflight_checks_cnn_bytes_against_completed_ledger(
    tmp_path: Path,
    artifact_bytes: bytes | None,
    error_type: type[Exception] | None,
    message: str | None,
) -> None:
    config_path = _write_completed_inputs(tmp_path)
    if artifact_bytes is not None:
        artifact_path = tmp_path / "models/final/cnn/weights.pt"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_bytes(artifact_bytes)

    if error_type is None:
        report = run_final_evaluation_preflight(tmp_path, config_path)
        assert report["status"] == "ready_for_authorization"
        assert report["test_partition_opened"] is False
    else:
        with pytest.raises(error_type, match=message):
            run_final_evaluation_preflight(tmp_path, config_path)


def test_preflight_rejects_changed_config_before_reading_model_files(
    tmp_path: Path,
) -> None:
    config_path = _write_completed_inputs(tmp_path)
    config_path.write_bytes(config_path.read_bytes() + b"\n")

    # Even valid JSON must match the exact configuration used during refitting.
    with pytest.raises(ValueError, match="Config checksum does not match"):
        run_final_evaluation_preflight(tmp_path, config_path)


def test_preflight_rejects_missing_config_checksum(tmp_path: Path) -> None:
    config_path = _write_completed_inputs(tmp_path)
    progress_path = tmp_path / "reports/experiments/phase10_final_refit_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    del progress["identity"]["config_sha256"]
    progress_path.write_text(json.dumps(progress), encoding="utf-8")

    with pytest.raises(ValueError, match="Config checksum does not match"):
        run_final_evaluation_preflight(tmp_path, config_path)


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("positive_class", "Uninfected"),
        ("classes", ["Parasitized", "Uninfected"]),
        ("decision_boundary", 0.7),
        ("transform_fingerprint", "0" * 64),
        ("fit_ids_sha256", "0" * 64),
        ("test_rows_fit", 1),
    ],
)
def test_preflight_rejects_incompatible_cnn_metadata(
    tmp_path: Path,
    field: str,
    changed: object,
) -> None:
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    metadata_path = tmp_path / "models/final/cnn/metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[field] = changed
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    _repin_fixture_metadata(tmp_path, "cnn")

    with pytest.raises(ValueError, match=field):
        run_final_evaluation_preflight(tmp_path, config_path)


@pytest.mark.parametrize("field", ["manifest_fingerprint", "split_fingerprint"])
def test_preflight_rejects_contract_disagreement_with_ledger(
    tmp_path: Path,
    field: str,
) -> None:
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    contract_path = (
        tmp_path / "reports/experiments/phase10_final_evaluation_contract.json"
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract[field] = "0" * 64
    contract_path.write_text(json.dumps(contract), encoding="utf-8")

    with pytest.raises(ValueError, match=f"{field} disagrees with refit ledger"):
        run_final_evaluation_preflight(tmp_path, config_path)


@pytest.mark.parametrize("model_key", ["gaussian_naive_bayes", "random_forest", "svm"])
@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("candidate_id", "unselected-candidate"),
        ("feature_fingerprint", "0" * 64),
        ("decision_boundary", 0.7),
    ],
)
def test_preflight_rejects_incompatible_classical_metadata(
    tmp_path: Path,
    model_key: str,
    field: str,
    changed: object,
) -> None:
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    metadata_path = tmp_path / "models/final" / model_key / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[field] = changed
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    _repin_fixture_metadata(tmp_path, model_key)

    with pytest.raises(ValueError, match=field):
        run_final_evaluation_preflight(tmp_path, config_path)


@pytest.mark.parametrize("model_key", ["gaussian_naive_bayes", "random_forest", "svm"])
def test_preflight_rejects_changed_classical_bytes(
    tmp_path: Path,
    model_key: str,
) -> None:
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    (tmp_path / "models/final" / model_key / "pipeline.joblib").write_bytes(b"changed")

    with pytest.raises(
        ValueError, match="artifact checksum does not match evaluation contract"
    ):
        run_final_evaluation_preflight(tmp_path, config_path)


@pytest.mark.parametrize(
    "model_key", ["cnn", "gaussian_naive_bayes", "random_forest", "svm"]
)
def test_preflight_rejects_metadata_byte_changes(
    tmp_path: Path,
    model_key: str,
) -> None:
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    metadata_path = tmp_path / "models/final" / model_key / "metadata.json"
    metadata_path.write_bytes(metadata_path.read_bytes() + b"\n")

    with pytest.raises(
        ValueError, match="metadata checksum does not match evaluation contract"
    ):
        run_final_evaluation_preflight(tmp_path, config_path)


@pytest.mark.parametrize("model_key", ["gaussian_naive_bayes", "random_forest", "svm"])
def test_preflight_rejects_replacement_pair_that_agrees_with_itself(
    tmp_path: Path,
    model_key: str,
) -> None:
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    model_dir = tmp_path / "models/final" / model_key
    (model_dir / "pipeline.joblib").write_bytes(b"replacement")
    metadata_path = model_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["artifact_sha256"] = hashlib.sha256(b"replacement").hexdigest()
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(
        ValueError, match="artifact checksum does not match evaluation contract"
    ):
        run_final_evaluation_preflight(tmp_path, config_path)


def test_preflight_rejects_missing_artifact_pin(tmp_path: Path) -> None:
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    contract_path = (
        tmp_path / "reports/experiments/phase10_final_evaluation_contract.json"
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    del contract["artifact_pairs"]["svm"]
    contract_path.write_text(json.dumps(contract), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly four artifact pairs"):
        run_final_evaluation_preflight(tmp_path, config_path)


def test_preflight_never_opens_manifest(tmp_path: Path, monkeypatch) -> None:
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    manifest = tmp_path / "data/interim/dataset_manifest.csv"
    original = Path.open

    def guarded(path, *args, **kwargs):
        if path == manifest:
            pytest.fail("Sealed manifest must not be opened during preflight")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    report = run_final_evaluation_preflight(tmp_path, config_path)
    assert report["status"] == "ready_for_authorization"
    assert not (tmp_path / evaluation.OUTPUT_RELATIVE).exists()


@pytest.mark.parametrize("missing", [False, True])
def test_preflight_rejects_unusable_manifest_metadata(tmp_path: Path, missing: bool):
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    path = tmp_path / "data/interim/dataset_manifest.json"
    if missing:
        path.unlink()
        expected = FileNotFoundError
    else:
        path.write_text("{}", encoding="utf-8")
        expected = ValueError
    with pytest.raises(expected):
        run_final_evaluation_preflight(tmp_path, config_path)


@pytest.fixture
def synthetic_runtime(tmp_path, monkeypatch):
    config_path = _write_completed_inputs(tmp_path)
    (tmp_path / "models/final/cnn/weights.pt").write_bytes(b"original weights")
    rows = []
    for label in (0, 1):
        path = tmp_path / f"data/raw/cell_images/fake{label}.png"
        image_bytes = f"synthetic bytes {label}".encode()
        path.write_bytes(image_bytes)
        rows.append(
            {
                "relative_path": path.relative_to(tmp_path).as_posix(),
                "sha256": hashlib.sha256(image_bytes).hexdigest(),
                "canonical_patient_id": f"p{label}",
                "leakage_group_id": f"g{label}",
                "label": str(label),
                "partition": "test",
            }
        )

    def load_rows(*_args):
        assert (tmp_path / evaluation.OUTPUT_RELATIVE / "started.json").is_file()
        return rows

    def predict(model_key, _model, _bytes, config):
        score = config["models"][model_key]["score"]
        return InferenceResult(
            model_key,
            "Parasitized",
            1,
            0.9,
            score["type"],
            score["decision_boundary"],
            False,
            0.01,
        )

    monkeypatch.setattr(evaluation, "load_test_rows", load_rows)
    monkeypatch.setattr(evaluation, "load_final_model", lambda *_args: object())
    monkeypatch.setattr(evaluation, "predict", predict)
    monkeypatch.setattr(
        evaluation, "benchmark_synthetic", lambda *_args: {"synthetic": True}
    )
    preflight = run_final_evaluation_preflight(tmp_path, config_path)
    return config_path, preflight, rows


def test_opening_requires_explicit_authorization_before_preflight(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        runner,
        "run_final_evaluation_preflight",
        lambda *_a, **_kw: pytest.fail("unauthorized"),
    )
    with pytest.raises(PermissionError, match="Explicit test-opening authorization"):
        runner.run_final_evaluation(tmp_path, Path("configs/pipeline.json"))
    assert not (tmp_path / evaluation.OUTPUT_RELATIVE).exists()


def test_stale_authorization_does_not_reserve_run(tmp_path, synthetic_runtime):
    config_path, _, _ = synthetic_runtime
    with pytest.raises(ValueError, match="stale or incorrect"):
        runner.run_final_evaluation(
            tmp_path, config_path, open_test=True, preflight_sha256="0" * 64
        )
    assert not (tmp_path / evaluation.OUTPUT_RELATIVE).exists()


def test_primary_run_saves_fixed_predictions_and_refuses_second_opening(
    tmp_path, synthetic_runtime
):
    config_path, preflight, _ = synthetic_runtime
    summary = runner.run_final_evaluation(
        tmp_path,
        config_path,
        open_test=True,
        preflight_sha256=preflight["preflight_sha256"],
    )
    assert summary["status"] == "primary_complete_pending_replay"
    for model_key in runner.MODEL_ORDER:
        assert summary["models"][model_key]["record_count"] == 2
        assert summary["models"][model_key]["metrics"]["recall"] == 1.0
        assert summary["models"][model_key]["metrics"]["specificity"] == 0.0
    with pytest.raises(FileExistsError, match="refusing repeated test access"):
        runner.run_final_evaluation(
            tmp_path,
            config_path,
            open_test=True,
            preflight_sha256=preflight["preflight_sha256"],
        )
    with pytest.raises(ValueError, match="fresh process"):
        runner.verify_saved_predictions(tmp_path, config_path)


def test_interruption_preserves_reservation_and_does_not_retry(
    tmp_path, synthetic_runtime, monkeypatch
):
    config_path, preflight, _ = synthetic_runtime

    def fail_after_one(root, rows, model_key, config, output):
        (output / f"{model_key}_predictions.jsonl").write_text("partial evidence\n")
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluation, "evaluate_model", fail_after_one)
    with pytest.raises(KeyboardInterrupt):
        runner.run_final_evaluation(
            tmp_path,
            config_path,
            open_test=True,
            preflight_sha256=preflight["preflight_sha256"],
        )
    output = tmp_path / evaluation.OUTPUT_RELATIVE
    assert (
        json.loads((output / "failed.json").read_text())["error_type"]
        == "KeyboardInterrupt"
    )
    assert (output / "cnn_predictions.jsonl").read_text() == "partial evidence\n"
    with pytest.raises(FileExistsError):
        runner.run_final_evaluation(
            tmp_path,
            config_path,
            open_test=True,
            preflight_sha256=preflight["preflight_sha256"],
        )


def test_saved_prediction_replay_runs_in_fresh_process(tmp_path, synthetic_runtime):
    import subprocess
    import sys

    config_path, preflight, rows = synthetic_runtime
    runner.run_final_evaluation(
        tmp_path,
        config_path,
        open_test=True,
        preflight_sha256=preflight["preflight_sha256"],
    )
    (tmp_path / "synthetic_rows.json").write_text(json.dumps(rows), encoding="utf-8")
    script = """
import json, sys
from pathlib import Path
from malaria_detection.finalization import final_evaluation as e
from malaria_detection.finalization import final_evaluation_runner as r
from malaria_detection.inference import InferenceResult
root = Path(sys.argv[1])
output = root / e.OUTPUT_RELATIVE
summary = json.loads((output / "summary.json").read_text())
r.run_final_evaluation_preflight = lambda *a, **kw: summary["preflight"]
e.load_test_rows = lambda *a: json.loads((root / "synthetic_rows.json").read_text())
e.load_final_model = lambda *a: object()
def predict(key, model, image, config):
    score = config["models"][key]["score"]
    return InferenceResult(key, "Parasitized", 1, 0.9, score["type"], score["decision_boundary"], False, .01)
e.predict = predict
print(json.dumps(r.verify_saved_predictions(root, Path("configs/pipeline.json"))))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["status"] == "verified"
    assert report["record_count_per_model"] == 2
    assert report["pid"] != runner.os.getpid()
    second = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert second.returncode != 0
    assert "FileExistsError" in second.stderr


def test_atomic_reservation_prevents_concurrent_opening(
    tmp_path, synthetic_runtime, monkeypatch
):
    config_path, preflight, _ = synthetic_runtime
    output = tmp_path / evaluation.OUTPUT_RELATIVE
    output.mkdir()
    monkeypatch.setattr(
        runner, "run_final_evaluation_preflight", lambda *_a, **_kw: preflight
    )
    with pytest.raises(FileExistsError):
        runner.run_final_evaluation(
            tmp_path,
            config_path,
            open_test=True,
            preflight_sha256=preflight["preflight_sha256"],
        )
    assert list(output.iterdir()) == []


def test_input_drift_during_run_blocks_remaining_models(
    tmp_path, synthetic_runtime, monkeypatch
):
    config_path, preflight, _ = synthetic_runtime
    original = evaluation.evaluate_model
    evaluated = []

    def change_config(root, rows, model_key, config, output):
        result = original(root, rows, model_key, config, output)
        evaluated.append(model_key)
        config_path.write_bytes(config_path.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(evaluation, "evaluate_model", change_config)
    with pytest.raises(ValueError, match="Config checksum"):
        runner.run_final_evaluation(
            tmp_path,
            config_path,
            open_test=True,
            preflight_sha256=preflight["preflight_sha256"],
        )
    assert evaluated == ["cnn"]
    assert not (tmp_path / evaluation.OUTPUT_RELATIVE / "summary.json").exists()
    assert (tmp_path / evaluation.OUTPUT_RELATIVE / "failed.json").is_file()
