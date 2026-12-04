"""Tests for the authenticated Phase 10 final-refit preflight."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from malaria_detection.artifact_publication import ReviewedCnnIdentity
from malaria_detection.artifacts import DatasetIdentity
from malaria_detection.classical.classical_search import SearchCandidate
from malaria_detection.finalization import final_refit_runner as runner_module
from malaria_detection.finalization.final_refit_checkpoint import (
    new_final_refit_progress,
)
from malaria_detection.finalization.final_refit_runner import (
    _classical_output_state,
    _recover_incomplete_classical_outputs,
    _recover_incomplete_cnn_outputs,
    _validate_feature_cache_search_evidence,
    _verify_completed_cnn_artifact,
    run_final_refit,
    run_final_refit_preflight,
)


def _write_required_files(project_root: Path) -> Path:
    config_path = project_root / "configs/pipeline.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_bytes(Path("configs/pipeline.json").read_bytes())
    for relative_path in (
        "data/processed/features.npz",
        "data/processed/feature_metadata.json",
    ):
        path = project_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"preflight existence only")
    checkpoint = project_root / "reports/experiments/seed42.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"reviewed checkpoint")
    return checkpoint


def _candidates() -> tuple[SearchCandidate, ...]:
    return (
        SearchCandidate(
            "gaussian_naive_bayes-06",
            "gaussian_naive_bayes",
            None,
            {"var_smoothing": 1e-7},
        ),
        SearchCandidate(
            "random_forest-22",
            "random_forest",
            None,
            {"n_estimators": 200},
        ),
        SearchCandidate("svm-rbf-12", "svm", "rbf", {"C": 10, "gamma": 0.01}),
    )


def _patch_authenticated_inputs(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: Path,
) -> None:
    identity = DatasetIdentity("a" * 64, "b" * 64)
    monkeypatch.setattr(
        "malaria_detection.finalization.final_refit_runner.load_authenticated_dataset_identity",
        lambda *_args: identity,
    )
    monkeypatch.setattr(
        "malaria_detection.finalization.final_refit_runner.load_authenticated_manifest_rows",
        lambda *_args: [
            {"relative_path": "train.png", "partition": "train"},
            {"relative_path": "validation.png", "partition": "validation"},
            {"relative_path": "test.png", "partition": "test"},
        ],
    )
    monkeypatch.setattr(
        "malaria_detection.finalization.final_refit_runner.load_classical_search_evidence",
        lambda *_args: {
            "manifest_fingerprint": identity.manifest_fingerprint,
            "split_fingerprint": identity.split_fingerprint,
            "feature_fingerprint": "d" * 64,
            "feature_cache_key": "e" * 64,
            "feature_content_fingerprint": "f" * 64,
        },
    )
    monkeypatch.setattr(
        "malaria_detection.finalization.final_refit_runner.load_frozen_classical_candidates",
        lambda *_args: _candidates(),
    )
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(
        "malaria_detection.finalization.final_refit_runner.load_reviewed_seed42_identity",
        lambda *_args: ReviewedCnnIdentity(checkpoint_sha256, "c" * 64),
    )
    monkeypatch.setattr(
        "malaria_detection.finalization.final_refit_runner.validate_cnn_checkpoint",
        lambda *_args: None,
    )


def _run(project_root: Path, checkpoint: Path) -> dict:
    return run_final_refit_preflight(
        project_root,
        Path("configs/pipeline.json"),
        Path("reports/experiments/search.json"),
        Path("reports/experiments/search.sha256"),
        Path("reports/experiments/selection.json"),
        Path("reports/experiments/selection.sha256"),
        checkpoint.relative_to(project_root),
    )


def test_final_refit_preflight_authenticates_without_training_or_test_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _write_required_files(tmp_path)
    (tmp_path / "reports/experiments/selection.json").write_text(
        "{}",
        encoding="utf-8",
    )
    _patch_authenticated_inputs(monkeypatch, checkpoint)

    report = _run(tmp_path, checkpoint)

    assert report["status"] == "ready"
    assert report["partition_counts"] == {
        "train": 1,
        "validation": 1,
        "test": 1,
        "excluded": 0,
    }
    assert report["classical_candidates"] == {
        "gaussian_naive_bayes": "gaussian_naive_bayes-06",
        "random_forest": "random_forest-22",
        "svm": "svm-rbf-12",
    }
    assert report["cnn"]["stage1_epochs"] == 7
    assert report["cnn"]["stage2_epochs"] == 20
    assert report["test_partition_opened"] is False
    assert report["training_started"] is False


def test_final_refit_preflight_refuses_existing_final_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _write_required_files(tmp_path)
    (tmp_path / "reports/experiments/selection.json").write_text(
        "{}",
        encoding="utf-8",
    )
    _patch_authenticated_inputs(monkeypatch, checkpoint)
    output = tmp_path / "models/final/cnn/weights.pt"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"existing final output")

    with pytest.raises(FileExistsError, match="refusing overwrite"):
        _run(tmp_path, checkpoint)


def test_completed_cnn_artifact_must_match_ledger_checksum(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "weights.pt"
    artifact_path.write_bytes(b"completed weights")
    progress = {
        "status": "complete_pending_test",
        "final_cnn_artifact_sha256": hashlib.sha256(
            artifact_path.read_bytes()
        ).hexdigest(),
    }

    _verify_completed_cnn_artifact(progress, artifact_path)
    progress["final_cnn_artifact_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="completed ledger"):
        _verify_completed_cnn_artifact(progress, artifact_path)


@pytest.mark.parametrize(
    ("metadata_key", "evidence_key"),
    (
        ("feature_fingerprint", "feature_fingerprint"),
        ("cache_key", "feature_cache_key"),
        ("content_fingerprint", "feature_content_fingerprint"),
    ),
)
def test_final_refit_feature_cache_must_match_search_evidence(
    metadata_key: str,
    evidence_key: str,
) -> None:
    feature_cache = SimpleNamespace(
        metadata={
            "feature_fingerprint": "d" * 64,
            "cache_key": "e" * 64,
            "content_fingerprint": "f" * 64,
        }
    )
    search_results = {
        "feature_fingerprint": "d" * 64,
        "feature_cache_key": "e" * 64,
        "feature_content_fingerprint": "f" * 64,
    }

    _validate_feature_cache_search_evidence(feature_cache, search_results)
    feature_cache.metadata[metadata_key] = "0" * 64

    with pytest.raises(ValueError, match=evidence_key):
        _validate_feature_cache_search_evidence(feature_cache, search_results)


def test_interrupted_classical_publication_is_discarded_only_while_unfinished(
    tmp_path: Path,
) -> None:
    _write_required_files(tmp_path)
    config = runner_module.load_config(tmp_path / "configs/pipeline.json")
    paths = runner_module._classical_output_paths(config, tmp_path)
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    paths[0].write_bytes(b"partial publication")

    assert _classical_output_state(config, tmp_path) == "incomplete"
    _recover_incomplete_classical_outputs(config, tmp_path, {"status": "running"})
    assert _classical_output_state(config, tmp_path) == "missing"

    paths[0].write_bytes(b"completed evidence")
    with pytest.raises(ValueError, match="Completed final classical"):
        _recover_incomplete_classical_outputs(
            config,
            tmp_path,
            {"status": "complete_pending_test"},
        )
    assert paths[0].is_file()


def test_completed_ledger_rejects_missing_classical_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _write_required_files(tmp_path)
    (tmp_path / "reports/experiments/selection.json").write_text(
        "{}",
        encoding="utf-8",
    )
    _patch_authenticated_inputs(monkeypatch, checkpoint)
    preflight = run_final_refit_preflight(
        tmp_path,
        Path("configs/pipeline.json"),
        Path("reports/experiments/search.json"),
        Path("reports/experiments/search.sha256"),
        Path("reports/experiments/selection.json"),
        Path("reports/experiments/selection.sha256"),
        checkpoint.relative_to(tmp_path),
    )
    progress = new_final_refit_progress(
        runner_module._final_checkpoint_identity(preflight)
    )
    progress.update(
        {
            "status": "complete_pending_test",
            "final_cnn_artifact_sha256": "a" * 64,
        }
    )
    progress_path = tmp_path / "reports/experiments/progress.json"
    progress_path.write_text(json.dumps(progress), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="classical artifact lineup"):
        run_final_refit(
            tmp_path,
            Path("configs/pipeline.json"),
            Path("reports/experiments/search.json"),
            Path("reports/experiments/search.sha256"),
            Path("reports/experiments/selection.json"),
            Path("reports/experiments/selection.sha256"),
            checkpoint.relative_to(tmp_path),
            progress_path.relative_to(tmp_path),
            resume=True,
        )


def test_interrupted_cnn_publication_requires_completed_stage2_checkpoint(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "weights.pt"
    metadata_path = tmp_path / "metadata.json"
    artifact_path.write_bytes(b"partial publication")
    identity = SimpleNamespace(stage2_epochs=20)

    with pytest.raises(ValueError, match="completed Stage-2 checkpoint"):
        _recover_incomplete_cnn_outputs(
            artifact_path,
            metadata_path,
            {"status": "running"},
            {"stage": 2, "completed_epoch": 19, "stage_complete": False},
            identity,
        )
    assert artifact_path.is_file()

    _recover_incomplete_cnn_outputs(
        artifact_path,
        metadata_path,
        {"status": "running"},
        {"stage": 2, "completed_epoch": 20, "stage_complete": True},
        identity,
    )
    assert not artifact_path.exists()

    metadata_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Completed final CNN"):
        _recover_incomplete_cnn_outputs(
            artifact_path,
            metadata_path,
            {"status": "complete_pending_test"},
            None,
            identity,
        )
    assert metadata_path.is_file()


def test_final_refit_orchestrates_publication_and_completes_recovery_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _write_required_files(tmp_path)
    (tmp_path / "reports/experiments/selection.json").write_text(
        "{}",
        encoding="utf-8",
    )
    _patch_authenticated_inputs(monkeypatch, checkpoint)
    monkeypatch.setattr(
        runner_module,
        "_classical_output_state",
        lambda *_args: "missing",
    )
    monkeypatch.setattr(
        runner_module,
        "load_feature_cache",
        lambda *_args, **_kwargs: SimpleNamespace(
            metadata={
                "feature_fingerprint": "d" * 64,
                "cache_key": "e" * 64,
                "content_fingerprint": "f" * 64,
            }
        ),
    )
    monkeypatch.setattr(
        runner_module,
        "select_classical_final_refit_data",
        lambda *_args: object(),
    )
    monkeypatch.setattr(
        runner_module,
        "fit_frozen_classical_candidates",
        lambda *_args: (object(), object(), object()),
    )
    monkeypatch.setattr(
        runner_module,
        "publish_classical_final_refit_artifacts",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        runner_module,
        "_reload_final_classical_artifacts",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        runner_module,
        "build_cnn_final_refit_loader",
        lambda *_args, **_kwargs: (
            object(),
            {"fit_ids_sha256": runner_module.build_final_refit_plan(
                [
                    {"relative_path": "train.png", "partition": "train"},
                    {
                        "relative_path": "validation.png",
                        "partition": "validation",
                    },
                    {"relative_path": "test.png", "partition": "test"},
                ]
            ).fit_ids_sha256},
        ),
    )
    monkeypatch.setattr(
        runner_module,
        "build_stage1_model",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        runner_module.importlib,
        "import_module",
        lambda _name: SimpleNamespace(
            device_count=lambda: 1,
            device=lambda _index: "cpu",
        ),
    )

    def fake_train(
        model: object,
        _loader: object,
        _device: object,
        *,
        identity,
        progress,
        progress_path: Path,
        **_kwargs,
    ):
        checkpoint_path = progress_path.with_name(
            f"{progress_path.stem}_active_stage_2_epoch_20.pt"
        )
        checkpoint_path.write_bytes(b"recoverable")
        next_progress = dict(progress)
        next_progress.update(
            {
                "status": "running",
                "active_checkpoint_path": checkpoint_path.name,
                "active_checkpoint_sha256": "a" * 64,
                "active_progress": {
                    "stage": 2,
                    "completed_epoch": identity.stage2_epochs,
                    "stage_complete": True,
                },
            }
        )
        progress_path.write_text(json.dumps(next_progress), encoding="utf-8")
        return model, object(), next_progress

    monkeypatch.setattr(
        runner_module,
        "train_cnn_final_refit_resumable",
        fake_train,
    )

    def fake_publish_cnn(
        _model: object,
        _result: object,
        config: dict,
        project_root: Path,
        **_kwargs,
    ) -> Path:
        paths = runner_module.configured_artifact_paths(
            "cnn",
            config,
            project_root,
            lifecycle_profile="final_refit_pending_test",
        )
        paths.artifact.parent.mkdir(parents=True, exist_ok=True)
        paths.artifact.write_bytes(b"final cnn weights")
        return paths.artifact

    monkeypatch.setattr(
        runner_module,
        "publish_cnn_final_refit_artifact",
        fake_publish_cnn,
    )
    monkeypatch.setattr(
        runner_module,
        "load_trusted_cnn_model",
        lambda *_args, **_kwargs: object(),
    )

    progress_path = Path("reports/experiments/progress.json")
    report = run_final_refit(
        tmp_path,
        Path("configs/pipeline.json"),
        Path("reports/experiments/search.json"),
        Path("reports/experiments/search.sha256"),
        Path("reports/experiments/selection.json"),
        Path("reports/experiments/selection.sha256"),
        checkpoint.relative_to(tmp_path),
        progress_path,
        resume=False,
    )

    assert report["status"] == "complete_pending_test"
    assert report["test_partition_opened"] is False
    persisted = json.loads((tmp_path / progress_path).read_text(encoding="utf-8"))
    assert persisted["active_checkpoint_path"] is None
    assert not list(
        (tmp_path / progress_path).parent.glob("progress_active_*.pt")
    )
