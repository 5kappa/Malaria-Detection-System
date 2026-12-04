"""Tests for resumable three-seed CNN stability evidence."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

import malaria_detection.cnn.cnn_stability_runner as stability_runner
from malaria_detection.cnn.cnn_data import build_cnn_data_loaders
from malaria_detection.cnn.cnn_stability_runner import (
    ACTIVE_CHECKPOINT_SCHEMA_VERSION,
    IDENTITY_KEYS,
    TrainingPaused,
    _active_checkpoint_path,
    _active_checkpoint_paths,
    _checkpoint_path,
    _load_active_checkpoint,
    _pause_request_path,
    _publish_active_checkpoint,
    _publish_completed_seed,
    _train_seed_resumable,
    _validate_resume_report,
    read_stability_status,
    request_stability_pause,
    summarize_seed_runs,
)
from malaria_detection.config import load_config


class TinyImageEfficientNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=1),
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.0), nn.Linear(4, 1))
        for parameter in self.features.parameters():
            parameter.requires_grad = False

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def _run(seed: int, stage1_epoch: int, stage2_epoch: int, f1: float) -> dict:
    return {
        "seed": seed,
        "stage1": {"best_epoch": stage1_epoch},
        "stage2": {"best_epoch": stage2_epoch},
        "validation_metrics": {"recall": 0.9, "f1": f1},
    }


def _identity() -> dict[str, object]:
    return {key: f"locked-{key}" for key in IDENTITY_KEYS}


def _report_with_active_checkpoint(
    report_path: Path,
) -> tuple[dict[str, object], Path]:
    checkpoint_path = _active_checkpoint_path(report_path, 42, 1, 1)
    torch.save(
        {
            "schema_version": ACTIVE_CHECKPOINT_SCHEMA_VERSION,
            "seed": 42,
            "generation": 1,
        },
        checkpoint_path,
    )
    report: dict[str, object] = {
        "status": "running",
        "active_seed": 42,
        "active_progress": {"seed": 42, "stage": 1, "completed_epoch": 1},
        "active_checkpoint_path": checkpoint_path.name,
        "active_checkpoint_sha256": hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest(),
        "runs": [],
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return report, checkpoint_path


def test_stability_summary_reports_variability_and_median_epochs() -> None:
    summary = summarize_seed_runs(
        [
            _run(42, 4, 8, 0.91),
            _run(43, 6, 9, 0.93),
            _run(44, 5, 10, 0.92),
        ]
    )

    assert summary["mean_f1"] == pytest.approx(0.92)
    assert summary["std_f1"] > 0
    assert summary["median_best_stage1_epoch"] == 5
    assert summary["median_best_stage2_epoch"] == 9
    assert summary["seed_selection_performed"] is False


def test_active_checkpoint_discovery_allows_missing_report_directory(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "not-created" / "stability.json"

    assert _active_checkpoint_paths(report_path) == []
    assert not report_path.parent.exists()


def test_resume_authenticates_and_preserves_completed_seed_prefix(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "stability.json"
    checkpoint_path = _checkpoint_path(report_path, 42)
    checkpoint_path.write_bytes(b"trusted seed 42")
    run = {
        **_run(42, 5, 9, 0.92),
        "checkpoint_path": checkpoint_path.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
    }
    expected = _identity()
    report = {**expected, "status": "running", "runs": [run]}

    completed = _validate_resume_report(
        report,
        expected,
        report_path,
        [42, 43, 44],
    )

    assert completed == [run]


def test_resume_rejects_seed_gap_or_checkpoint_tampering(tmp_path: Path) -> None:
    report_path = tmp_path / "stability.json"
    checkpoint_path = _checkpoint_path(report_path, 43)
    checkpoint_path.write_bytes(b"seed 43")
    expected = _identity()
    gap_report = {
        **expected,
        "status": "running",
        "runs": [
            {
                **_run(43, 5, 9, 0.92),
                "checkpoint_path": checkpoint_path.name,
                "checkpoint_sha256": hashlib.sha256(
                    checkpoint_path.read_bytes()
                ).hexdigest(),
            }
        ],
    }

    with pytest.raises(ValueError, match="leading sequence"):
        _validate_resume_report(
            gap_report,
            expected,
            report_path,
            [42, 43, 44],
        )

    seed_42_path = _checkpoint_path(report_path, 42)
    seed_42_path.write_bytes(b"changed")
    tampered_report = {
        **expected,
        "status": "running",
        "runs": [
            {
                **_run(42, 5, 9, 0.92),
                "checkpoint_path": seed_42_path.name,
                "checkpoint_sha256": "0" * 64,
            }
        ],
    }
    with pytest.raises(ValueError, match="checksum mismatch"):
        _validate_resume_report(
            tampered_report,
            expected,
            report_path,
            [42, 43, 44],
        )


def test_status_and_pause_request_are_separate_read_only_controls(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "stability.json"
    report_path.write_text(
        json.dumps(
            {
                "status": "running",
                "active_seed": 42,
                "active_progress": {"stage": 1, "completed_epoch": 2},
                "runs": [],
                "started_at_utc": "start",
                "updated_at_utc": "update",
                "completed_at_utc": None,
                "last_error": None,
            }
        ),
        encoding="utf-8",
    )

    initial = read_stability_status(report_path)
    requested = request_stability_pause(report_path)
    after_request = read_stability_status(report_path)

    assert initial["status"] == "running"
    assert initial["active_progress"] == {"stage": 1, "completed_epoch": 2}
    assert requested["pause_requested"] is True
    assert after_request["pause_requested"] is True
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "running"


def test_active_epoch_checkpoint_resumes_same_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stability_runner, "STAGE1_MAX_EPOCHS", 2)
    monkeypatch.setattr(stability_runner, "STAGE2_MAX_EPOCHS", 2)
    config = load_config(Path("configs/pipeline.json"))
    rows: list[dict[str, str]] = []
    for partition, label in (("train", 1), ("validation", 0)):
        relative_path = f"data/raw/{partition}.png"
        image_path = tmp_path / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (10, 10), (180, 30, 60)).save(image_path)
        rows.append(
            {
                "relative_path": relative_path,
                "partition": partition,
                "label": str(label),
                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "width": "10",
                "height": "10",
            }
        )
    report_path = tmp_path / "stability.json"
    report: dict[str, object] = {
        "status": "running",
        "active_seed": 42,
        "active_progress": None,
        "active_checkpoint_path": None,
        "active_checkpoint_sha256": None,
    }
    _pause_request_path(report_path).write_text("{}\n", encoding="utf-8")
    training_loader, validation_loader, _ = build_cnn_data_loaders(
        rows,
        tmp_path,
        config["image_preprocessing"],
        "efficientnet_b0",
        batch_size=1,
        seed=42,
    )

    with pytest.raises(TrainingPaused):
        _train_seed_resumable(
            seed=42,
            model=TinyImageEfficientNet(),
            training_loader=training_loader,
            validation_loader=validation_loader,
            device="cpu",
            report=report,
            report_path=report_path,
            resume_checkpoint=None,
        )

    assert report["status"] == "paused"
    assert report["active_progress"]["completed_epoch"] == 1
    checkpoint = _load_active_checkpoint(report, report_path, 42)
    resumed_training_loader, resumed_validation_loader, _ = build_cnn_data_loaders(
        rows,
        tmp_path,
        config["image_preprocessing"],
        "efficientnet_b0",
        batch_size=1,
        seed=42,
    )
    report["status"] = "running"

    _, stage1, stage2, _ = _train_seed_resumable(
        seed=42,
        model=TinyImageEfficientNet(),
        training_loader=resumed_training_loader,
        validation_loader=resumed_validation_loader,
        device="cpu",
        report=report,
        report_path=report_path,
        resume_checkpoint=checkpoint,
    )

    assert [record.epoch for record in stage1.history] == [1, 2]
    assert [record.epoch for record in stage2.history] == [1, 2]


def test_failed_epoch_report_publish_preserves_authenticated_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "stability.json"
    report, previous_path = _report_with_active_checkpoint(report_path)
    previous_sha256 = hashlib.sha256(previous_path.read_bytes()).hexdigest()
    original_persist = stability_runner._persist_report

    def fail_persist(_path: Path, _report: dict[str, object]) -> None:
        raise OSError("simulated report publication failure")

    monkeypatch.setattr(stability_runner, "_persist_report", fail_persist)
    with pytest.raises(OSError, match="publication failure"):
        _publish_active_checkpoint(
            checkpoint_payload={"generation": 2},
            active_progress={"seed": 42, "stage": 1, "completed_epoch": 2},
            report=report,
            report_path=report_path,
            seed=42,
            stage=1,
            completed_epoch=2,
        )

    next_path = _active_checkpoint_path(report_path, 42, 1, 2)
    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    assert previous_path.is_file()
    assert hashlib.sha256(previous_path.read_bytes()).hexdigest() == previous_sha256
    assert report["active_checkpoint_path"] == previous_path.name
    assert persisted["active_checkpoint_path"] == previous_path.name
    assert next_path.is_file()
    assert _load_active_checkpoint(report, report_path, 42)["generation"] == 1

    def observe_persist(path: Path, next_report: dict[str, object]) -> None:
        assert previous_path.is_file()
        original_persist(path, next_report)

    monkeypatch.setattr(stability_runner, "_persist_report", observe_persist)
    _publish_active_checkpoint(
        checkpoint_payload={"generation": 2},
        active_progress={"seed": 42, "stage": 1, "completed_epoch": 2},
        report=report,
        report_path=report_path,
        seed=42,
        stage=1,
        completed_epoch=2,
    )

    assert report["active_checkpoint_path"] == next_path.name
    assert json.loads(report_path.read_text(encoding="utf-8"))[
        "active_checkpoint_path"
    ] == next_path.name
    assert next_path.is_file()
    assert not previous_path.exists()


def test_failed_seed_report_publish_preserves_active_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "stability.json"
    report, previous_path = _report_with_active_checkpoint(report_path)
    original_persist = stability_runner._persist_report
    run_record = {"seed": 42, "checkpoint_path": "seed-42.pt"}

    def fail_persist(_path: Path, _report: dict[str, object]) -> None:
        raise OSError("simulated seed report publication failure")

    monkeypatch.setattr(stability_runner, "_persist_report", fail_persist)
    with pytest.raises(OSError, match="publication failure"):
        _publish_completed_seed(
            report=report,
            report_path=report_path,
            seed=42,
            completed_runs=[],
            run_record=run_record,
        )

    assert previous_path.is_file()
    assert report["active_checkpoint_path"] == previous_path.name
    assert report["runs"] == []
    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted["active_checkpoint_path"] == previous_path.name
    assert persisted["runs"] == []

    def observe_persist(path: Path, next_report: dict[str, object]) -> None:
        assert previous_path.is_file()
        original_persist(path, next_report)

    monkeypatch.setattr(stability_runner, "_persist_report", observe_persist)
    _publish_completed_seed(
        report=report,
        report_path=report_path,
        seed=42,
        completed_runs=[],
        run_record=run_record,
    )

    assert report["active_checkpoint_path"] is None
    assert report["runs"] == [run_record]
    assert json.loads(report_path.read_text(encoding="utf-8"))["runs"] == [
        run_record
    ]
    assert not previous_path.exists()
