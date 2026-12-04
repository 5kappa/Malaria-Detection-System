"""Tests for resumable fixed-epoch final CNN training."""

from pathlib import Path

import pytest
import torch
from torch import nn

from malaria_detection.cnn.cnn_data import build_cnn_final_refit_loader
from malaria_detection.cnn.cnn_training import (
    FinalRefitEpochRecord,
    FinalRefitStageResult,
)
from malaria_detection.config import load_config
from malaria_detection.finalization import final_refit_training as training_module
from malaria_detection.finalization.final_refit_checkpoint import (
    FinalRefitCheckpointIdentity,
    initialize_final_refit_progress,
    load_active_final_refit_checkpoint,
)
from malaria_detection.finalization.final_refit_training import (
    train_cnn_final_refit_resumable,
)


class TinyEfficientNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=1),
            nn.Conv2d(4, 4, kernel_size=1),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.0), nn.Linear(4, 1))
        for parameter in self.features.parameters():
            parameter.requires_grad = False

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs).mean(dim=(2, 3))
        return self.classifier(features)


def _identity() -> FinalRefitCheckpointIdentity:
    return FinalRefitCheckpointIdentity(
        manifest_fingerprint="a" * 64,
        split_fingerprint="b" * 64,
        fit_ids_sha256="c" * 64,
        config_sha256="f" * 64,
        source_code_fingerprint="1" * 64,
        transform_fingerprint="d" * 64,
        backbone="efficientnet_b0",
        random_seed=42,
        stage1_epochs=7,
        stage2_epochs=20,
    )


def _loader(tmp_path: Path):
    config = load_config(Path("configs/pipeline.json"))
    rows = [
        {"relative_path": "train.png", "partition": "train"},
        {"relative_path": "validation.png", "partition": "validation"},
        {"relative_path": "test.png", "partition": "test"},
    ]
    loader, _identity_record = build_cnn_final_refit_loader(
        rows,
        tmp_path,
        config["image_preprocessing"],
        "efficientnet_b0",
        batch_size=1,
        seed=42,
    )
    return loader


def _synthetic_fixed_epoch_fit(
    _model: nn.Module,
    _optimizer: torch.optim.Optimizer,
    _batches: object,
    _device: object,
    *,
    epochs: int,
    set_training_mode,
    stage: int,
    progress_callback=None,
    start_epoch: int = 1,
    existing_history=(),
    checkpoint_callback=None,
) -> FinalRefitStageResult:
    history = list(existing_history)
    for epoch in range(start_epoch, epochs + 1):
        set_training_mode()
        record = FinalRefitEpochRecord(epoch, 1.0 / epoch, 1.0)
        history.append(record)
        if progress_callback is not None:
            progress_callback(stage, record)
        if checkpoint_callback is not None:
            checkpoint_callback(
                stage,
                _model,
                _optimizer,
                tuple(history),
                epoch == epochs,
            )
    return FinalRefitStageResult(tuple(history), len(history))


def test_final_cnn_training_publishes_each_epoch_and_resumes_complete_stage2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        training_module,
        "fit_cnn_stage_fixed_epochs",
        _synthetic_fixed_epoch_fit,
    )
    identity = _identity()
    progress_path = tmp_path / "progress.json"
    progress = initialize_final_refit_progress(progress_path, identity)

    model, result, progress = train_cnn_final_refit_resumable(
        TinyEfficientNet(),
        _loader(tmp_path),
        "cpu",
        identity=identity,
        progress=progress,
        progress_path=progress_path,
        resume_checkpoint=None,
    )

    assert result.stage1.completed_epochs == 7
    assert result.stage2.completed_epochs == 20
    assert progress["active_progress"] == {
        "stage": 2,
        "completed_epoch": 20,
        "stage_complete": True,
    }
    checkpoint = load_active_final_refit_checkpoint(
        progress,
        progress_path,
        identity,
    )
    assert checkpoint is not None

    monkeypatch.setattr(
        training_module,
        "fit_cnn_stage_fixed_epochs",
        lambda *_args, **_kwargs: pytest.fail("complete checkpoint must not retrain"),
    )
    _, resumed_result, resumed_progress = train_cnn_final_refit_resumable(
        TinyEfficientNet(),
        _loader(tmp_path),
        "cpu",
        identity=identity,
        progress=progress,
        progress_path=progress_path,
        resume_checkpoint=checkpoint,
    )

    assert resumed_result.stage1.completed_epochs == 7
    assert resumed_result.stage2.completed_epochs == 20
    assert resumed_progress == progress
    assert isinstance(model, TinyEfficientNet)
