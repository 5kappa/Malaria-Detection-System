"""Tests for reusable two-stage CNN training and early stopping."""

import pytest
import torch
from torch import nn

from malaria_detection.cnn.cnn_training import (
    EARLY_STOPPING_PATIENCE,
    FINAL_REFIT_STAGE1_EPOCHS,
    FINAL_REFIT_STAGE2_EPOCHS,
    FinalRefitEpochRecord,
    ValidationLossEarlyStopping,
    evaluate_cnn_epoch,
    fit_cnn_stage,
    fit_cnn_stage_fixed_epochs,
    fit_efficientnet_b0_final_refit,
    fit_efficientnet_b0_two_stage,
    train_cnn_epoch,
)


class TinyEfficientNet(nn.Module):
    """Small EfficientNet-shaped model used to test control flow quickly."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Sequential(nn.Flatten(), nn.Linear(12, 4), nn.ReLU()),
            nn.Sequential(nn.Linear(4, 4), nn.ReLU()),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.0), nn.Linear(4, 1))
        for parameter in self.features.parameters():
            parameter.requires_grad = False

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def _batches() -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [
        (
            torch.tensor(
                [
                    [[[0.0, 0.0], [0.0, 0.0]]] * 3,
                    [[[1.0, 1.0], [1.0, 1.0]]] * 3,
                ]
            ),
            torch.tensor([[0.0], [1.0]]),
        )
    ]


def test_early_stopping_restores_epoch_five_after_epoch_nine_trigger() -> None:
    model = nn.Linear(1, 1, bias=False)
    early_stopping = ValidationLossEarlyStopping(patience=4)
    losses = (0.9, 0.8, 0.7, 0.6, 0.5, 0.51, 0.52, 0.53, 0.54)
    stopped = False

    for epoch, loss in enumerate(losses, start=1):
        with torch.no_grad():
            model.weight.fill_(epoch)
        stopped = early_stopping.observe(
            epoch=epoch,
            validation_loss=loss,
            model=model,
        )
        if stopped:
            break

    assert stopped is True
    assert epoch == 9
    assert early_stopping.best_epoch == 5
    assert early_stopping.epochs_without_improvement == 4

    early_stopping.restore(model)
    assert model.weight.item() == 5.0


def test_two_stage_training_runs_and_unfreezes_only_final_feature_stage() -> None:
    torch.manual_seed(42)
    model = TinyEfficientNet()

    result = fit_efficientnet_b0_two_stage(
        model,
        _batches(),
        _batches(),
        "cpu",
        stage1_max_epochs=1,
        stage2_max_epochs=1,
    )

    assert result.stage1.best_epoch == 1
    assert result.stage2.best_epoch == 1
    assert len(result.stage1.history) == 1
    assert len(result.stage2.history) == 1
    assert all(
        parameter.requires_grad is False
        for parameter in model.features[0].parameters()
    )
    assert all(
        parameter.requires_grad is True
        for parameter in model.features[-1].parameters()
    )
    assert all(
        parameter.requires_grad is True
        for parameter in model.classifier.parameters()
    )


def test_two_stage_training_reports_each_completed_stage_epoch() -> None:
    model = TinyEfficientNet()
    progress: list[tuple[int, int, int, int]] = []

    fit_efficientnet_b0_two_stage(
        model,
        _batches(),
        _batches(),
        "cpu",
        stage1_max_epochs=1,
        stage2_max_epochs=1,
        progress_callback=lambda stage, record, best, stale: progress.append(
            (stage, record.epoch, best, stale)
        ),
    )

    assert progress == [(1, 1, 1, 0), (2, 1, 1, 0)]


def test_train_and_evaluate_reject_empty_epochs() -> None:
    model = TinyEfficientNet()
    optimizer = torch.optim.AdamW(model.classifier.parameters())

    with pytest.raises(ValueError, match="received no examples"):
        train_cnn_epoch(model, optimizer, [], "cpu")
    with pytest.raises(ValueError, match="received no examples"):
        evaluate_cnn_epoch(model, [], "cpu")


def test_early_stopping_requires_positive_patience() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ValidationLossEarlyStopping(patience=0)

    assert EARLY_STOPPING_PATIENCE == 4


def test_stage_resume_continues_after_checkpointed_epoch() -> None:
    class PauseForTest(RuntimeError):
        pass

    model = TinyEfficientNet()
    optimizer = torch.optim.AdamW(model.classifier.parameters())
    checkpoint: dict[str, object] = {}

    def save_then_pause(
        stage: int,
        current_model: nn.Module,
        current_optimizer: torch.optim.Optimizer,
        stopper: ValidationLossEarlyStopping,
        history: tuple,
        stage_complete: bool,
    ) -> None:
        checkpoint.update(
            {
                "stage": stage,
                "model": current_model.state_dict(),
                "optimizer": current_optimizer.state_dict(),
                "stopper": stopper.state_dict(),
                "history": history,
                "stage_complete": stage_complete,
            }
        )
        raise PauseForTest

    with pytest.raises(PauseForTest):
        fit_cnn_stage(
            model,
            optimizer,
            _batches(),
            _batches(),
            "cpu",
            max_epochs=2,
            set_training_mode=lambda: model.train(),
            checkpoint_callback=save_then_pause,
        )

    resumed_model = TinyEfficientNet()
    resumed_model.load_state_dict(checkpoint["model"])
    resumed_optimizer = torch.optim.AdamW(resumed_model.classifier.parameters())
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    resumed_stopper = ValidationLossEarlyStopping.from_state_dict(
        checkpoint["stopper"]
    )
    result = fit_cnn_stage(
        resumed_model,
        resumed_optimizer,
        _batches(),
        _batches(),
        "cpu",
        max_epochs=2,
        set_training_mode=lambda: resumed_model.train(),
        start_epoch=2,
        existing_history=checkpoint["history"],
        early_stopping=resumed_stopper,
    )

    assert [record.epoch for record in result.history] == [1, 2]
    assert all(record.duration_seconds >= 0 for record in result.history)


def test_fixed_epoch_stage_records_training_only_history() -> None:
    model = TinyEfficientNet()
    optimizer = torch.optim.AdamW(model.classifier.parameters())

    result = fit_cnn_stage_fixed_epochs(
        model,
        optimizer,
        _batches(),
        "cpu",
        epochs=2,
        set_training_mode=model.train,
        stage=1,
    )

    assert result.completed_epochs == 2
    assert [record.epoch for record in result.history] == [1, 2]
    assert all(record.training_loss >= 0 for record in result.history)
    assert all(record.duration_seconds >= 0 for record in result.history)


def test_fixed_epoch_stage_resumes_contiguous_history() -> None:
    model = TinyEfficientNet()
    optimizer = torch.optim.AdamW(model.classifier.parameters())
    existing_history = (
        FinalRefitEpochRecord(
            epoch=1,
            training_loss=0.25,
            duration_seconds=1.0,
        ),
    )
    checkpoints: list[tuple[int, list[int], bool]] = []

    result = fit_cnn_stage_fixed_epochs(
        model,
        optimizer,
        _batches(),
        "cpu",
        epochs=3,
        set_training_mode=model.train,
        stage=1,
        start_epoch=2,
        existing_history=existing_history,
        checkpoint_callback=lambda stage, _model, _optimizer, history, complete: (
            checkpoints.append(
                (stage, [record.epoch for record in history], complete)
            )
        ),
    )

    assert [record.epoch for record in result.history] == [1, 2, 3]
    assert checkpoints == [
        (1, [1, 2], False),
        (1, [1, 2, 3], True),
    ]


def test_fixed_epoch_stage_rejects_noncontiguous_resume_history() -> None:
    with pytest.raises(ValueError, match="history must be contiguous"):
        fit_cnn_stage_fixed_epochs(
            TinyEfficientNet(),
            torch.optim.AdamW(TinyEfficientNet().classifier.parameters()),
            _batches(),
            "cpu",
            epochs=3,
            set_training_mode=lambda: None,
            stage=1,
            start_epoch=3,
            existing_history=(
                FinalRefitEpochRecord(
                    epoch=1,
                    training_loss=0.25,
                    duration_seconds=1.0,
                ),
            ),
        )


def test_final_cnn_refit_runs_exact_frozen_epochs_without_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "malaria_detection.cnn.cnn_training.evaluate_cnn_epoch",
        lambda *_args, **_kwargs: pytest.fail("final refit must not validate"),
    )
    model = TinyEfficientNet()
    progress: list[tuple[int, int]] = []

    result = fit_efficientnet_b0_final_refit(
        model,
        _batches(),
        "cpu",
        progress_callback=lambda stage, record: progress.append(
            (stage, record.epoch)
        ),
    )

    assert FINAL_REFIT_STAGE1_EPOCHS == 7
    assert FINAL_REFIT_STAGE2_EPOCHS == 20
    assert result.stage1.completed_epochs == 7
    assert result.stage2.completed_epochs == 20
    assert progress == [
        *[(1, epoch) for epoch in range(1, 8)],
        *[(2, epoch) for epoch in range(1, 21)],
    ]


@pytest.mark.parametrize(
    ("stage1_epochs", "stage2_epochs", "error_match"),
    [(8, 20, "Stage-1.*7"), (7, 21, "Stage-2.*20")],
)
def test_final_cnn_refit_rejects_epoch_drift(
    stage1_epochs: int,
    stage2_epochs: int,
    error_match: str,
) -> None:
    with pytest.raises(ValueError, match=error_match):
        fit_efficientnet_b0_final_refit(
            TinyEfficientNet(),
            _batches(),
            "cpu",
            stage1_epochs=stage1_epochs,
            stage2_epochs=stage2_epochs,
        )
