"""Reusable two-stage CNN training with validation-loss early stopping."""

import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

from malaria_detection.cnn.cnn_feasibility import (
    build_stage1_optimizer,
    build_stage2_optimizer,
    prepare_stage2_model,
    set_cnn_training_mode,
)

SELECTED_BACKBONE = "efficientnet_b0"
STAGE1_MAX_EPOCHS = 15
STAGE2_MAX_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 4
FINAL_REFIT_STAGE1_EPOCHS = 7
FINAL_REFIT_STAGE2_EPOCHS = 20

TensorBatch = tuple[torch.Tensor, torch.Tensor]
BatchIterable = Iterable[TensorBatch]
StateDictionary = dict[str, torch.Tensor]


@dataclass(frozen=True)
class EpochRecord:
    """Loss evidence recorded after one completed training epoch."""

    epoch: int
    training_loss: float
    validation_loss: float
    duration_seconds: float = 0.0


EpochProgressCallback = Callable[[int, EpochRecord, int, int], None]
EpochCheckpointCallback = Callable[
    [
        int,
        nn.Module,
        torch.optim.Optimizer,
        "ValidationLossEarlyStopping",
        tuple[EpochRecord, ...],
        bool,
    ],
    None,
]


@dataclass(frozen=True)
class StageTrainingResult:
    """Outcome of one stage after restoring its best validation checkpoint."""

    history: tuple[EpochRecord, ...]
    best_epoch: int
    best_validation_loss: float
    stopped_early: bool


@dataclass(frozen=True)
class TwoStageTrainingResult:
    """Outcomes from frozen-backbone training and final-stage fine-tuning."""

    stage1: StageTrainingResult
    stage2: StageTrainingResult


@dataclass(frozen=True)
class FinalRefitEpochRecord:
    """Training-only evidence from one fixed final-refit epoch."""

    epoch: int
    training_loss: float
    duration_seconds: float


@dataclass(frozen=True)
class FinalRefitStageResult:
    """Outcome of one fixed-epoch final-refit stage."""

    history: tuple[FinalRefitEpochRecord, ...]
    completed_epochs: int


@dataclass(frozen=True)
class FinalCnnRefitResult:
    """Fixed Stage-1 and Stage-2 outcomes with no validation selection."""

    stage1: FinalRefitStageResult
    stage2: FinalRefitStageResult


FinalRefitProgressCallback = Callable[[int, FinalRefitEpochRecord], None]
FinalRefitCheckpointCallback = Callable[
    [
        int,
        nn.Module,
        torch.optim.Optimizer,
        tuple[FinalRefitEpochRecord, ...],
        bool,
    ],
    None,
]


def _copy_state_to_cpu(model: nn.Module) -> StateDictionary:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


class ValidationLossEarlyStopping:
    """Track validation loss and restore the lowest-loss model state."""

    def __init__(self, patience: int = EARLY_STOPPING_PATIENCE) -> None:
        if patience <= 0:
            raise ValueError("Early-stopping patience must be positive")
        self.patience = patience
        self.best_epoch = 0
        self.best_validation_loss = float("inf")
        self.epochs_without_improvement = 0
        self._best_state: StateDictionary | None = None

    def observe(
        self,
        *,
        epoch: int,
        validation_loss: float,
        model: nn.Module,
    ) -> bool:
        """Record one epoch and return whether patience has been exhausted."""
        if epoch <= 0:
            raise ValueError("Epoch numbers must be positive")
        if not torch.isfinite(torch.tensor(validation_loss)):
            raise FloatingPointError("CNN validation loss is not finite")

        if validation_loss < self.best_validation_loss:
            self.best_epoch = epoch
            self.best_validation_loss = validation_loss
            self.epochs_without_improvement = 0
            self._best_state = _copy_state_to_cpu(model)
            return False

        self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience

    def restore(self, model: nn.Module) -> None:
        """Load the best state observed so far into ``model``."""
        if self._best_state is None:
            raise RuntimeError("Cannot restore before observing validation loss")
        model.load_state_dict(self._best_state)

    def state_dict(self) -> dict[str, object]:
        """Return a CPU-only checkpoint representation."""
        return {
            "patience": self.patience,
            "best_epoch": self.best_epoch,
            "best_validation_loss": self.best_validation_loss,
            "epochs_without_improvement": self.epochs_without_improvement,
            "best_state": self._best_state,
        }

    @classmethod
    def from_state_dict(
        cls,
        state: Mapping[str, object],
    ) -> "ValidationLossEarlyStopping":
        """Restore early-stopping counters and the best model checkpoint."""
        instance = cls(int(state["patience"]))
        instance.best_epoch = int(state["best_epoch"])
        instance.best_validation_loss = float(state["best_validation_loss"])
        instance.epochs_without_improvement = int(
            state["epochs_without_improvement"]
        )
        raw_best_state = state["best_state"]
        if not isinstance(raw_best_state, dict):
            raise TypeError("Early-stopping best state must be a dictionary")
        instance._best_state = cast(StateDictionary, raw_best_state)
        return instance


def _validate_batch_shapes(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> None:
    if logits.shape != targets.shape:
        raise ValueError(
            "CNN targets must have the same shape as its one-logit output; "
            f"received logits {tuple(logits.shape)} and targets {tuple(targets.shape)}"
        )


def _mean_loss(total_loss: float, example_count: int) -> float:
    if example_count == 0:
        raise ValueError("CNN epoch received no examples")
    return total_loss / example_count


def train_cnn_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: BatchIterable,
    device: torch.device | str,
) -> float:
    """Train over one epoch and return example-weighted mean BCE loss."""
    total_loss = 0.0
    example_count = 0
    for inputs, targets in batches:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        _validate_batch_shapes(logits, targets)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
        if not bool(torch.isfinite(loss).detach().cpu()):
            raise FloatingPointError("CNN training loss is not finite")
        loss.backward()
        optimizer.step()

        batch_size = targets.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        example_count += batch_size
    return _mean_loss(total_loss, example_count)


def evaluate_cnn_epoch(
    model: nn.Module,
    batches: BatchIterable,
    device: torch.device | str,
) -> float:
    """Return example-weighted mean BCE without changing model parameters."""
    model.eval()
    total_loss = 0.0
    example_count = 0
    with torch.no_grad():
        for inputs, targets in batches:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            _validate_batch_shapes(logits, targets)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            if not bool(torch.isfinite(loss).detach().cpu()):
                raise FloatingPointError("CNN validation loss is not finite")

            batch_size = targets.shape[0]
            total_loss += float(loss.detach().cpu()) * batch_size
            example_count += batch_size
    return _mean_loss(total_loss, example_count)


def fit_cnn_stage(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    training_batches: BatchIterable,
    validation_batches: BatchIterable,
    device: torch.device | str,
    *,
    max_epochs: int,
    set_training_mode: Callable[[], None],
    patience: int = EARLY_STOPPING_PATIENCE,
    stage: int = 1,
    progress_callback: EpochProgressCallback | None = None,
    start_epoch: int = 1,
    existing_history: Iterable[EpochRecord] = (),
    early_stopping: ValidationLossEarlyStopping | None = None,
    checkpoint_callback: EpochCheckpointCallback | None = None,
) -> StageTrainingResult:
    """Fit one stage and leave ``model`` at its best validation checkpoint."""
    if max_epochs <= 0:
        raise ValueError("Maximum epochs must be positive")
    if start_epoch <= 0:
        raise ValueError("Starting epoch must be positive")
    stopper = early_stopping or ValidationLossEarlyStopping(patience)
    if stopper.patience != patience:
        raise ValueError("Restored early-stopping patience does not match")
    history = list(existing_history)
    if history and history[-1].epoch != start_epoch - 1:
        raise ValueError("Restored CNN history is not contiguous with start epoch")
    if not history and start_epoch != 1:
        raise ValueError("A later starting epoch requires existing history")
    stopped_early = False

    for epoch in range(start_epoch, max_epochs + 1):
        epoch_started = time.perf_counter()
        set_training_mode()
        training_loss = train_cnn_epoch(
            model,
            optimizer,
            training_batches,
            device,
        )
        validation_loss = evaluate_cnn_epoch(model, validation_batches, device)
        history.append(
            EpochRecord(
                epoch,
                training_loss,
                validation_loss,
                time.perf_counter() - epoch_started,
            )
        )
        should_stop = stopper.observe(
            epoch=epoch,
            validation_loss=validation_loss,
            model=model,
        )
        if progress_callback is not None:
            progress_callback(
                stage,
                history[-1],
                stopper.best_epoch,
                stopper.epochs_without_improvement,
            )
        stage_complete = should_stop or epoch == max_epochs
        if checkpoint_callback is not None:
            checkpoint_callback(
                stage,
                model,
                optimizer,
                stopper,
                tuple(history),
                stage_complete,
            )
        if should_stop:
            stopped_early = True
            break

    stopper.restore(model)
    return StageTrainingResult(
        history=tuple(history),
        best_epoch=stopper.best_epoch,
        best_validation_loss=stopper.best_validation_loss,
        stopped_early=stopped_early,
    )


def fit_efficientnet_b0_two_stage(
    model: nn.Module,
    training_batches: BatchIterable,
    validation_batches: BatchIterable,
    device: torch.device | str,
    *,
    stage1_max_epochs: int = STAGE1_MAX_EPOCHS,
    stage2_max_epochs: int = STAGE2_MAX_EPOCHS,
    patience: int = EARLY_STOPPING_PATIENCE,
    progress_callback: EpochProgressCallback | None = None,
) -> TwoStageTrainingResult:
    """Run the locked EfficientNet-B0 protocol and restore Stage 2's best state."""
    model.to(device)
    stage1 = fit_cnn_stage(
        model,
        build_stage1_optimizer(model),
        training_batches,
        validation_batches,
        device,
        max_epochs=stage1_max_epochs,
        set_training_mode=lambda: set_cnn_training_mode(
            model,
            SELECTED_BACKBONE,
            stage=1,
        ),
        patience=patience,
        stage=1,
        progress_callback=progress_callback,
    )

    prepare_stage2_model(model, SELECTED_BACKBONE)
    stage2 = fit_cnn_stage(
        model,
        build_stage2_optimizer(model),
        training_batches,
        validation_batches,
        device,
        max_epochs=stage2_max_epochs,
        set_training_mode=lambda: set_cnn_training_mode(
            model,
            SELECTED_BACKBONE,
            stage=2,
        ),
        patience=patience,
        stage=2,
        progress_callback=progress_callback,
    )
    return TwoStageTrainingResult(stage1=stage1, stage2=stage2)


def fit_cnn_stage_fixed_epochs(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    training_batches: BatchIterable,
    device: torch.device | str,
    *,
    epochs: int,
    set_training_mode: Callable[[], None],
    stage: int,
    progress_callback: FinalRefitProgressCallback | None = None,
    start_epoch: int = 1,
    existing_history: tuple[FinalRefitEpochRecord, ...] = (),
    checkpoint_callback: FinalRefitCheckpointCallback | None = None,
) -> FinalRefitStageResult:
    """Fit exactly ``epochs`` times without validation or checkpoint selection."""
    if epochs <= 0:
        raise ValueError("Final-refit epochs must be positive")
    if stage not in {1, 2}:
        raise ValueError("Final-refit stage must be 1 or 2")
    if not 1 <= start_epoch <= epochs + 1:
        raise ValueError("Final-refit start epoch is outside the stage schedule")
    expected_history_epochs = tuple(range(1, start_epoch))
    if tuple(record.epoch for record in existing_history) != expected_history_epochs:
        raise ValueError(
            "Final-refit history must be contiguous and end before start_epoch"
        )

    history = list(existing_history)
    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter()
        set_training_mode()
        training_loss = train_cnn_epoch(
            model,
            optimizer,
            training_batches,
            device,
        )
        history.append(
            FinalRefitEpochRecord(
                epoch=epoch,
                training_loss=training_loss,
                duration_seconds=time.perf_counter() - started,
            )
        )
        if progress_callback is not None:
            progress_callback(stage, history[-1])
        if checkpoint_callback is not None:
            checkpoint_callback(
                stage,
                model,
                optimizer,
                tuple(history),
                epoch == epochs,
            )
    return FinalRefitStageResult(
        history=tuple(history),
        completed_epochs=len(history),
    )


def fit_efficientnet_b0_final_refit(
    model: nn.Module,
    training_batches: BatchIterable,
    device: torch.device | str,
    *,
    stage1_epochs: int = FINAL_REFIT_STAGE1_EPOCHS,
    stage2_epochs: int = FINAL_REFIT_STAGE2_EPOCHS,
    progress_callback: FinalRefitProgressCallback | None = None,
) -> FinalCnnRefitResult:
    """Run the frozen 7/20 final refit with no validation-driven decisions."""
    if stage1_epochs != FINAL_REFIT_STAGE1_EPOCHS:
        raise ValueError("Final CNN Stage-1 epochs must equal 7")
    if stage2_epochs != FINAL_REFIT_STAGE2_EPOCHS:
        raise ValueError("Final CNN Stage-2 epochs must equal 20")

    model.to(device)
    stage1 = fit_cnn_stage_fixed_epochs(
        model,
        build_stage1_optimizer(model),
        training_batches,
        device,
        epochs=stage1_epochs,
        set_training_mode=lambda: set_cnn_training_mode(
            model,
            SELECTED_BACKBONE,
            stage=1,
        ),
        stage=1,
        progress_callback=progress_callback,
    )
    prepare_stage2_model(model, SELECTED_BACKBONE)
    stage2 = fit_cnn_stage_fixed_epochs(
        model,
        build_stage2_optimizer(model),
        training_batches,
        device,
        epochs=stage2_epochs,
        set_training_mode=lambda: set_cnn_training_mode(
            model,
            SELECTED_BACKBONE,
            stage=2,
        ),
        stage=2,
        progress_callback=progress_callback,
    )
    return FinalCnnRefitResult(stage1=stage1, stage2=stage2)
