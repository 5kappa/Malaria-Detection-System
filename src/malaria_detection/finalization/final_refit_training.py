"""Resumable fixed-epoch CNN training for the sealed final refit."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from malaria_detection.cnn.cnn_data import VerifiedCnnDataset
from malaria_detection.cnn.cnn_feasibility import (
    build_stage1_optimizer,
    build_stage2_optimizer,
    prepare_stage2_model,
    set_cnn_training_mode,
)
from malaria_detection.cnn.cnn_training import (
    FINAL_REFIT_STAGE1_EPOCHS,
    FINAL_REFIT_STAGE2_EPOCHS,
    FinalCnnRefitResult,
    FinalRefitEpochRecord,
    FinalRefitStageResult,
    fit_cnn_stage_fixed_epochs,
)
from malaria_detection.finalization.final_refit_checkpoint import (
    FinalRefitCheckpointIdentity,
    build_final_refit_checkpoint,
    publish_final_refit_checkpoint,
    restore_final_refit_history,
)

TrainingProgressCallback = Callable[[int, FinalRefitEpochRecord], None]


def _state_dictionary(checkpoint: Mapping[str, object], name: str) -> dict:
    value = checkpoint.get(name)
    if not isinstance(value, dict):
        raise TypeError(f"Final-refit checkpoint {name} must be a dictionary")
    return value


def _restore_random_state(
    training_loader: Any,
    checkpoint: Mapping[str, object],
) -> None:
    generator = training_loader.generator
    if generator is None:
        raise RuntimeError("Final-refit loader is missing its shuffle generator")
    shuffle_state = checkpoint.get("shuffle_generator_state")
    if not isinstance(shuffle_state, torch.Tensor):
        raise TypeError("Checkpoint shuffle-generator state must be a tensor")
    generator.set_state(shuffle_state)

    dataset = training_loader.dataset
    if not isinstance(dataset, VerifiedCnnDataset):
        raise TypeError("Final-refit loader has an unsupported dataset")
    augmentation_state = checkpoint.get("augmentation_random_state")
    if not isinstance(augmentation_state, tuple):
        raise TypeError("Checkpoint augmentation state must be a tuple")
    dataset.restore_augmentation_random_state(augmentation_state)

    torch_state = checkpoint.get("torch_random_state")
    if not isinstance(torch_state, torch.Tensor):
        raise TypeError("Checkpoint Torch random state must be a tensor")
    torch.set_rng_state(torch_state)


def train_cnn_final_refit_resumable(
    model: nn.Module,
    training_loader: Any,
    device: object,
    *,
    identity: FinalRefitCheckpointIdentity,
    progress: Mapping[str, object],
    progress_path: Path,
    resume_checkpoint: Mapping[str, object] | None,
    progress_callback: TrainingProgressCallback | None = None,
) -> tuple[nn.Module, FinalCnnRefitResult, dict[str, object]]:
    """Run or resume the exact 7/20 protocol without validation decisions."""
    if identity.stage1_epochs != FINAL_REFIT_STAGE1_EPOCHS:
        raise ValueError("Final-refit checkpoint identity must use 7 Stage-1 epochs")
    if identity.stage2_epochs != FINAL_REFIT_STAGE2_EPOCHS:
        raise ValueError("Final-refit checkpoint identity must use 20 Stage-2 epochs")
    active_progress = progress.get("active_progress")
    if resume_checkpoint is None and active_progress is not None:
        raise ValueError("Active progress requires its authenticated checkpoint")
    if resume_checkpoint is not None and active_progress is None:
        raise ValueError("Resume checkpoint is not committed by the progress ledger")

    generator = training_loader.generator
    if generator is None:
        raise RuntimeError("Final-refit loader is missing its shuffle generator")
    dataset = training_loader.dataset
    if not isinstance(dataset, VerifiedCnnDataset):
        raise TypeError("Final-refit loader has an unsupported dataset")

    current_progress = dict(progress)
    stage1_result: FinalRefitStageResult | None = None

    def save_epoch_checkpoint(
        stage: int,
        current_model: nn.Module,
        optimizer: torch.optim.Optimizer,
        history: tuple[FinalRefitEpochRecord, ...],
        stage_complete: bool,
    ) -> None:
        nonlocal current_progress
        checkpoint = build_final_refit_checkpoint(
            identity=identity,
            stage=stage,
            stage_complete=stage_complete,
            model_state=current_model.state_dict(),
            optimizer_state=optimizer.state_dict(),
            history=history,
            stage1_history=(
                stage1_result.history if stage1_result is not None else ()
            ),
            torch_random_state=torch.get_rng_state(),
            shuffle_generator_state=generator.get_state(),
            augmentation_random_state=dataset.augmentation_random_state(),
        )
        current_progress = publish_final_refit_checkpoint(
            checkpoint=checkpoint,
            progress=current_progress,
            progress_path=progress_path,
            identity=identity,
        )

    checkpoint = resume_checkpoint
    model.to(device)
    if checkpoint is None or checkpoint.get("stage") == 1:
        if checkpoint is None:
            optimizer = build_stage1_optimizer(model)
            stage1_history: tuple[FinalRefitEpochRecord, ...] = ()
            start_epoch = 1
            stage1_complete = False
        else:
            model.load_state_dict(_state_dictionary(checkpoint, "model_state"))
            optimizer = build_stage1_optimizer(model)
            optimizer.load_state_dict(
                _state_dictionary(checkpoint, "optimizer_state")
            )
            stage1_history = restore_final_refit_history(
                checkpoint.get("history")
            )
            start_epoch = int(checkpoint["completed_epoch"]) + 1
            stage1_complete = bool(checkpoint["stage_complete"])
            _restore_random_state(training_loader, checkpoint)

        if stage1_complete:
            stage1_result = FinalRefitStageResult(
                history=stage1_history,
                completed_epochs=len(stage1_history),
            )
        else:
            stage1_result = fit_cnn_stage_fixed_epochs(
                model,
                optimizer,
                training_loader,
                device,
                epochs=identity.stage1_epochs,
                set_training_mode=lambda: set_cnn_training_mode(
                    model,
                    identity.backbone,
                    stage=1,
                ),
                stage=1,
                progress_callback=progress_callback,
                start_epoch=start_epoch,
                existing_history=stage1_history,
                checkpoint_callback=save_epoch_checkpoint,
            )

        prepare_stage2_model(model, identity.backbone)
        optimizer = build_stage2_optimizer(model)
        stage2_history: tuple[FinalRefitEpochRecord, ...] = ()
        start_epoch = 1
        stage2_complete = False
    else:
        if checkpoint.get("stage") != 2:
            raise ValueError("Final-refit checkpoint stage is invalid")
        stage1_history = restore_final_refit_history(
            checkpoint.get("stage1_history")
        )
        stage1_result = FinalRefitStageResult(
            history=stage1_history,
            completed_epochs=len(stage1_history),
        )
        prepare_stage2_model(model, identity.backbone)
        model.load_state_dict(_state_dictionary(checkpoint, "model_state"))
        optimizer = build_stage2_optimizer(model)
        optimizer.load_state_dict(_state_dictionary(checkpoint, "optimizer_state"))
        stage2_history = restore_final_refit_history(checkpoint.get("history"))
        start_epoch = int(checkpoint["completed_epoch"]) + 1
        stage2_complete = bool(checkpoint["stage_complete"])
        _restore_random_state(training_loader, checkpoint)

    if stage2_complete:
        stage2_result = FinalRefitStageResult(
            history=stage2_history,
            completed_epochs=len(stage2_history),
        )
    else:
        stage2_result = fit_cnn_stage_fixed_epochs(
            model,
            optimizer,
            training_loader,
            device,
            epochs=identity.stage2_epochs,
            set_training_mode=lambda: set_cnn_training_mode(
                model,
                identity.backbone,
                stage=2,
            ),
            stage=2,
            progress_callback=progress_callback,
            start_epoch=start_epoch,
            existing_history=stage2_history,
            checkpoint_callback=save_epoch_checkpoint,
        )
    if stage1_result is None:
        raise RuntimeError("Final-refit Stage 1 did not produce a result")
    return (
        model,
        FinalCnnRefitResult(stage1=stage1_result, stage2=stage2_result),
        current_progress,
    )
