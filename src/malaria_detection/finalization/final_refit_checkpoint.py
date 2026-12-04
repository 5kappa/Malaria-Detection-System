"""Authenticated epoch-boundary recovery checkpoints for the final CNN refit."""

from __future__ import annotations

import hashlib
import hmac
import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch

from malaria_detection.cnn.cnn_training import FinalRefitEpochRecord

FINAL_REFIT_CHECKPOINT_SCHEMA_VERSION = 1
FINAL_REFIT_PROGRESS_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class FinalRefitCheckpointIdentity:
    """Immutable experiment identity that every recovery checkpoint must match."""

    manifest_fingerprint: str
    split_fingerprint: str
    fit_ids_sha256: str
    config_sha256: str
    source_code_fingerprint: str
    transform_fingerprint: str
    backbone: str
    random_seed: int
    stage1_epochs: int
    stage2_epochs: int

    def as_record(self) -> dict[str, object]:
        """Return a plain record that is safe to store with ``torch.save``."""
        return asdict(self)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validated_sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be SHA-256")
    try:
        bytes.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{name} must be hexadecimal") from error
    return value.lower()


def _cpu_checkpoint_value(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {
            key: _cpu_checkpoint_value(item) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_cpu_checkpoint_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_checkpoint_value(item) for item in value)
    return value


def final_refit_history_record(
    history: Sequence[FinalRefitEpochRecord],
) -> list[dict[str, object]]:
    """Encode fixed-epoch history without validation-derived fields."""
    return [
        {
            "epoch": record.epoch,
            "training_loss": record.training_loss,
            "duration_seconds": record.duration_seconds,
        }
        for record in history
    ]


def restore_final_refit_history(
    raw_history: object,
) -> tuple[FinalRefitEpochRecord, ...]:
    """Decode and validate a contiguous fixed-epoch history."""
    if not isinstance(raw_history, list) or any(
        not isinstance(record, dict) for record in raw_history
    ):
        raise TypeError("Final-refit checkpoint history must be a list of objects")
    history = tuple(
        FinalRefitEpochRecord(
            epoch=int(record["epoch"]),
            training_loss=float(record["training_loss"]),
            duration_seconds=float(record["duration_seconds"]),
        )
        for record in raw_history
    )
    if tuple(record.epoch for record in history) != tuple(
        range(1, len(history) + 1)
    ):
        raise ValueError("Final-refit checkpoint history is not contiguous")
    return history


def build_final_refit_checkpoint(
    *,
    identity: FinalRefitCheckpointIdentity,
    stage: int,
    stage_complete: bool,
    model_state: Mapping[str, object],
    optimizer_state: Mapping[str, object],
    history: Sequence[FinalRefitEpochRecord],
    stage1_history: Sequence[FinalRefitEpochRecord],
    torch_random_state: torch.Tensor,
    shuffle_generator_state: torch.Tensor,
    augmentation_random_state: tuple[object, ...],
) -> dict[str, object]:
    """Build one plain, CPU-backed recovery payload after a completed epoch."""
    if stage not in {1, 2}:
        raise ValueError("Final-refit checkpoint stage must be 1 or 2")
    completed_epoch = len(history)
    maximum_epochs = (
        identity.stage1_epochs if stage == 1 else identity.stage2_epochs
    )
    if completed_epoch < 1 or completed_epoch > maximum_epochs:
        raise ValueError("Final-refit checkpoint epoch is outside the stage schedule")
    if stage_complete != (completed_epoch == maximum_epochs):
        raise ValueError("Final-refit checkpoint completion flag is inconsistent")
    if stage == 1 and stage1_history:
        raise ValueError("Stage-1 checkpoint cannot contain prior Stage-1 history")
    if stage == 2 and len(stage1_history) != identity.stage1_epochs:
        raise ValueError("Stage-2 checkpoint requires complete Stage-1 history")
    restore_final_refit_history(final_refit_history_record(history))
    restore_final_refit_history(final_refit_history_record(stage1_history))
    return {
        "schema_version": FINAL_REFIT_CHECKPOINT_SCHEMA_VERSION,
        "identity": identity.as_record(),
        "stage": stage,
        "completed_epoch": completed_epoch,
        "stage_complete": stage_complete,
        "model_state": _cpu_checkpoint_value(dict(model_state)),
        "optimizer_state": _cpu_checkpoint_value(dict(optimizer_state)),
        "history": final_refit_history_record(history),
        "stage1_history": final_refit_history_record(stage1_history),
        "torch_random_state": torch_random_state.detach().cpu().clone(),
        "shuffle_generator_state": (
            shuffle_generator_state.detach().cpu().clone()
        ),
        "augmentation_random_state": augmentation_random_state,
    }


def save_final_refit_checkpoint_atomic(
    checkpoint: Mapping[str, object],
    path: Path,
) -> str:
    """Atomically publish a recovery checkpoint and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        torch.save(dict(checkpoint), temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return _sha256_file(path)


def load_final_refit_checkpoint(
    path: Path,
    *,
    expected_sha256: str,
    expected_identity: FinalRefitCheckpointIdentity,
) -> dict[str, object]:
    """Authenticate a recovery checkpoint before returning any training state."""
    if not path.is_file():
        raise FileNotFoundError("Final-refit recovery checkpoint is missing")
    actual_sha256 = _sha256_file(path)
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise ValueError("Final-refit recovery checkpoint checksum mismatch")
    decoded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(decoded, dict):
        raise TypeError("Final-refit recovery checkpoint must be a dictionary")
    checkpoint = cast(dict[str, object], decoded)
    if checkpoint.get("schema_version") != FINAL_REFIT_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Final-refit recovery checkpoint schema is unsupported")
    if checkpoint.get("identity") != expected_identity.as_record():
        raise ValueError("Final-refit recovery checkpoint identity mismatch")

    stage = checkpoint.get("stage")
    if stage not in {1, 2}:
        raise ValueError("Final-refit recovery checkpoint stage is invalid")
    history = restore_final_refit_history(checkpoint.get("history"))
    stage1_history = restore_final_refit_history(
        checkpoint.get("stage1_history")
    )
    completed_epoch = checkpoint.get("completed_epoch")
    if completed_epoch != len(history):
        raise ValueError("Final-refit checkpoint epoch does not match its history")
    maximum_epochs = (
        expected_identity.stage1_epochs
        if stage == 1
        else expected_identity.stage2_epochs
    )
    if not history or len(history) > maximum_epochs:
        raise ValueError("Final-refit checkpoint history exceeds its schedule")
    if checkpoint.get("stage_complete") != (len(history) == maximum_epochs):
        raise ValueError("Final-refit checkpoint completion flag is inconsistent")
    if stage == 1 and stage1_history:
        raise ValueError("Stage-1 checkpoint contains unexpected prior history")
    if stage == 2 and len(stage1_history) != expected_identity.stage1_epochs:
        raise ValueError("Stage-2 checkpoint lacks complete Stage-1 history")
    for field_name in ("model_state", "optimizer_state"):
        if not isinstance(checkpoint.get(field_name), dict):
            raise TypeError(f"Final-refit checkpoint {field_name} must be a dictionary")
    for field_name in ("torch_random_state", "shuffle_generator_state"):
        if not isinstance(checkpoint.get(field_name), torch.Tensor):
            raise TypeError(f"Final-refit checkpoint {field_name} must be a tensor")
    if not isinstance(checkpoint.get("augmentation_random_state"), tuple):
        raise TypeError(
            "Final-refit checkpoint augmentation_random_state must be a tuple"
        )
    return checkpoint


def new_final_refit_progress(
    identity: FinalRefitCheckpointIdentity,
) -> dict[str, object]:
    """Create the initial ledger before any final-refit epoch is completed."""
    return {
        "schema_version": FINAL_REFIT_PROGRESS_SCHEMA_VERSION,
        "identity": identity.as_record(),
        "status": "ready",
        "active_checkpoint_path": None,
        "active_checkpoint_sha256": None,
        "active_progress": None,
    }


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            output_file.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _active_checkpoint_path(
    progress_path: Path,
    stage: int,
    completed_epoch: int,
) -> Path:
    return progress_path.with_name(
        f"{progress_path.stem}_active_stage_{stage}_epoch_{completed_epoch}.pt"
    )


def _validate_progress_identity(
    progress: Mapping[str, object],
    identity: FinalRefitCheckpointIdentity,
) -> None:
    if progress.get("schema_version") != FINAL_REFIT_PROGRESS_SCHEMA_VERSION:
        raise ValueError("Final-refit progress schema is unsupported")
    if progress.get("identity") != identity.as_record():
        raise ValueError("Final-refit progress identity mismatch")


def _validate_completed_progress_identity(
    progress: Mapping[str, object],
    identity: FinalRefitCheckpointIdentity,
) -> None:
    if progress.get("schema_version") != FINAL_REFIT_PROGRESS_SCHEMA_VERSION:
        raise ValueError("Final-refit progress schema is unsupported")
    recorded_identity = progress.get("identity")
    if not isinstance(recorded_identity, dict):
        raise TypeError("Final-refit progress identity must be a dictionary")
    expected_identity = identity.as_record()
    if set(recorded_identity) != set(expected_identity):
        raise ValueError("Completed final-refit progress identity mismatch")
    for field_name, expected_value in expected_identity.items():
        if field_name == "source_code_fingerprint":
            continue
        if recorded_identity[field_name] != expected_value:
            raise ValueError("Completed final-refit progress identity mismatch")
    _validated_sha256(
        recorded_identity["source_code_fingerprint"],
        "Completed final-refit source fingerprint",
    )


def completed_final_cnn_artifact_sha256(
    progress: Mapping[str, object],
) -> str:
    """Return the authenticated CNN checksum from a completed progress ledger."""
    if progress.get("status") != "complete_pending_test":
        raise ValueError("Final-refit progress is not complete")
    return _validated_sha256(
        progress.get("final_cnn_artifact_sha256"),
        "Final CNN artifact checksum",
    )


def _recorded_active_checkpoint_path(
    progress: Mapping[str, object],
    progress_path: Path,
) -> Path | None:
    recorded_path = progress.get("active_checkpoint_path")
    recorded_sha256 = progress.get("active_checkpoint_sha256")
    active_progress = progress.get("active_progress")
    if (
        recorded_path is None
        and recorded_sha256 is None
        and active_progress is None
    ):
        return None
    if (
        not isinstance(recorded_path, str)
        or not isinstance(recorded_sha256, str)
        or not isinstance(active_progress, dict)
    ):
        raise TypeError("Final-refit active checkpoint identity is incomplete")
    stage = active_progress.get("stage")
    completed_epoch = active_progress.get("completed_epoch")
    if not isinstance(stage, int) or not isinstance(completed_epoch, int):
        raise TypeError("Final-refit active progress is incomplete")
    expected_path = _active_checkpoint_path(
        progress_path,
        stage,
        completed_epoch,
    )
    if recorded_path != expected_path.name:
        raise ValueError("Final-refit active checkpoint path is inconsistent")
    return expected_path


def publish_final_refit_checkpoint(
    *,
    checkpoint: Mapping[str, object],
    progress: Mapping[str, object],
    progress_path: Path,
    identity: FinalRefitCheckpointIdentity,
) -> dict[str, object]:
    """Commit a checkpoint generation before switching the progress ledger."""
    _validate_progress_identity(progress, identity)
    previous_path = _recorded_active_checkpoint_path(progress, progress_path)
    stage = checkpoint.get("stage")
    completed_epoch = checkpoint.get("completed_epoch")
    if not isinstance(stage, int) or not isinstance(completed_epoch, int):
        raise TypeError("Final-refit checkpoint progress is incomplete")
    next_path = _active_checkpoint_path(progress_path, stage, completed_epoch)
    checkpoint_sha256 = save_final_refit_checkpoint_atomic(checkpoint, next_path)
    next_progress = dict(progress)
    next_progress.update(
        {
            "status": "running",
            "active_checkpoint_path": next_path.name,
            "active_checkpoint_sha256": checkpoint_sha256,
            "active_progress": {
                "stage": stage,
                "completed_epoch": completed_epoch,
                "stage_complete": checkpoint.get("stage_complete"),
            },
        }
    )
    _write_json_atomic(progress_path, next_progress)
    if previous_path is not None and previous_path != next_path:
        previous_path.unlink(missing_ok=True)
    return next_progress


def load_active_final_refit_checkpoint(
    progress: Mapping[str, object],
    progress_path: Path,
    identity: FinalRefitCheckpointIdentity,
) -> dict[str, object] | None:
    """Load only the checkpoint generation committed by the progress ledger."""
    _validate_progress_identity(progress, identity)
    checkpoint_path = _recorded_active_checkpoint_path(progress, progress_path)
    if checkpoint_path is None:
        return None
    checkpoint_sha256 = progress.get("active_checkpoint_sha256")
    if not isinstance(checkpoint_sha256, str):
        raise TypeError("Final-refit active checkpoint checksum is missing")
    return load_final_refit_checkpoint(
        checkpoint_path,
        expected_sha256=checkpoint_sha256,
        expected_identity=identity,
    )


def initialize_final_refit_progress(
    progress_path: Path,
    identity: FinalRefitCheckpointIdentity,
) -> dict[str, object]:
    """Create one new authenticated progress ledger without overwriting state."""
    if progress_path.exists():
        raise FileExistsError("Final-refit progress ledger already exists")
    orphan_pattern = f"{progress_path.stem}_active_stage_*_epoch_*.pt"
    orphaned = sorted(progress_path.parent.glob(orphan_pattern))
    if orphaned:
        raise FileExistsError(
            f"Untracked final-refit checkpoint exists: {orphaned[0]}"
        )
    progress = new_final_refit_progress(identity)
    _write_json_atomic(progress_path, progress)
    return progress


def read_final_refit_progress(
    progress_path: Path,
    identity: FinalRefitCheckpointIdentity,
    *,
    allow_completed_source_drift: bool = False,
) -> dict[str, object]:
    """Read and authenticate the persisted progress ledger."""
    try:
        decoded = json.loads(progress_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError("Final-refit progress ledger is missing") from None
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Final-refit progress ledger is not valid JSON") from error
    if not isinstance(decoded, dict):
        raise TypeError("Final-refit progress ledger must be a dictionary")
    progress = cast(dict[str, object], decoded)
    completed = progress.get("status") == "complete_pending_test"
    if completed and allow_completed_source_drift:
        _validate_completed_progress_identity(progress, identity)
        completed_final_cnn_artifact_sha256(progress)
    else:
        _validate_progress_identity(progress, identity)
    active_path = _recorded_active_checkpoint_path(progress, progress_path)
    if completed and active_path is not None:
        raise ValueError("Completed final-refit progress has an active checkpoint")
    return progress


def complete_final_refit_progress(
    progress: Mapping[str, object],
    progress_path: Path,
    identity: FinalRefitCheckpointIdentity,
    *,
    final_artifact_sha256: str,
) -> dict[str, object]:
    """Commit completion before removing the last recovery checkpoint."""
    _validate_progress_identity(progress, identity)
    active_path = _recorded_active_checkpoint_path(progress, progress_path)
    active_progress = progress.get("active_progress")
    if active_path is None or not isinstance(active_progress, dict):
        raise ValueError("Final-refit completion requires an active checkpoint")
    if active_progress != {
        "stage": 2,
        "completed_epoch": identity.stage2_epochs,
        "stage_complete": True,
    }:
        raise ValueError("Final-refit completion requires the final Stage-2 epoch")
    final_artifact_sha256 = _validated_sha256(
        final_artifact_sha256,
        "Final artifact checksum",
    )

    completed = dict(progress)
    completed.update(
        {
            "status": "complete_pending_test",
            "active_checkpoint_path": None,
            "active_checkpoint_sha256": None,
            "active_progress": None,
            "final_cnn_artifact_sha256": final_artifact_sha256,
        }
    )
    _write_json_atomic(progress_path, completed)
    active_path.unlink(missing_ok=True)
    return completed
