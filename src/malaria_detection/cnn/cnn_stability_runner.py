"""Run and resume the locked three-seed EfficientNet-B0 stability study."""

import argparse
import copy
import gc
import hashlib
import importlib
import json
import os
import platform
import random
import statistics
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from malaria_detection.cnn.cnn_data import (
    VerifiedCnnDataset,
    build_cnn_data_loaders,
    fingerprint_manifest_ids,
    select_partition_rows,
)
from malaria_detection.cnn.cnn_feasibility import (
    build_stage1_model,
    build_stage1_optimizer,
    build_stage2_optimizer,
    prepare_stage2_model,
    set_cnn_training_mode,
)
from malaria_detection.cnn.cnn_feasibility_runner import authenticate_manifest
from malaria_detection.cnn.cnn_training import (
    EARLY_STOPPING_PATIENCE,
    SELECTED_BACKBONE,
    STAGE1_MAX_EPOCHS,
    STAGE2_MAX_EPOCHS,
    EpochRecord,
    StageTrainingResult,
    ValidationLossEarlyStopping,
    fit_cnn_stage,
)
from malaria_detection.config import load_config

REPORT_SCHEMA_VERSION = 1
ACTIVE_CHECKPOINT_SCHEMA_VERSION = 1
DEFAULT_REPORT_PATH = Path("reports/experiments/phase6_cnn_stability.json")
IDENTITY_KEYS = (
    "schema_version",
    "purpose",
    "source_identity",
    "environment",
    "config_sha256",
    "manifest_raw_sha256",
    "manifest_metadata_sha256",
    "manifest_fingerprint",
    "split_fingerprint",
    "data_identity",
    "model_identity",
    "training_protocol",
)


class TrainingPaused(RuntimeError):
    """Signal that an authenticated epoch-boundary pause was completed."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_identity(project_root: Path) -> dict[str, object]:
    source_paths = sorted(
        (project_root / "src" / "malaria_detection").rglob("*.py"),
        key=lambda path: path.relative_to(project_root).as_posix(),
    )
    source_paths.extend(
        path
        for path in (
            project_root / "requirements.txt",
            project_root / "configs" / "pipeline.json",
        )
        if path.exists()
    )
    digest = hashlib.sha256()
    for path in source_paths:
        relative_path = path.relative_to(project_root).as_posix()
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "source_code_fingerprint": digest.hexdigest(),
        "source_file_count": len(source_paths),
    }


def _environment(torch_directml: Any) -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            package: version(package)
            for package in (
                "numpy",
                "scikit-learn",
                "torch",
                "torchvision",
                "torch-directml",
            )
        },
        "directml_device_count": torch_directml.device_count(),
        "directml_device_name": torch_directml.device_name(0).rstrip("\x00"),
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


def _save_weights_atomic(
    model: torch.nn.Module,
    path: Path,
    *,
    replace_existing: bool,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace_existing:
        raise FileExistsError(f"CNN seed checkpoint already exists: {path}")
    state_dict = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        torch.save(state_dict, temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return _sha256_file(path)


def _save_torch_atomic(payload: object, path: Path) -> str:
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
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return _sha256_file(path)


def _cpu_checkpoint_value(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {
            key: _cpu_checkpoint_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_cpu_checkpoint_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_checkpoint_value(item) for item in value)
    return value


def _active_checkpoint_path(
    report_path: Path,
    seed: int,
    stage: int,
    completed_epoch: int,
) -> Path:
    return report_path.with_name(
        f"{report_path.stem}_active_seed_{seed}_stage_{stage}_"
        f"epoch_{completed_epoch}.pt"
    )


def _active_checkpoint_paths(report_path: Path) -> list[Path]:
    prefix = f"{report_path.stem}_active_"
    try:
        return sorted(
            path
            for path in report_path.parent.iterdir()
            if path.is_file()
            and path.name.startswith(prefix)
            and path.suffix == ".pt"
        )
    except FileNotFoundError:
        return []


def _pause_request_path(report_path: Path) -> Path:
    return report_path.with_name(f"{report_path.stem}.pause")


def _history_records(history: Sequence[EpochRecord]) -> list[dict[str, object]]:
    return [
        {
            "epoch": record.epoch,
            "training_loss": record.training_loss,
            "validation_loss": record.validation_loss,
            "duration_seconds": record.duration_seconds,
        }
        for record in history
    ]


def _restore_history(raw_history: object) -> tuple[EpochRecord, ...]:
    if not isinstance(raw_history, list) or any(
        not isinstance(record, dict) for record in raw_history
    ):
        raise TypeError("Active CNN checkpoint history must be a list of objects")
    return tuple(
        EpochRecord(
            epoch=int(record["epoch"]),
            training_loss=float(record["training_loss"]),
            validation_loss=float(record["validation_loss"]),
            duration_seconds=float(record["duration_seconds"]),
        )
        for record in raw_history
    )


def _stage_result_from_record(raw_result: object) -> StageTrainingResult:
    if not isinstance(raw_result, dict):
        raise TypeError("Restored Stage-1 result must be an object")
    return StageTrainingResult(
        history=_restore_history(raw_result["history"]),
        best_epoch=int(raw_result["best_epoch"]),
        best_validation_loss=float(raw_result["best_validation_loss"]),
        stopped_early=bool(raw_result["stopped_early"]),
    )


def _set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _stage_record(result: StageTrainingResult) -> dict[str, object]:
    return {
        "best_epoch": result.best_epoch,
        "best_validation_loss": result.best_validation_loss,
        "stopped_early": result.stopped_early,
        "epochs_completed": len(result.history),
        "history": _history_records(result.history),
    }


def evaluate_validation_metrics(
    model: torch.nn.Module,
    validation_loader: Any,
    device: object,
    *,
    decision_boundary: float,
) -> dict[str, float]:
    """Evaluate the restored Stage-2 checkpoint on validation data."""
    model.eval()
    target_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in validation_loader:
            logits = model(inputs.to(device))
            scores = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            target_parts.append(targets.numpy().reshape(-1))
            score_parts.append(scores)
    if not target_parts:
        raise ValueError("CNN validation loader produced no examples")
    targets = np.concatenate(target_parts).astype(np.int64, copy=False)
    scores = np.concatenate(score_parts)
    if set(np.unique(targets)) != {0, 1}:
        raise ValueError("CNN validation metrics require both binary classes")
    predictions = (scores >= decision_boundary).astype(np.int64)
    true_negative = int(np.sum((targets == 0) & (predictions == 0)))
    false_positive = int(np.sum((targets == 0) & (predictions == 1)))
    specificity = true_negative / (true_negative + false_positive)
    return {
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(targets, predictions)
        ),
        "specificity": float(specificity),
        "roc_auc": float(roc_auc_score(targets, scores)),
    }


def summarize_seed_runs(runs: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Summarize stability without selecting a favorable seed."""
    if not runs:
        raise ValueError("Cannot summarize an empty CNN stability study")
    metrics = cast(Mapping[str, object], runs[0]["validation_metrics"])
    summary: dict[str, object] = {}
    for metric_name in metrics:
        values = [
            float(cast(Mapping[str, object], run["validation_metrics"])[metric_name])
            for run in runs
        ]
        summary[f"mean_{metric_name}"] = statistics.fmean(values)
        summary[f"std_{metric_name}"] = statistics.pstdev(values)
        summary[f"minimum_{metric_name}"] = min(values)
        summary[f"maximum_{metric_name}"] = max(values)
    stage1_epochs = [
        int(cast(Mapping[str, object], run["stage1"])["best_epoch"])
        for run in runs
    ]
    stage2_epochs = [
        int(cast(Mapping[str, object], run["stage2"])["best_epoch"])
        for run in runs
    ]
    summary["median_best_stage1_epoch"] = int(statistics.median(stage1_epochs))
    summary["median_best_stage2_epoch"] = int(statistics.median(stage2_epochs))
    summary["seed_selection_performed"] = False
    return summary


def _checkpoint_path(report_path: Path, seed: int) -> Path:
    return report_path.parent / f"phase6_cnn_seed_{seed}_weights.pt"


def _validate_resume_report(
    report: Mapping[str, object],
    expected: Mapping[str, object],
    report_path: Path,
    seeds: Sequence[int],
) -> list[dict[str, object]]:
    for key in IDENTITY_KEYS:
        if report.get(key) != expected[key]:
            raise ValueError(
                "Cannot resume CNN stability training with a different "
                f"{key.replace('_', ' ')}"
            )
    raw_runs = report.get("runs")
    if not isinstance(raw_runs, list) or any(
        not isinstance(run, dict) for run in raw_runs
    ):
        raise TypeError("CNN stability report runs must be a list of objects")
    runs = cast(list[dict[str, object]], raw_runs)
    completed_seeds = [int(run.get("seed", -1)) for run in runs]
    if completed_seeds != list(seeds[: len(completed_seeds)]):
        raise ValueError("Completed CNN seeds must form the locked leading sequence")
    for run in runs:
        seed = int(run["seed"])
        expected_checkpoint = _checkpoint_path(report_path, seed)
        recorded_checkpoint = run.get("checkpoint_path")
        if recorded_checkpoint != expected_checkpoint.name:
            raise ValueError("CNN checkpoint path does not match its locked seed")
        if not expected_checkpoint.is_file():
            raise FileNotFoundError(
                f"Completed seed {seed} checkpoint is missing: {expected_checkpoint}"
            )
        if _sha256_file(expected_checkpoint) != run.get("checkpoint_sha256"):
            raise ValueError(f"Completed seed {seed} checkpoint checksum mismatch")
    status = report.get("status")
    if status not in {"running", "failed", "paused", "interrupted", "complete"}:
        raise ValueError("CNN stability report has an unsupported status")
    if status == "complete" and len(runs) != len(seeds):
        raise ValueError("A complete CNN stability report must contain every seed")
    return runs


def _progress_printer(seed: int):
    def report_progress(
        stage: int,
        record: EpochRecord,
        best_epoch: int,
        epochs_without_improvement: int,
    ) -> None:
        print(
            f"Seed {seed} | Stage {stage} | epoch {record.epoch} | "
            f"train BCE {record.training_loss:.6f} | "
            f"validation BCE {record.validation_loss:.6f} | "
            f"{record.duration_seconds:.1f}s | "
            f"best epoch {best_epoch} | "
            f"non-improving {epochs_without_improvement}/"
            f"{EARLY_STOPPING_PATIENCE}",
            flush=True,
        )

    return report_progress


def _initial_report(
    *,
    project_root: Path,
    config_path: Path,
    manifest_path: Path,
    manifest_metadata_path: Path,
    manifest_fingerprint: str,
    split_fingerprint: str,
    data_identity: Mapping[str, object],
    model_identity: Mapping[str, object],
    training_protocol: Mapping[str, object],
    environment: Mapping[str, object],
) -> dict[str, object]:
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "purpose": "efficientnet_b0_three_seed_stability",
        "status": "running",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "completed_at_utc": None,
        "process_id": os.getpid(),
        "source_identity": _source_identity(project_root),
        "environment": dict(environment),
        "config_sha256": _sha256_file(config_path),
        "manifest_raw_sha256": _sha256_file(manifest_path),
        "manifest_metadata_sha256": _sha256_file(manifest_metadata_path),
        "manifest_fingerprint": manifest_fingerprint,
        "split_fingerprint": split_fingerprint,
        "data_identity": dict(data_identity),
        "model_identity": dict(model_identity),
        "training_protocol": dict(training_protocol),
        "test_partition_opened": False,
        "predictive_backbone_comparison_performed": False,
        "runs": [],
        "summary": None,
        "active_seed": None,
        "active_progress": None,
        "active_checkpoint_path": None,
        "active_checkpoint_sha256": None,
        "last_error": None,
    }


def _prepare_inputs(
    project_root: Path,
    config_path: Path,
) -> tuple[
    Mapping[str, object],
    Path,
    Path,
    list[dict[str, str]],
    str,
    str,
    Mapping[str, object],
    Mapping[str, object],
    dict[str, object],
]:
    config = load_config(config_path)
    paths = cast(Mapping[str, object], config["paths"])
    manifest_path = project_root / str(paths["manifest_path"])
    manifest_metadata_path = manifest_path.with_suffix(".json")
    rows, manifest_fingerprint, split_fingerprint = authenticate_manifest(
        manifest_path,
        manifest_metadata_path,
    )
    models_config = cast(Mapping[str, object], config["models"])
    cnn_model_config = cast(Mapping[str, object], models_config["cnn"])
    training_protocol = cast(
        Mapping[str, object],
        cnn_model_config["training_protocol"],
    )
    model_identity = {
        "backbone": cnn_model_config["backbone"],
        "pretrained_weight_identifier": cnn_model_config[
            "pretrained_weight_identifier"
        ],
        "output_logits": 1,
    }
    training_rows = select_partition_rows(rows, "train")
    validation_rows = select_partition_rows(rows, "validation")
    data_identity = {
        "training_record_count": len(training_rows),
        "validation_record_count": len(validation_rows),
        "training_ids_sha256": fingerprint_manifest_ids(training_rows),
        "validation_ids_sha256": fingerprint_manifest_ids(validation_rows),
        "test_record_count": sum(row["partition"] == "test" for row in rows),
        "cnn_transform_fingerprint": hashlib.sha256(
            json.dumps(
                config["image_preprocessing"],
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }
    return (
        config,
        manifest_path,
        manifest_metadata_path,
        rows,
        manifest_fingerprint,
        split_fingerprint,
        training_protocol,
        model_identity,
        data_identity,
    )


def run_preflight(project_root: Path, config_path: Path) -> dict[str, object]:
    """Open one batch per development partition and run a DirectML forward pass."""
    resolved_root = project_root.resolve()
    (
        config,
        _,
        _,
        rows,
        manifest_fingerprint,
        split_fingerprint,
        protocol,
        _,
        data_identity,
    ) = _prepare_inputs(resolved_root, config_path.resolve())
    seed = int(cast(Sequence[object], protocol["seeds"])[0])
    training_loader, validation_loader, _ = build_cnn_data_loaders(
        rows,
        resolved_root,
        cast(Mapping[str, object], config["image_preprocessing"]),
        SELECTED_BACKBONE,
        batch_size=int(protocol["batch_size"]),
        seed=seed,
    )
    training_inputs, training_targets = next(iter(training_loader))
    validation_inputs, validation_targets = next(iter(validation_loader))
    torch_directml = importlib.import_module("torch_directml")
    if torch_directml.device_count() < 1:
        raise RuntimeError("DirectML did not detect a GPU")
    device = torch_directml.device(0)
    _set_random_seed(seed)
    model = build_stage1_model(SELECTED_BACKBONE, pretrained=True).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(training_inputs.to(device))
    if logits.shape != training_targets.shape:
        raise ValueError("CNN preflight produced an unexpected output shape")
    return {
        "status": "ready",
        "manifest_fingerprint": manifest_fingerprint,
        "split_fingerprint": split_fingerprint,
        "data_identity": data_identity,
        "training_batch_shape": list(training_inputs.shape),
        "validation_batch_shape": list(validation_inputs.shape),
        "training_target_shape": list(training_targets.shape),
        "validation_target_shape": list(validation_targets.shape),
        "device_name": torch_directml.device_name(0).rstrip("\x00"),
        "test_partition_opened": False,
    }


def _persist_report(path: Path, report: dict[str, object]) -> None:
    report["updated_at_utc"] = datetime.now(UTC).isoformat()
    _write_json_atomic(path, report)


def _recorded_active_checkpoint_path(
    report: Mapping[str, object],
    report_path: Path,
    seed: int,
) -> Path | None:
    recorded_path = report.get("active_checkpoint_path")
    recorded_sha256 = report.get("active_checkpoint_sha256")
    progress = report.get("active_progress")
    if recorded_path is None and recorded_sha256 is None and progress is None:
        return None
    if (
        not isinstance(recorded_path, str)
        or not isinstance(recorded_sha256, str)
        or not isinstance(progress, Mapping)
    ):
        raise TypeError("Active CNN checkpoint identity is incomplete")
    stage = progress.get("stage")
    completed_epoch = progress.get("completed_epoch")
    if not isinstance(stage, int) or not isinstance(completed_epoch, int):
        raise TypeError("Active CNN checkpoint progress is incomplete")
    expected_path = _active_checkpoint_path(
        report_path,
        seed,
        stage,
        completed_epoch,
    )
    if recorded_path != expected_path.name:
        raise ValueError("Active CNN checkpoint path does not match its generation")
    return expected_path


def _publish_active_checkpoint(
    *,
    checkpoint_payload: Mapping[str, object],
    active_progress: Mapping[str, object],
    report: dict[str, object],
    report_path: Path,
    seed: int,
    stage: int,
    completed_epoch: int,
) -> None:
    previous_path = _recorded_active_checkpoint_path(report, report_path, seed)
    next_path = _active_checkpoint_path(
        report_path,
        seed,
        stage,
        completed_epoch,
    )
    checkpoint_sha256 = _save_torch_atomic(checkpoint_payload, next_path)
    next_report = copy.deepcopy(report)
    next_report["active_checkpoint_path"] = next_path.name
    next_report["active_checkpoint_sha256"] = checkpoint_sha256
    next_report["active_progress"] = dict(active_progress)
    next_report["status"] = "running"
    _persist_report(report_path, next_report)
    report.clear()
    report.update(next_report)
    if previous_path is not None and previous_path != next_path:
        previous_path.unlink(missing_ok=True)


def _publish_completed_seed(
    *,
    report: dict[str, object],
    report_path: Path,
    seed: int,
    completed_runs: Sequence[Mapping[str, object]],
    run_record: Mapping[str, object],
) -> None:
    previous_path = _recorded_active_checkpoint_path(report, report_path, seed)
    next_report = copy.deepcopy(report)
    next_report["runs"] = [*completed_runs, dict(run_record)]
    next_report["active_seed"] = None
    next_report["active_progress"] = None
    next_report["active_checkpoint_path"] = None
    next_report["active_checkpoint_sha256"] = None
    _persist_report(report_path, next_report)
    report.clear()
    report.update(next_report)
    if previous_path is not None:
        previous_path.unlink(missing_ok=True)


def _load_active_checkpoint(
    report: Mapping[str, object],
    report_path: Path,
    seed: int,
) -> dict[str, object] | None:
    expected_path = _recorded_active_checkpoint_path(report, report_path, seed)
    if expected_path is None:
        return None
    recorded_sha256 = cast(str, report["active_checkpoint_sha256"])
    if not expected_path.is_file():
        raise FileNotFoundError("Active CNN checkpoint is missing")
    if _sha256_file(expected_path) != recorded_sha256:
        raise ValueError("Active CNN checkpoint checksum mismatch")
    decoded = torch.load(expected_path, map_location="cpu", weights_only=True)
    if not isinstance(decoded, dict):
        raise TypeError("Active CNN checkpoint must contain a dictionary")
    checkpoint = cast(dict[str, object], decoded)
    if checkpoint.get("schema_version") != ACTIVE_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Active CNN checkpoint schema is unsupported")
    if checkpoint.get("seed") != seed:
        raise ValueError("Active CNN checkpoint belongs to a different seed")
    return checkpoint


def _restore_loader_random_state(
    training_loader: Any,
    checkpoint: Mapping[str, object],
) -> None:
    generator = training_loader.generator
    if generator is None:
        raise RuntimeError("Training loader is missing its shuffle generator")
    shuffle_state = checkpoint.get("shuffle_generator_state")
    if not isinstance(shuffle_state, torch.Tensor):
        raise TypeError("Checkpoint shuffle-generator state must be a tensor")
    generator.set_state(shuffle_state)
    dataset = training_loader.dataset
    if not isinstance(dataset, VerifiedCnnDataset):
        raise TypeError("Training loader has an unsupported dataset")
    augmentation_state = checkpoint.get("augmentation_random_state")
    if not isinstance(augmentation_state, tuple):
        raise TypeError("Checkpoint augmentation state must be a tuple")
    dataset.restore_augmentation_random_state(augmentation_state)
    torch_state = checkpoint.get("torch_random_state")
    if not isinstance(torch_state, torch.Tensor):
        raise TypeError("Checkpoint Torch random state must be a tensor")
    torch.set_rng_state(torch_state)


def _stage_result_from_training_state(
    history: tuple[EpochRecord, ...],
    stopper: ValidationLossEarlyStopping,
) -> StageTrainingResult:
    return StageTrainingResult(
        history=history,
        best_epoch=stopper.best_epoch,
        best_validation_loss=stopper.best_validation_loss,
        stopped_early=(
            stopper.epochs_without_improvement >= stopper.patience
        ),
    )


def _train_seed_resumable(
    *,
    seed: int,
    model: torch.nn.Module,
    training_loader: Any,
    validation_loader: Any,
    device: object,
    report: dict[str, object],
    report_path: Path,
    resume_checkpoint: Mapping[str, object] | None,
) -> tuple[torch.nn.Module, StageTrainingResult, StageTrainingResult, float]:
    pause_request_path = _pause_request_path(report_path)
    stage1_result: StageTrainingResult | None = None
    session_started = time.perf_counter()
    prior_elapsed_seconds = (
        float(resume_checkpoint.get("seed_elapsed_seconds", 0.0))
        if resume_checkpoint is not None
        else 0.0
    )

    def save_epoch_checkpoint(
        stage: int,
        current_model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        stopper: ValidationLossEarlyStopping,
        history: tuple[EpochRecord, ...],
        stage_complete: bool,
    ) -> None:
        generator = training_loader.generator
        if generator is None:
            raise RuntimeError("Training loader is missing its shuffle generator")
        dataset = training_loader.dataset
        if not isinstance(dataset, VerifiedCnnDataset):
            raise TypeError("Training loader has an unsupported dataset")
        checkpoint_payload = {
            "schema_version": ACTIVE_CHECKPOINT_SCHEMA_VERSION,
            "seed": seed,
            "stage": stage,
            "completed_epoch": history[-1].epoch,
            "stage_complete": stage_complete,
            "model_state": _cpu_checkpoint_value(current_model.state_dict()),
            "optimizer_state": _cpu_checkpoint_value(optimizer.state_dict()),
            "early_stopping_state": stopper.state_dict(),
            "history": _history_records(history),
            "stage1_result": (
                _stage_record(stage1_result)
                if stage1_result is not None
                else None
            ),
            "torch_random_state": torch.get_rng_state(),
            "shuffle_generator_state": generator.get_state(),
            "augmentation_random_state": dataset.augmentation_random_state(),
            "seed_elapsed_seconds": (
                prior_elapsed_seconds + time.perf_counter() - session_started
            ),
        }
        latest = history[-1]
        active_progress = {
            "seed": seed,
            "stage": stage,
            "completed_epoch": latest.epoch,
            "maximum_epochs": (
                STAGE1_MAX_EPOCHS if stage == 1 else STAGE2_MAX_EPOCHS
            ),
            "stage_complete": stage_complete,
            "training_loss": latest.training_loss,
            "validation_loss": latest.validation_loss,
            "epoch_duration_seconds": latest.duration_seconds,
            "mean_epoch_duration_seconds": statistics.fmean(
                record.duration_seconds for record in history
            ),
            "best_epoch": stopper.best_epoch,
            "best_validation_loss": stopper.best_validation_loss,
            "epochs_without_improvement": stopper.epochs_without_improvement,
        }
        _publish_active_checkpoint(
            checkpoint_payload=checkpoint_payload,
            active_progress=active_progress,
            report=report,
            report_path=report_path,
            seed=seed,
            stage=stage,
            completed_epoch=latest.epoch,
        )
        if pause_request_path.exists():
            pause_request_path.unlink()
            report["status"] = "paused"
            report["process_id"] = None
            report["paused_at_utc"] = datetime.now(UTC).isoformat()
            _persist_report(report_path, report)
            raise TrainingPaused(
                f"Paused seed {seed} after Stage {stage} epoch {latest.epoch}"
            )

    checkpoint = resume_checkpoint
    if checkpoint is None or int(checkpoint["stage"]) == 1:
        if checkpoint is None:
            model.to(device)
            optimizer = build_stage1_optimizer(model)
            stopper = ValidationLossEarlyStopping(EARLY_STOPPING_PATIENCE)
            history: tuple[EpochRecord, ...] = ()
            start_epoch = 1
            stage_complete = False
        else:
            raw_model_state = checkpoint.get("model_state")
            if not isinstance(raw_model_state, dict):
                raise TypeError("Active model state must be a dictionary")
            model.load_state_dict(raw_model_state)
            model.to(device)
            optimizer = build_stage1_optimizer(model)
            raw_optimizer_state = checkpoint.get("optimizer_state")
            if not isinstance(raw_optimizer_state, dict):
                raise TypeError("Active optimizer state must be a dictionary")
            optimizer.load_state_dict(raw_optimizer_state)
            raw_stopper_state = checkpoint.get("early_stopping_state")
            if not isinstance(raw_stopper_state, dict):
                raise TypeError("Active early-stopping state must be a dictionary")
            stopper = ValidationLossEarlyStopping.from_state_dict(
                raw_stopper_state
            )
            history = _restore_history(checkpoint["history"])
            start_epoch = int(checkpoint["completed_epoch"]) + 1
            stage_complete = bool(checkpoint["stage_complete"])
            _restore_loader_random_state(training_loader, checkpoint)

        if stage_complete:
            stopper.restore(model)
            stage1_result = _stage_result_from_training_state(history, stopper)
        else:
            stage1_result = fit_cnn_stage(
                model,
                optimizer,
                training_loader,
                validation_loader,
                device,
                max_epochs=STAGE1_MAX_EPOCHS,
                set_training_mode=lambda: set_cnn_training_mode(
                    model,
                    SELECTED_BACKBONE,
                    stage=1,
                ),
                patience=EARLY_STOPPING_PATIENCE,
                stage=1,
                progress_callback=_progress_printer(seed),
                start_epoch=start_epoch,
                existing_history=history,
                early_stopping=stopper,
                checkpoint_callback=save_epoch_checkpoint,
            )

        prepare_stage2_model(model, SELECTED_BACKBONE)
        optimizer = build_stage2_optimizer(model)
        stopper = ValidationLossEarlyStopping(EARLY_STOPPING_PATIENCE)
        history = ()
        start_epoch = 1
        stage_complete = False
    else:
        if int(checkpoint["stage"]) != 2:
            raise ValueError("Active CNN checkpoint has an invalid stage")
        raw_stage1_result = checkpoint.get("stage1_result")
        stage1_result = _stage_result_from_record(raw_stage1_result)
        prepare_stage2_model(model, SELECTED_BACKBONE)
        raw_model_state = checkpoint.get("model_state")
        if not isinstance(raw_model_state, dict):
            raise TypeError("Active model state must be a dictionary")
        model.load_state_dict(raw_model_state)
        model.to(device)
        optimizer = build_stage2_optimizer(model)
        raw_optimizer_state = checkpoint.get("optimizer_state")
        if not isinstance(raw_optimizer_state, dict):
            raise TypeError("Active optimizer state must be a dictionary")
        optimizer.load_state_dict(raw_optimizer_state)
        raw_stopper_state = checkpoint.get("early_stopping_state")
        if not isinstance(raw_stopper_state, dict):
            raise TypeError("Active early-stopping state must be a dictionary")
        stopper = ValidationLossEarlyStopping.from_state_dict(raw_stopper_state)
        history = _restore_history(checkpoint["history"])
        start_epoch = int(checkpoint["completed_epoch"]) + 1
        stage_complete = bool(checkpoint["stage_complete"])
        _restore_loader_random_state(training_loader, checkpoint)

    if stage_complete:
        stopper.restore(model)
        stage2_result = _stage_result_from_training_state(history, stopper)
    else:
        stage2_result = fit_cnn_stage(
            model,
            optimizer,
            training_loader,
            validation_loader,
            device,
            max_epochs=STAGE2_MAX_EPOCHS,
            set_training_mode=lambda: set_cnn_training_mode(
                model,
                SELECTED_BACKBONE,
                stage=2,
            ),
            patience=EARLY_STOPPING_PATIENCE,
            stage=2,
            progress_callback=_progress_printer(seed),
            start_epoch=start_epoch,
            existing_history=history,
            early_stopping=stopper,
            checkpoint_callback=save_epoch_checkpoint,
        )
    if stage1_result is None:
        raise RuntimeError("Stage 1 did not produce a training result")
    elapsed_seconds = prior_elapsed_seconds + time.perf_counter() - session_started
    return model, stage1_result, stage2_result, elapsed_seconds


def run_stability_study(
    project_root: Path,
    config_path: Path,
    report_path: Path,
    *,
    resume: bool,
) -> dict[str, object]:
    """Run or resume the locked three-seed study, checkpointing after each seed."""
    resolved_root = project_root.resolve()
    resolved_config = config_path.resolve()
    resolved_report = report_path.resolve()
    if not resolved_report.is_relative_to(resolved_root):
        raise ValueError("CNN stability report must remain inside the project root")
    (
        config,
        manifest_path,
        manifest_metadata_path,
        rows,
        manifest_fingerprint,
        split_fingerprint,
        protocol,
        model_identity,
        data_identity,
    ) = _prepare_inputs(resolved_root, resolved_config)
    seeds = [int(seed) for seed in cast(Sequence[object], protocol["seeds"])]
    torch_directml = importlib.import_module("torch_directml")
    if torch_directml.device_count() < 1:
        raise RuntimeError("DirectML did not detect a GPU")
    device = torch_directml.device(0)
    environment = _environment(torch_directml)
    fresh_report = _initial_report(
        project_root=resolved_root,
        config_path=resolved_config,
        manifest_path=manifest_path,
        manifest_metadata_path=manifest_metadata_path,
        manifest_fingerprint=manifest_fingerprint,
        split_fingerprint=split_fingerprint,
        data_identity=data_identity,
        model_identity=model_identity,
        training_protocol=protocol,
        environment=environment,
    )

    if resume:
        if not resolved_report.is_file():
            raise FileNotFoundError("Cannot resume because the stability report is missing")
        decoded = json.loads(resolved_report.read_text(encoding="utf-8"))
        if not isinstance(decoded, dict):
            raise TypeError("CNN stability report must be a JSON object")
        report = decoded
        completed_runs = _validate_resume_report(
            report,
            fresh_report,
            resolved_report,
            seeds,
        )
        if report.get("status") == "complete":
            return report
        report["status"] = "running"
        report["last_error"] = None
        report["process_id"] = os.getpid()
        _pause_request_path(resolved_report).unlink(missing_ok=True)
    else:
        if resolved_report.exists():
            raise FileExistsError(
                "CNN stability report already exists; pass --resume to continue"
            )
        existing_checkpoints = [
            _checkpoint_path(resolved_report, seed)
            for seed in seeds
            if _checkpoint_path(resolved_report, seed).exists()
        ]
        if existing_checkpoints:
            raise FileExistsError(
                "CNN seed checkpoint already exists without a resumable report: "
                f"{existing_checkpoints[0]}"
            )
        existing_active_checkpoints = _active_checkpoint_paths(resolved_report)
        if existing_active_checkpoints:
            raise FileExistsError(
                "Active CNN checkpoint exists without a resumable report: "
                f"{existing_active_checkpoints[0]}"
            )
        if _pause_request_path(resolved_report).exists():
            raise FileExistsError("Stale CNN pause request exists without a report")
        report = fresh_report
        completed_runs = []
        _persist_report(resolved_report, report)

    image_config = cast(Mapping[str, object], config["image_preprocessing"])
    score_config = cast(
        Mapping[str, object],
        cast(Mapping[str, object], config["models"])["cnn"]["score"],
    )
    decision_boundary = float(score_config["decision_boundary"])
    batch_size = int(protocol["batch_size"])

    for seed in seeds[len(completed_runs) :]:
        recorded_active_seed = report.get("active_seed")
        if recorded_active_seed not in (None, seed):
            raise ValueError("Active CNN checkpoint seed does not match resume order")
        report["active_seed"] = seed
        report["status"] = "running"
        report["process_id"] = os.getpid()
        _persist_report(resolved_report, report)
        print(f"Starting EfficientNetB0 stability run for seed {seed}...", flush=True)
        try:
            _set_random_seed(seed)
            training_loader, validation_loader, loader_identity = (
                build_cnn_data_loaders(
                    rows,
                    resolved_root,
                    image_config,
                    SELECTED_BACKBONE,
                    batch_size=batch_size,
                    seed=seed,
                )
            )
            model = build_stage1_model(SELECTED_BACKBONE, pretrained=True)
            resume_checkpoint = _load_active_checkpoint(
                report,
                resolved_report,
                seed,
            )
            model, stage1_result, stage2_result, seed_duration = (
                _train_seed_resumable(
                    seed=seed,
                    model=model,
                    training_loader=training_loader,
                    validation_loader=validation_loader,
                    device=device,
                    report=report,
                    report_path=resolved_report,
                    resume_checkpoint=resume_checkpoint,
                )
            )
            metrics = evaluate_validation_metrics(
                model,
                validation_loader,
                device,
                decision_boundary=decision_boundary,
            )
            checkpoint_path = _checkpoint_path(resolved_report, seed)
            checkpoint_sha256 = _save_weights_atomic(
                model,
                checkpoint_path,
                replace_existing=resume,
            )
            run_record = {
                "seed": seed,
                "duration_seconds": seed_duration,
                "loader_identity": loader_identity,
                "stage1": _stage_record(stage1_result),
                "stage2": _stage_record(stage2_result),
                "validation_metrics": metrics,
                "decision_boundary": decision_boundary,
                "checkpoint_path": checkpoint_path.name,
                "checkpoint_sha256": checkpoint_sha256,
            }
            _publish_completed_seed(
                report=report,
                report_path=resolved_report,
                seed=seed,
                completed_runs=completed_runs,
                run_record=run_record,
            )
            completed_runs.append(run_record)
            print(f"Completed seed {seed}; checkpoint authenticated.", flush=True)
            pause_path = _pause_request_path(resolved_report)
            if pause_path.exists() and len(completed_runs) < len(seeds):
                pause_path.unlink()
                report["status"] = "paused"
                report["process_id"] = None
                report["paused_at_utc"] = datetime.now(UTC).isoformat()
                _persist_report(resolved_report, report)
                print(f"Paused after completed seed {seed}.", flush=True)
                return report
        except TrainingPaused as pause:
            print(str(pause), flush=True)
            return report
        except KeyboardInterrupt:
            report["status"] = "interrupted"
            report["process_id"] = None
            report["last_error"] = {
                "seed": seed,
                "type": "KeyboardInterrupt",
                "message": "Training was interrupted; resume from the last epoch checkpoint.",
            }
            _persist_report(resolved_report, report)
            raise
        except Exception as error:
            report["status"] = "failed"
            report["process_id"] = None
            report["last_error"] = {
                "seed": seed,
                "type": type(error).__name__,
                "message": str(error),
            }
            _persist_report(resolved_report, report)
            raise
        finally:
            gc.collect()

    report["status"] = "complete"
    report["active_seed"] = None
    report["last_error"] = None
    report["summary"] = summarize_seed_runs(completed_runs)
    report["completed_at_utc"] = datetime.now(UTC).isoformat()
    report["process_id"] = None
    _pause_request_path(resolved_report).unlink(missing_ok=True)
    _persist_report(resolved_report, report)
    return report


def read_stability_status(report_path: Path) -> dict[str, object]:
    """Return a compact read-only status without importing DirectML."""
    resolved_report = report_path.resolve()
    if not resolved_report.is_file():
        return {
            "status": "not_started",
            "report": str(resolved_report),
            "pause_requested": _pause_request_path(resolved_report).exists(),
        }
    decoded = json.loads(resolved_report.read_text(encoding="utf-8"))
    if not isinstance(decoded, dict):
        raise TypeError("CNN stability report must be a JSON object")
    runs = decoded.get("runs", [])
    if not isinstance(runs, list):
        raise TypeError("CNN stability report runs must be a list")
    return {
        "status": decoded.get("status"),
        "active_seed": decoded.get("active_seed"),
        "active_progress": decoded.get("active_progress"),
        "completed_seeds": [
            run.get("seed") for run in runs if isinstance(run, dict)
        ],
        "pause_requested": _pause_request_path(resolved_report).exists(),
        "started_at_utc": decoded.get("started_at_utc"),
        "updated_at_utc": decoded.get("updated_at_utc"),
        "completed_at_utc": decoded.get("completed_at_utc"),
        "last_error": decoded.get("last_error"),
        "report": str(resolved_report),
    }


def request_stability_pause(report_path: Path) -> dict[str, object]:
    """Request an epoch-boundary pause from a running stability process."""
    status = read_stability_status(report_path)
    current_status = status["status"]
    if current_status == "paused":
        return status
    if current_status != "running":
        raise RuntimeError(
            f"Cannot pause CNN stability training while status is {current_status!r}"
        )
    pause_path = _pause_request_path(report_path.resolve())
    pause_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with pause_path.open("x", encoding="utf-8") as pause_file:
            pause_file.write(
                json.dumps(
                    {
                        "requested_at_utc": datetime.now(UTC).isoformat(),
                        "requesting_process_id": os.getpid(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    except FileExistsError:
        pass
    status["pause_requested"] = True
    return status


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run or resume the locked EfficientNetB0 stability study.",
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight-only", action="store_true")
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--pause", action="store_true")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    config_path = (project_root / args.config).resolve()
    report_path = (project_root / args.output).resolve()
    if args.resume and (args.preflight_only or args.status or args.pause):
        parser.error("--resume cannot be combined with another execution mode")
    if args.status:
        print(json.dumps(read_stability_status(report_path), indent=2))
        return
    if args.pause:
        print(json.dumps(request_stability_pause(report_path), indent=2))
        return
    if args.preflight_only:
        print(json.dumps(run_preflight(project_root, config_path), indent=2))
        return
    result = run_stability_study(
        project_root,
        config_path,
        report_path,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "completed_seeds": [run["seed"] for run in result["runs"]],
                "report": str(report_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
