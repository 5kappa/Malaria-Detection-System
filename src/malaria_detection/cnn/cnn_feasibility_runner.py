"""Run the authenticated training-only CNN hardware feasibility check."""

import argparse
import gc
import hashlib
import hmac
import importlib
import json
import platform
import random
import statistics
import time
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from malaria_detection.classical.feature_extraction import (
    load_authenticated_manifest_rows,
)
from malaria_detection.cnn.cnn_feasibility import (
    APPROVED_BACKBONES,
    build_stage1_model,
    build_stage1_optimizer,
    build_stage2_optimizer,
    prepare_stage2_model,
    train_stage1_batch,
)
from malaria_detection.config import load_config
from malaria_detection.dataset.manifest import fingerprint_split_assignments
from malaria_detection.preprocessing import decode_image, preprocess_cnn_batch

REPORT_SCHEMA_VERSION = 2
TRAINING_PARTITION = "train"


def select_balanced_training_rows(
    manifest_rows: Sequence[Mapping[str, str]],
    batch_size: int,
    seed: int,
) -> list[Mapping[str, str]]:
    """Return one deterministic, balanced batch from training rows only."""
    if batch_size < 2 or batch_size % 2:
        raise ValueError("CNN feasibility batch size must be a positive even integer")

    rows_by_label: dict[int, list[Mapping[str, str]]] = {0: [], 1: []}
    for row in manifest_rows:
        if row["partition"] != TRAINING_PARTITION:
            continue
        label = int(row["label"])
        if label not in rows_by_label:
            raise ValueError(f"Unsupported manifest label: {label}")
        rows_by_label[label].append(row)

    rows_per_label = batch_size // 2
    if any(len(rows) < rows_per_label for rows in rows_by_label.values()):
        raise ValueError("Training partition cannot supply a balanced feasibility batch")

    generator = random.Random(seed)
    selected = [
        row
        for label in sorted(rows_by_label)
        for row in generator.sample(rows_by_label[label], rows_per_label)
    ]
    generator.shuffle(selected)
    return selected


def authenticate_manifest(
    manifest_path: Path,
    metadata_path: Path,
) -> tuple[list[dict[str, str]], str, str]:
    """Authenticate the complete manifest and its sealed split assignments."""
    manifest_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_manifest_fingerprint = manifest_metadata.get("manifest_fingerprint")
    expected_split_fingerprint = manifest_metadata.get("split_fingerprint")
    if not isinstance(expected_manifest_fingerprint, str) or not isinstance(
        expected_split_fingerprint,
        str,
    ):
        raise TypeError("Manifest metadata is missing trusted fingerprints")

    rows = load_authenticated_manifest_rows(
        manifest_path,
        expected_manifest_fingerprint,
    )
    declared_split_fingerprints = {row.get("split_fingerprint") for row in rows}
    if declared_split_fingerprints != {expected_split_fingerprint}:
        raise ValueError("Manifest rows disagree with the trusted split fingerprint")
    recomputed_split_fingerprint = fingerprint_split_assignments(
        {
            Path(row["relative_path"]): row["partition"]
            for row in rows
            if row["partition"] != "excluded"
        }
    )
    if not hmac.compare_digest(
        recomputed_split_fingerprint,
        expected_split_fingerprint,
    ):
        raise ValueError("Manifest split assignments do not match their fingerprint")
    return rows, expected_manifest_fingerprint, expected_split_fingerprint


def load_verified_training_batch(
    selected_rows: Sequence[Mapping[str, str]],
    project_root: Path,
    shared_config: Mapping[str, object],
    cnn_config: Mapping[str, object],
    backbone: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read, authenticate, and preprocess only the selected training images."""
    resolved_root = project_root.resolve()
    images = []
    labels: list[float] = []
    for row in selected_rows:
        if row["partition"] != TRAINING_PARTITION:
            raise ValueError("CNN feasibility input must come only from training rows")
        relative_path = Path(row["relative_path"])
        image_path = (resolved_root / relative_path).resolve()
        if not image_path.is_relative_to(resolved_root):
            raise ValueError(f"Manifest image path escapes the project root: {relative_path}")
        image_bytes = image_path.read_bytes()
        actual_sha256 = hashlib.sha256(image_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha256, row["sha256"]):
            raise ValueError(f"Training image checksum mismatch: {relative_path}")
        image = decode_image(image_bytes, shared_config)
        recorded_size = (int(row["width"]), int(row["height"]))
        if image.size != recorded_size:
            raise ValueError(f"Training image dimensions mismatch: {relative_path}")
        images.append(image)
        labels.append(float(row["label"]))

    batch = preprocess_cnn_batch(images, shared_config, cnn_config, backbone)
    targets = np.asarray(labels, dtype=np.float32).reshape(-1, 1)
    return torch.from_numpy(batch), torch.from_numpy(targets)


def _summarize_stage(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    warmup_batches: int,
    measured_batches: int,
    torch_directml: Any,
) -> dict[str, object]:
    timings: list[float] = []
    losses: list[float] = []
    memory_samples: list[float] = []
    for batch_index in range(warmup_batches + measured_batches):
        started = time.perf_counter()
        loss = train_stage1_batch(model, optimizer, inputs, targets)
        elapsed = time.perf_counter() - started
        memory_samples.append(
            sum(float(value) for value in torch_directml.gpu_memory(0, 1))
        )
        if batch_index >= warmup_batches:
            timings.append(elapsed)
            losses.append(loss)

    return {
        "warmup_batches": warmup_batches,
        "measured_batches": measured_batches,
        "seconds_per_batch": timings,
        "mean_seconds_per_batch": statistics.fmean(timings),
        "median_seconds_per_batch": statistics.median(timings),
        "losses": losses,
        "directml_allocation_samples_mb": memory_samples,
        "peak_directml_allocation_mb": max(memory_samples),
        "memory_measurement_note": (
            "Each value is sum(torch_directml.gpu_memory(device, 1)); calibration "
            "confirmed that summing 1 MiB tile occupancies yields the DirectML "
            "allocation estimate. This is not a system-wide VRAM peak."
        ),
    }


def benchmark_backbone(
    backbone: str,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    warmup_batches: int,
    measured_batches: int,
) -> dict[str, object]:
    """Benchmark both locked training stages for one backbone on DirectML."""
    torch_directml = importlib.import_module("torch_directml")
    if torch_directml.device_count() < 1:
        raise RuntimeError("DirectML did not detect a GPU")
    device = torch_directml.device(0)
    model = build_stage1_model(backbone, pretrained=True).to(device)
    device_inputs = inputs.to(device)
    device_targets = targets.to(device)

    stage1 = _summarize_stage(
        model,
        build_stage1_optimizer(model),
        device_inputs,
        device_targets,
        warmup_batches,
        measured_batches,
        torch_directml,
    )
    prepare_stage2_model(model, backbone)
    stage2 = _summarize_stage(
        model,
        build_stage2_optimizer(model),
        device_inputs,
        device_targets,
        warmup_batches,
        measured_batches,
        torch_directml,
    )
    return {
        "feasible": True,
        "batch_size": batch_size,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "stage1": stage1,
        "stage2": stage2,
    }


def run_feasibility_check(
    project_root: Path,
    config_path: Path,
    manifest_path: Path,
    manifest_metadata_path: Path,
    *,
    batch_size: int,
    warmup_batches: int,
    measured_batches: int,
    seed: int,
) -> dict[str, object]:
    """Run both approved backbones and return a reproducible evidence report."""
    if warmup_batches < 0 or measured_batches < 1:
        raise ValueError("Warmup must be nonnegative and measured batches positive")
    config = load_config(config_path)
    training_config = cast(Mapping[str, object], config["training"])
    feasibility_config = cast(
        Mapping[str, object],
        training_config["cnn_hardware_feasibility"],
    )
    requested_settings = {
        "batch_size": batch_size,
        "warmup_batches": warmup_batches,
        "measured_batches": measured_batches,
        "random_seed": seed,
    }
    configured_settings = {
        key: feasibility_config[key] for key in requested_settings
    }
    if requested_settings != configured_settings:
        raise ValueError(
            "CNN feasibility arguments must match the locked pipeline configuration"
        )
    rows, manifest_fingerprint, split_fingerprint = authenticate_manifest(
        manifest_path,
        manifest_metadata_path,
    )
    selected_rows = select_balanced_training_rows(rows, batch_size, seed)
    selected_ids = sorted(row["relative_path"] for row in selected_rows)
    selected_ids_fingerprint = hashlib.sha256(
        "\n".join(selected_ids).encode("utf-8")
    ).hexdigest()
    image_config = cast(Mapping[str, object], config["image_preprocessing"])
    shared_config = cast(Mapping[str, object], image_config["shared"])
    cnn_config = cast(Mapping[str, object], image_config["cnn"])
    torch_directml = importlib.import_module("torch_directml")

    results: dict[str, object] = {}
    for backbone in APPROVED_BACKBONES:
        print(f"Checking {backbone} at batch size {batch_size}...")
        try:
            inputs, targets = load_verified_training_batch(
                selected_rows,
                project_root,
                shared_config,
                cnn_config,
                backbone,
            )
            results[backbone] = benchmark_backbone(
                backbone,
                inputs,
                targets,
                batch_size,
                warmup_batches,
                measured_batches,
            )
            print(f"Completed {backbone}.")
        except Exception as error:  # noqa: BLE001 - failures are report evidence
            results[backbone] = {
                "feasible": False,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
            print(f"Failed {backbone}: {type(error).__name__}: {error}")
        finally:
            gc.collect()

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "purpose": "training_only_hardware_feasibility",
        "predictive_performance_used_for_selection": False,
        "partition": TRAINING_PARTITION,
        "validation_images_opened": 0,
        "test_images_opened": 0,
        "manifest_fingerprint": manifest_fingerprint,
        "split_fingerprint": split_fingerprint,
        "selected_training_ids_sha256": selected_ids_fingerprint,
        "configuration": {
            "batch_size": batch_size,
            "warmup_batches": warmup_batches,
            "measured_batches": measured_batches,
            "seed": seed,
            "input_shape": [batch_size, 3, 128, 128],
        },
        "environment": {
            "python": platform.python_version(),
            "torch": metadata.version("torch"),
            "torchvision": metadata.version("torchvision"),
            "torch_directml": metadata.version("torch-directml"),
            "directml_device_count": torch_directml.device_count(),
            "directml_device_name": torch_directml.device_name(0).rstrip("\x00"),
        },
        "backbones": results,
    }


def write_report(report: Mapping[str, object], output_path: Path) -> None:
    """Write new evidence without replacing an existing report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, sort_keys=True)
        report_file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the training-only CNN hardware feasibility check.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/interim/dataset_manifest.csv"),
    )
    parser.add_argument(
        "--manifest-metadata",
        type=Path,
        default=Path("data/interim/dataset_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/experiments/phase6_cnn_hardware_feasibility.json"),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--measured-batches", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    report = run_feasibility_check(
        project_root,
        (project_root / args.config).resolve(),
        (project_root / args.manifest).resolve(),
        (project_root / args.manifest_metadata).resolve(),
        batch_size=args.batch_size,
        warmup_batches=args.warmup_batches,
        measured_batches=args.measured_batches,
        seed=args.seed,
    )
    output_path = (project_root / args.output).resolve()
    write_report(report, output_path)
    print(f"Saved feasibility evidence to {output_path}")
    if not all(
        bool(result.get("feasible"))
        for result in cast(Mapping[str, Mapping[str, object]], report["backbones"]).values()
    ):
        raise SystemExit("One or more backbones failed; inspect the saved report.")


if __name__ == "__main__":
    main()
