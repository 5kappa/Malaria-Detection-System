"""Authenticated PyTorch datasets for CNN training and validation."""

import hashlib
import hmac
import random
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import cast

import torch
from torch.utils.data import DataLoader, Dataset

from malaria_detection.finalization.final_refit import (
    FINAL_REFIT_PARTITIONS,
    build_final_refit_plan,
)
from malaria_detection.preprocessing import (
    decode_image,
    preprocess_cnn_image,
    preprocess_cnn_training_image,
)

TRAINING_PARTITION = "train"
VALIDATION_PARTITION = "validation"
ALLOWED_LABELS = frozenset({0, 1})


def select_partition_rows(
    manifest_rows: Sequence[Mapping[str, str]],
    partition: str,
) -> list[Mapping[str, str]]:
    """Return rows for one permitted development partition."""
    if partition not in (TRAINING_PARTITION, VALIDATION_PARTITION):
        raise ValueError("CNN loaders may open only training or validation rows")
    selected = [row for row in manifest_rows if row["partition"] == partition]
    if not selected:
        raise ValueError(f"Dataset manifest has no {partition} rows")
    return selected


def fingerprint_manifest_ids(rows: Sequence[Mapping[str, str]]) -> str:
    """Fingerprint a row collection independently of its input order."""
    manifest_ids = sorted(row["relative_path"] for row in rows)
    return hashlib.sha256("\n".join(manifest_ids).encode("utf-8")).hexdigest()


def _resolve_image_path(project_root: Path, manifest_id: str) -> Path:
    posix_path = PurePosixPath(manifest_id)
    windows_path = PureWindowsPath(manifest_id)
    if (
        not manifest_id
        or manifest_id != posix_path.as_posix()
        or "\\" in manifest_id
        or ".." in posix_path.parts
        or posix_path.is_absolute()
        or windows_path.anchor
    ):
        raise ValueError("Manifest image paths must be canonical relative POSIX paths")
    resolved_root = project_root.resolve()
    image_path = (resolved_root / Path(*posix_path.parts)).resolve()
    if not image_path.is_relative_to(resolved_root):
        raise ValueError(f"Manifest image path escapes the project root: {manifest_id}")
    return image_path


class VerifiedCnnDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load, authenticate, and transform one fixed manifest partition."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, str]],
        project_root: Path,
        shared_config: Mapping[str, object],
        cnn_config: Mapping[str, object],
        backbone: str,
        *,
        training: bool,
        seed: int | None = None,
        allowed_partitions: frozenset[str] | None = None,
    ) -> None:
        default_partitions = frozenset(
            {TRAINING_PARTITION if training else VALIDATION_PARTITION}
        )
        expected_partitions = allowed_partitions or default_partitions
        if expected_partitions != default_partitions and not (
            training and expected_partitions == FINAL_REFIT_PARTITIONS
        ):
            raise ValueError("Unsupported CNN dataset partition scope")
        if not rows:
            raise ValueError("CNN dataset requires at least one manifest row")
        if any(row["partition"] not in expected_partitions for row in rows):
            expected_text = ", ".join(sorted(expected_partitions))
            raise ValueError(
                f"CNN dataset received a row outside {expected_text!r}"
            )
        if training and seed is None:
            raise ValueError("Training augmentation requires a random seed")

        self._rows = tuple(rows)
        self._project_root = project_root.resolve()
        self._shared_config = shared_config
        self._cnn_config = cnn_config
        self._backbone = backbone
        self._training = training
        self._random_generator = random.Random(seed)

    def __len__(self) -> int:
        return len(self._rows)

    def augmentation_random_state(self) -> tuple[object, ...]:
        """Return the training augmentation generator state for checkpointing."""
        if not self._training:
            raise RuntimeError("Validation datasets have no augmentation state")
        return self._random_generator.getstate()

    def restore_augmentation_random_state(
        self,
        state: tuple[object, ...],
    ) -> None:
        """Restore the training augmentation generator at an epoch boundary."""
        if not self._training:
            raise RuntimeError("Validation datasets have no augmentation state")
        self._random_generator.setstate(state)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self._rows[index]
        manifest_id = row["relative_path"]
        image_path = _resolve_image_path(self._project_root, manifest_id)
        image_bytes = image_path.read_bytes()
        actual_sha256 = hashlib.sha256(image_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha256, row["sha256"]):
            raise ValueError(f"CNN image checksum mismatch: {manifest_id}")

        image = decode_image(image_bytes, self._shared_config)
        recorded_size = (int(row["width"]), int(row["height"]))
        if image.size != recorded_size:
            raise ValueError(f"CNN image dimensions mismatch: {manifest_id}")

        label = int(row["label"])
        if label not in ALLOWED_LABELS:
            raise ValueError(f"Unsupported CNN manifest label: {label}")
        if self._training:
            array = preprocess_cnn_training_image(
                image,
                self._shared_config,
                self._cnn_config,
                self._backbone,
                self._random_generator,
            )
        else:
            array = preprocess_cnn_image(
                image,
                self._shared_config,
                self._cnn_config,
                self._backbone,
            )
        inputs = torch.from_numpy(array)
        target = torch.tensor([float(label)], dtype=torch.float32)
        return inputs, target


def build_cnn_data_loaders(
    manifest_rows: Sequence[Mapping[str, str]],
    project_root: Path,
    image_config: Mapping[str, object],
    backbone: str,
    *,
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, DataLoader, dict[str, object]]:
    """Build deterministic single-process loaders for one stability run."""
    if batch_size <= 0:
        raise ValueError("CNN batch size must be positive")
    training_rows = select_partition_rows(manifest_rows, TRAINING_PARTITION)
    validation_rows = select_partition_rows(manifest_rows, VALIDATION_PARTITION)
    shared_config = cast(Mapping[str, object], image_config["shared"])
    cnn_config = cast(Mapping[str, object], image_config["cnn"])
    training_dataset = VerifiedCnnDataset(
        training_rows,
        project_root,
        shared_config,
        cnn_config,
        backbone,
        training=True,
        seed=seed,
    )
    validation_dataset = VerifiedCnnDataset(
        validation_rows,
        project_root,
        shared_config,
        cnn_config,
        backbone,
        training=False,
    )
    shuffle_generator = torch.Generator().manual_seed(seed)
    training_loader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
        num_workers=0,
        drop_last=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    identity = {
        "training_record_count": len(training_rows),
        "validation_record_count": len(validation_rows),
        "training_ids_sha256": fingerprint_manifest_ids(training_rows),
        "validation_ids_sha256": fingerprint_manifest_ids(validation_rows),
        "num_workers": 0,
    }
    return training_loader, validation_loader, identity


def build_cnn_final_refit_loader(
    manifest_rows: Sequence[Mapping[str, str]],
    project_root: Path,
    image_config: Mapping[str, object],
    backbone: str,
    *,
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, dict[str, object]]:
    """Build the seeded train-plus-validation loader without test image access."""
    if batch_size <= 0:
        raise ValueError("CNN batch size must be positive")
    plan = build_final_refit_plan(manifest_rows)
    shared_config = cast(Mapping[str, object], image_config["shared"])
    cnn_config = cast(Mapping[str, object], image_config["cnn"])
    dataset = VerifiedCnnDataset(
        plan.fit_rows,
        project_root,
        shared_config,
        cnn_config,
        backbone,
        training=True,
        seed=seed,
        allowed_partitions=FINAL_REFIT_PARTITIONS,
    )
    shuffle_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
        num_workers=0,
        drop_last=False,
    )
    identity = {
        "training_record_count": plan.training_record_count,
        "validation_record_count": plan.validation_record_count,
        "fit_record_count": len(plan.fit_rows),
        "test_record_count": plan.test_record_count,
        "fit_ids_sha256": plan.fit_ids_sha256,
        "num_workers": 0,
    }
    return loader, identity
