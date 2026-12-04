"""Tests for authenticated CNN training and validation datasets."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from malaria_detection.cnn.cnn_data import (
    VerifiedCnnDataset,
    build_cnn_final_refit_loader,
    fingerprint_manifest_ids,
    select_partition_rows,
)
from malaria_detection.config import load_config


def _write_image(project_root: Path, relative_path: str) -> dict[str, str]:
    image_path = project_root / relative_path
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (12, 10), (220, 40, 80))
    image.save(image_path, format="PNG")
    return {
        "relative_path": relative_path,
        "partition": "train",
        "label": "1",
        "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "width": "12",
        "height": "10",
    }


def _write_partition_image(
    project_root: Path,
    relative_path: str,
    partition: str,
) -> dict[str, str]:
    row = _write_image(project_root, relative_path)
    row["partition"] = partition
    return row


def _image_config() -> tuple[dict, dict]:
    config = load_config(Path("configs/pipeline.json"))
    return config["image_preprocessing"]["shared"], config[
        "image_preprocessing"
    ]["cnn"]


def test_training_dataset_is_reproducible_for_the_same_seed(tmp_path: Path) -> None:
    row = _write_image(tmp_path, "data/raw/cell.png")
    shared_config, cnn_config = _image_config()
    first_dataset = VerifiedCnnDataset(
        [row],
        tmp_path,
        shared_config,
        cnn_config,
        "efficientnet_b0",
        training=True,
        seed=42,
    )
    second_dataset = VerifiedCnnDataset(
        [row],
        tmp_path,
        shared_config,
        cnn_config,
        "efficientnet_b0",
        training=True,
        seed=42,
    )

    first_inputs, first_target = first_dataset[0]
    second_inputs, second_target = second_dataset[0]

    assert first_inputs.shape == (3, 128, 128)
    assert np.array_equal(first_inputs.numpy(), second_inputs.numpy())
    assert first_target.tolist() == [1.0]
    assert first_target.equal(second_target)


def test_dataset_rejects_tampered_image_bytes(tmp_path: Path) -> None:
    row = _write_image(tmp_path, "data/raw/cell.png")
    shared_config, cnn_config = _image_config()
    dataset = VerifiedCnnDataset(
        [row],
        tmp_path,
        shared_config,
        cnn_config,
        "efficientnet_b0",
        training=True,
        seed=42,
    )
    (tmp_path / row["relative_path"]).write_bytes(b"tampered")

    with pytest.raises(ValueError, match="checksum mismatch"):
        dataset[0]


def test_partition_selection_never_accepts_test_as_a_loader_scope() -> None:
    rows = [
        {"relative_path": "train.png", "partition": "train"},
        {"relative_path": "validation.png", "partition": "validation"},
        {"relative_path": "test.png", "partition": "test"},
    ]

    assert select_partition_rows(rows, "train") == [rows[0]]
    assert select_partition_rows(rows, "validation") == [rows[1]]
    with pytest.raises(ValueError, match="only training or validation"):
        select_partition_rows(rows, "test")


def test_manifest_id_fingerprint_is_order_independent() -> None:
    rows = [
        {"relative_path": "b.png"},
        {"relative_path": "a.png"},
    ]

    assert fingerprint_manifest_ids(rows) == fingerprint_manifest_ids(rows[::-1])


def test_final_refit_loader_uses_train_and_validation_as_augmented_fit_rows(
    tmp_path: Path,
) -> None:
    rows = [
        _write_partition_image(tmp_path, "data/raw/train.png", "train"),
        _write_partition_image(
            tmp_path,
            "data/raw/validation.png",
            "validation",
        ),
        _write_partition_image(tmp_path, "data/raw/test.png", "test"),
    ]
    (tmp_path / "data/raw/test.png").unlink()
    config = load_config(Path("configs/pipeline.json"))

    loader, identity = build_cnn_final_refit_loader(
        rows,
        tmp_path,
        config["image_preprocessing"],
        "efficientnet_b0",
        batch_size=2,
        seed=42,
    )

    assert len(loader.dataset) == 2
    assert loader.dataset[0][0].shape == (3, 128, 128)
    assert loader.dataset[1][0].shape == (3, 128, 128)
    assert identity["training_record_count"] == 1
    assert identity["validation_record_count"] == 1
    assert identity["fit_record_count"] == 2
    assert identity["test_record_count"] == 1
