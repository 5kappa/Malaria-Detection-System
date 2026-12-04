"""Tests for authenticated Phase 10 CNN recovery checkpoints."""

import json
from pathlib import Path

import pytest
import torch

from malaria_detection.cnn.cnn_training import FinalRefitEpochRecord
from malaria_detection.finalization import final_refit_checkpoint as checkpoint_module
from malaria_detection.finalization.final_refit_checkpoint import (
    FinalRefitCheckpointIdentity,
    build_final_refit_checkpoint,
    complete_final_refit_progress,
    initialize_final_refit_progress,
    load_active_final_refit_checkpoint,
    load_final_refit_checkpoint,
    new_final_refit_progress,
    publish_final_refit_checkpoint,
    read_final_refit_progress,
    save_final_refit_checkpoint_atomic,
)


def _identity(*, fit_ids_sha256: str = "c" * 64) -> FinalRefitCheckpointIdentity:
    return FinalRefitCheckpointIdentity(
        manifest_fingerprint="a" * 64,
        split_fingerprint="b" * 64,
        fit_ids_sha256=fit_ids_sha256,
        config_sha256="f" * 64,
        source_code_fingerprint="1" * 64,
        transform_fingerprint="d" * 64,
        backbone="efficientnet_b0",
        random_seed=42,
        stage1_epochs=7,
        stage2_epochs=20,
    )


def _history(count: int) -> tuple[FinalRefitEpochRecord, ...]:
    return tuple(
        FinalRefitEpochRecord(
            epoch=epoch,
            training_loss=1.0 / epoch,
            duration_seconds=float(epoch),
        )
        for epoch in range(1, count + 1)
    )


def _checkpoint(identity: FinalRefitCheckpointIdentity) -> dict[str, object]:
    return build_final_refit_checkpoint(
        identity=identity,
        stage=1,
        stage_complete=False,
        model_state={"weight": torch.tensor([1.0])},
        optimizer_state={"step": torch.tensor(1)},
        history=_history(1),
        stage1_history=(),
        torch_random_state=torch.get_rng_state(),
        shuffle_generator_state=torch.Generator().manual_seed(42).get_state(),
        augmentation_random_state=(3, (1, 2, 3), None),
    )


def test_checkpoint_round_trip_authenticates_identity_and_checksum(
    tmp_path: Path,
) -> None:
    identity = _identity()
    path = tmp_path / "active.pt"
    sha256 = save_final_refit_checkpoint_atomic(_checkpoint(identity), path)

    restored = load_final_refit_checkpoint(
        path,
        expected_sha256=sha256,
        expected_identity=identity,
    )

    assert restored["completed_epoch"] == 1
    assert restored["identity"] == identity.as_record()


def test_checkpoint_rejects_changed_fit_identity(tmp_path: Path) -> None:
    original_identity = _identity()
    path = tmp_path / "active.pt"
    sha256 = save_final_refit_checkpoint_atomic(
        _checkpoint(original_identity),
        path,
    )

    with pytest.raises(ValueError, match="identity mismatch"):
        load_final_refit_checkpoint(
            path,
            expected_sha256=sha256,
            expected_identity=_identity(fit_ids_sha256="e" * 64),
        )


def test_checkpoint_rejects_changed_source_identity(tmp_path: Path) -> None:
    original_identity = _identity()
    path = tmp_path / "active.pt"
    sha256 = save_final_refit_checkpoint_atomic(
        _checkpoint(original_identity),
        path,
    )
    changed_identity = FinalRefitCheckpointIdentity(
        **{
            **original_identity.as_record(),
            "source_code_fingerprint": "2" * 64,
        }
    )

    with pytest.raises(ValueError, match="identity mismatch"):
        load_final_refit_checkpoint(
            path,
            expected_sha256=sha256,
            expected_identity=changed_identity,
        )


def test_checkpoint_rejects_checksum_mismatch(tmp_path: Path) -> None:
    identity = _identity()
    path = tmp_path / "active.pt"
    save_final_refit_checkpoint_atomic(_checkpoint(identity), path)

    with pytest.raises(ValueError, match="checksum mismatch"):
        load_final_refit_checkpoint(
            path,
            expected_sha256="0" * 64,
            expected_identity=identity,
        )


def test_stage2_checkpoint_requires_complete_stage1_history() -> None:
    with pytest.raises(ValueError, match="complete Stage-1 history"):
        build_final_refit_checkpoint(
            identity=_identity(),
            stage=2,
            stage_complete=False,
            model_state={},
            optimizer_state={},
            history=_history(1),
            stage1_history=_history(6),
            torch_random_state=torch.get_rng_state(),
            shuffle_generator_state=torch.Generator().get_state(),
            augmentation_random_state=(3, (1, 2, 3), None),
        )


def test_checkpoint_publication_commits_ledger_then_removes_previous(
    tmp_path: Path,
) -> None:
    identity = _identity()
    progress_path = tmp_path / "progress.json"
    progress = new_final_refit_progress(identity)
    first_checkpoint = _checkpoint(identity)
    progress = publish_final_refit_checkpoint(
        checkpoint=first_checkpoint,
        progress=progress,
        progress_path=progress_path,
        identity=identity,
    )
    first_path = tmp_path / str(progress["active_checkpoint_path"])
    assert first_path.is_file()

    second_checkpoint = build_final_refit_checkpoint(
        identity=identity,
        stage=1,
        stage_complete=False,
        model_state={"weight": torch.tensor([2.0])},
        optimizer_state={"step": torch.tensor(2)},
        history=_history(2),
        stage1_history=(),
        torch_random_state=torch.get_rng_state(),
        shuffle_generator_state=torch.Generator().manual_seed(42).get_state(),
        augmentation_random_state=(3, (4, 5, 6), None),
    )
    progress = publish_final_refit_checkpoint(
        checkpoint=second_checkpoint,
        progress=progress,
        progress_path=progress_path,
        identity=identity,
    )

    assert not first_path.exists()
    restored = load_active_final_refit_checkpoint(
        progress,
        progress_path,
        identity,
    )
    assert restored is not None
    assert restored["completed_epoch"] == 2


def test_failed_ledger_publish_preserves_previous_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = _identity()
    progress_path = tmp_path / "progress.json"
    progress = publish_final_refit_checkpoint(
        checkpoint=_checkpoint(identity),
        progress=new_final_refit_progress(identity),
        progress_path=progress_path,
        identity=identity,
    )
    previous_path = tmp_path / str(progress["active_checkpoint_path"])

    def fail_ledger_write(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated ledger publication failure")

    monkeypatch.setattr(checkpoint_module, "_write_json_atomic", fail_ledger_write)
    with pytest.raises(OSError, match="ledger publication failure"):
        publish_final_refit_checkpoint(
            checkpoint=build_final_refit_checkpoint(
                identity=identity,
                stage=1,
                stage_complete=False,
                model_state={},
                optimizer_state={},
                history=_history(2),
                stage1_history=(),
                torch_random_state=torch.get_rng_state(),
                shuffle_generator_state=torch.Generator().get_state(),
                augmentation_random_state=(3, (4, 5, 6), None),
            ),
            progress=progress,
            progress_path=progress_path,
            identity=identity,
        )

    assert previous_path.is_file()
    restored = load_active_final_refit_checkpoint(
        progress,
        progress_path,
        identity,
    )
    assert restored is not None
    assert restored["completed_epoch"] == 1


def test_completion_commits_ledger_before_removing_checkpoint(
    tmp_path: Path,
) -> None:
    identity = _identity()
    progress_path = tmp_path / "progress.json"
    progress = initialize_final_refit_progress(progress_path, identity)
    final_checkpoint = build_final_refit_checkpoint(
        identity=identity,
        stage=2,
        stage_complete=True,
        model_state={"weight": torch.tensor([1.0])},
        optimizer_state={"step": torch.tensor(20)},
        history=_history(20),
        stage1_history=_history(7),
        torch_random_state=torch.get_rng_state(),
        shuffle_generator_state=torch.Generator().get_state(),
        augmentation_random_state=(3, (1, 2, 3), None),
    )
    progress = publish_final_refit_checkpoint(
        checkpoint=final_checkpoint,
        progress=progress,
        progress_path=progress_path,
        identity=identity,
    )
    checkpoint_path = tmp_path / str(progress["active_checkpoint_path"])

    completed = complete_final_refit_progress(
        progress,
        progress_path,
        identity,
        final_artifact_sha256="a" * 64,
    )

    assert completed["status"] == "complete_pending_test"
    assert not checkpoint_path.exists()
    assert read_final_refit_progress(progress_path, identity) == completed


def test_completed_progress_allows_only_historical_source_drift(
    tmp_path: Path,
) -> None:
    original_identity = _identity()
    progress = new_final_refit_progress(original_identity)
    progress.update(
        {
            "status": "complete_pending_test",
            "final_cnn_artifact_sha256": "a" * 64,
        }
    )
    progress_path = tmp_path / "progress.json"
    progress_path.write_text(json.dumps(progress), encoding="utf-8")
    changed_source_identity = FinalRefitCheckpointIdentity(
        **{
            **original_identity.as_record(),
            "source_code_fingerprint": "2" * 64,
        }
    )

    restored = read_final_refit_progress(
        progress_path,
        changed_source_identity,
        allow_completed_source_drift=True,
    )

    assert restored == progress
    with pytest.raises(ValueError, match="identity mismatch"):
        read_final_refit_progress(
            progress_path,
            _identity(fit_ids_sha256="e" * 64),
            allow_completed_source_drift=True,
        )


def test_unfinished_progress_still_rejects_source_drift(tmp_path: Path) -> None:
    original_identity = _identity()
    progress_path = tmp_path / "progress.json"
    progress_path.write_text(
        json.dumps(new_final_refit_progress(original_identity)),
        encoding="utf-8",
    )
    changed_source_identity = FinalRefitCheckpointIdentity(
        **{
            **original_identity.as_record(),
            "source_code_fingerprint": "2" * 64,
        }
    )

    with pytest.raises(ValueError, match="identity mismatch"):
        read_final_refit_progress(
            progress_path,
            changed_source_identity,
            allow_completed_source_drift=True,
        )


def test_initialize_progress_refuses_untracked_checkpoint(tmp_path: Path) -> None:
    progress_path = tmp_path / "progress.json"
    orphan = tmp_path / "progress_active_stage_1_epoch_2.pt"
    orphan.write_bytes(b"do not silently adopt")

    with pytest.raises(FileExistsError, match="Untracked"):
        initialize_final_refit_progress(progress_path, _identity())
