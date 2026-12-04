"""Synthetic evidence checks; never use the repository's held-out partition."""

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest
from PIL import Image

from malaria_detection.dataset.manifest import (
    fingerprint_manifest,
    fingerprint_split_assignments,
)
from malaria_detection.finalization import final_evaluation as evaluation
from malaria_detection.finalization.final_refit import build_final_refit_plan


def _manifest(tmp_path: Path) -> tuple[dict, dict, list[dict]]:
    config = {
        "paths": {
            "manifest_path": "data/interim/manifest.csv",
            "raw_images_dir": "data/raw/cell_images",
        }
    }
    raw = tmp_path / config["paths"]["raw_images_dir"]
    raw.mkdir(parents=True)
    rows = []
    for index, partition in enumerate(
        ("train", "train", "validation", "validation", "test", "test")
    ):
        path = raw / f"{index}.png"
        Image.new("RGB", (16, 16), (index * 20, 34, 99)).save(path)
        rows.append(
            {
                "relative_path": path.relative_to(tmp_path).as_posix(),
                "label": str(index % 2),
                "canonical_patient_id": f"patient{index}",
                "leakage_group_id": f"group{index}",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "is_readable": "True",
                "width": "16",
                "height": "16",
                "partition": partition,
            }
        )
    manifest_fp = fingerprint_manifest(rows)
    split_fp = fingerprint_split_assignments(
        {Path(r["relative_path"]): r["partition"] for r in rows}
    )
    for row in rows:
        row.update(manifest_fingerprint=manifest_fp, split_fingerprint=split_fp)
    path = tmp_path / config["paths"]["manifest_path"]
    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(reversed(rows))
    plan = asdict(build_final_refit_plan(rows))
    del plan["fit_rows"]
    contract = {
        "manifest_fingerprint": manifest_fp,
        "split_fingerprint": split_fp,
        "final_refit_plan": plan,
    }
    return config, contract, rows


def test_authorized_membership_is_exact_and_sorted(tmp_path: Path) -> None:
    config, contract, rows = _manifest(tmp_path)
    test_rows = evaluation.load_test_rows(tmp_path, config, contract)
    assert [r["relative_path"] for r in test_rows] == [
        r["relative_path"] for r in rows[-2:]
    ]
    assert all(r["partition"] == "test" for r in test_rows)


@pytest.mark.parametrize("field", ["manifest_fingerprint", "split_fingerprint"])
def test_authorized_membership_rejects_different_dataset(
    tmp_path: Path,
    field: str,
) -> None:
    config, contract, _ = _manifest(tmp_path)
    contract[field] = "0" * 64
    with pytest.raises(ValueError):
        evaluation.load_test_rows(tmp_path, config, contract)


def test_authorized_membership_rejects_wrong_fit_counts(tmp_path: Path) -> None:
    config, contract, _ = _manifest(tmp_path)
    contract["final_refit_plan"]["test_record_count"] += 1
    with pytest.raises(ValueError, match="frozen refit plan"):
        evaluation.load_test_rows(tmp_path, config, contract)


def test_changed_image_fails_before_prediction(tmp_path: Path, monkeypatch) -> None:
    config, _, rows = _manifest(tmp_path)
    row = rows[-1]
    (tmp_path / row["relative_path"]).write_bytes(b"changed image")

    def forbidden(*_args):
        pytest.fail("Prediction must not run on changed bytes")

    monkeypatch.setattr(evaluation, "predict", forbidden)
    with pytest.raises(ValueError, match="image checksum mismatch"):
        evaluation.prediction_record(tmp_path, row, "cnn", object(), config)


def test_metrics_preserve_positive_class_and_native_score_ranking() -> None:
    records = [
        {
            "image_id": str(i),
            "true_label": label,
            "predicted_label": predicted,
            "model_score": score,
            "elapsed_seconds": 0.1,
        }
        for i, (label, predicted, score) in enumerate(
            [(0, 0, 0.1), (0, 1, 0.6), (1, 0, 0.4), (1, 1, 0.9)]
        )
    ]
    report = evaluation.summarize_predictions(records)
    assert report["metrics"]["recall"] == 0.5
    assert report["metrics"]["precision"] == 0.5
    assert report["metrics"]["specificity"] == 0.5
    assert report["metrics"]["f1"] == 0.5
    assert report["metrics"]["balanced_accuracy"] == 0.5
    assert report["metrics"]["roc_auc"] == 0.75
    assert report["confusion_matrix"]["false_negative"] == 1
    assert report["false_negative_ids"] == ["2"]
    assert report["false_positive_ids"] == ["1"]
    assert report["roc_curve"]["thresholds"][0] is None
    json.dumps(report, allow_nan=False)


def test_evidence_writer_refuses_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    evaluation.write_evidence(path, {"original": True})
    with pytest.raises(FileExistsError):
        evaluation.write_evidence(path, {"original": False})
    assert json.loads(path.read_text()) == {"original": True}


def test_latency_repetitions_only_use_generated_image(monkeypatch) -> None:
    import io

    calls = []

    def predict(_key, _model, image_bytes, _config):
        with Image.open(io.BytesIO(image_bytes)) as image:
            assert image.size == (128, 128)
            assert image.getpixel((0, 0)) == (127, 63, 191)
        calls.append(image_bytes)

    monkeypatch.setattr(evaluation, "predict", predict)
    result = evaluation.benchmark_synthetic(
        "cnn",
        object(),
        {"evaluation": {"latency_warmup_runs": 3, "latency_measurement_runs": 30}},
    )
    assert len(calls) == 33
    assert result["measurement_runs"] == 30
