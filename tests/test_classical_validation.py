from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import malaria_detection.classical.classical_validation as validation_module
from malaria_detection.classical.classical_search import (
    SearchCandidate,
    load_classical_search_evidence,
)
from malaria_detection.classical.classical_validation import (
    _write_frozen_report_pair,
    classify_prediction_behavior,
    evaluate_frozen_classical_baselines,
    load_frozen_classical_candidates,
)
from malaria_detection.classical.feature_cache import FeatureCache
from malaria_detection.config import load_config

EVIDENCE_DIR = Path("reports/experiments")
SEARCH_PATH = EVIDENCE_DIR / "phase5_classical_search_results.json"
SEARCH_CHECKSUM_PATH = EVIDENCE_DIR / "phase5_classical_search_results.sha256"
SELECTION_PATH = EVIDENCE_DIR / "phase5_classical_selection.json"
SELECTION_CHECKSUM_PATH = EVIDENCE_DIR / "phase5_classical_selection.sha256"


def _frozen_candidates() -> tuple[SearchCandidate, ...]:
    return (
        SearchCandidate(
            "gaussian_naive_bayes-06",
            "gaussian_naive_bayes",
            None,
            {"var_smoothing": 1e-7},
        ),
        SearchCandidate(
            "random_forest-22",
            "random_forest",
            None,
            {
                "class_weight": None,
                "max_depth": 30,
                "max_features": None,
                "min_samples_leaf": 2,
                "min_samples_split": 5,
                "n_estimators": 200,
            },
        ),
        SearchCandidate(
            "svm-rbf-12",
            "svm",
            "rbf",
            {"C": 10, "gamma": 0.01},
        ),
    )


def test_evaluate_frozen_baselines_never_passes_test_rows_to_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config("configs/pipeline.json")
    labels = np.asarray([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    features = np.column_stack((np.arange(12, dtype=np.float64), labels))
    manifest_ids = tuple(f"row-{index}.png" for index in range(12))
    cache = FeatureCache(features, labels, manifest_ids, {})
    rows = [
        {
            "relative_path": record_id,
            "partition": (
                "train" if index < 6 else "validation" if index < 10 else "test"
            ),
        }
        for index, record_id in enumerate(manifest_ids)
    ]
    observed: list[tuple[str, tuple[int, ...]]] = []

    class FakePipeline:
        def __init__(self) -> None:
            self.named_steps = {
                "classifier": SimpleNamespace(classes_=np.asarray([0, 1]))
            }

        def set_params(self, **parameters: object) -> FakePipeline:
            assert parameters
            return self

        def fit(self, fit_features: np.ndarray, fit_labels: np.ndarray) -> FakePipeline:
            del fit_labels
            observed.append(("fit", tuple(fit_features[:, 0].astype(int))))
            return self

        def predict(self, score_features: np.ndarray) -> np.ndarray:
            observed.append(("predict", tuple(score_features[:, 0].astype(int))))
            return score_features[:, 1].astype(np.int64)

        def predict_proba(self, score_features: np.ndarray) -> np.ndarray:
            observed.append(("score", tuple(score_features[:, 0].astype(int))))
            positive = score_features[:, 1].astype(np.float64)
            return np.column_stack((1.0 - positive, positive))

    monkeypatch.setattr(
        validation_module,
        "build_classical_pipeline",
        lambda *args, **kwargs: FakePipeline(),
    )

    reports, counts = evaluate_frozen_classical_baselines(
        cache,
        rows,
        _frozen_candidates(),
        config,
    )

    assert counts == {"train": 6, "validation": 4, "test": 2}
    assert len(reports) == 3
    assert all(report["test_rows_fit"] == 0 for report in reports)
    assert all(report["test_rows_scored"] == 0 for report in reports)
    assert [indices for action, indices in observed if action == "fit"] == [
        (0, 1, 2, 3, 4, 5)
    ] * 3
    assert all(
        indices == (6, 7, 8, 9)
        for action, indices in observed
        if action in {"predict", "score"}
    )
    assert all(10 not in indices and 11 not in indices for _, indices in observed)


@pytest.mark.parametrize(
    ("predictions", "specificity", "expected_status"),
    [
        ([1, 1, 1, 1], 0.0, "degenerate"),
        ([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], 0.05, "severely_positive_biased"),
        ([1, 1, 0, 0], 0.5, "not_flagged"),
    ],
)
def test_classify_prediction_behavior_applies_predeclared_report_only_rule(
    predictions: list[int],
    specificity: float,
    expected_status: str,
) -> None:
    policy = load_config("configs/pipeline.json")["evaluation"][
        "classical_validation"
    ]["degeneracy_policy"]

    result = classify_prediction_behavior(
        np.asarray(predictions),
        specificity,
        policy,
    )

    assert result["status"] == expected_status
    assert result["selection_effect"] == "report_only_no_reselection"


def test_reviewed_selection_evidence_authenticates_frozen_candidates() -> None:
    config = load_config("configs/pipeline.json")
    search_results = load_classical_search_evidence(
        SEARCH_PATH,
        SEARCH_CHECKSUM_PATH,
        config,
    )

    frozen = load_frozen_classical_candidates(
        SELECTION_PATH,
        SELECTION_CHECKSUM_PATH,
        search_results,
        config,
    )

    assert frozen == _frozen_candidates()


def test_selection_loader_rejects_rehashed_candidate_identity_change(
    tmp_path: Path,
) -> None:
    for name in (
        "phase5_classical_search_results.json",
        "phase5_classical_search_results.sha256",
        "phase5_gnb_selection_benchmark.json",
        "phase5_gnb_selection_benchmark.sha256",
        "phase5_svm_selection.json",
        "phase5_svm_selection.sha256",
    ):
        shutil.copyfile(EVIDENCE_DIR / name, tmp_path / name)
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    selection["selected_candidates"]["svm"]["candidate_id"] = "svm-rbf-16"
    tampered_path = tmp_path / SELECTION_PATH.name
    tampered_path.write_text(json.dumps(selection), encoding="utf-8")
    digest = hashlib.sha256(tampered_path.read_bytes()).hexdigest()
    checksum_path = tmp_path / SELECTION_CHECKSUM_PATH.name
    checksum_path.write_text(f"{digest}  {tampered_path.name}\n", encoding="utf-8")
    config = load_config("configs/pipeline.json")
    search_results = load_classical_search_evidence(
        tmp_path / SEARCH_PATH.name,
        tmp_path / SEARCH_CHECKSUM_PATH.name,
        config,
    )

    with pytest.raises(ValueError, match="candidate parameters|mean_recall"):
        load_frozen_classical_candidates(
            tampered_path,
            checksum_path,
            search_results,
            config,
        )


def test_frozen_report_writer_refuses_to_overwrite_existing_pair(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "validation.json"
    checksum_path = tmp_path / "validation.sha256"
    _write_frozen_report_pair(report_path, checksum_path, {"status": "completed"})

    with pytest.raises(FileExistsError, match="already exist"):
        _write_frozen_report_pair(report_path, checksum_path, {"status": "changed"})


def test_validation_cli_exposes_interrupted_attempt_disclosure() -> None:
    source = Path(validation_module.__file__).read_text(encoding="utf-8")

    assert "--prior-interrupted-attempt" in source
    assert "interrupted_unreported_validation_attempt" in source
    assert "model_completion\": \"unknown" in source
