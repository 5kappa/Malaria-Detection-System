"""Tests for test-sealed final-refit row planning."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from malaria_detection.classical.classical_search import SearchCandidate
from malaria_detection.config import load_config
from malaria_detection.finalization.final_refit import (
    ClassicalFinalRefitData,
    build_final_refit_plan,
    fit_frozen_classical_candidates,
    select_classical_final_refit_data,
    validate_final_refit_fit_rows,
)


def _row(manifest_id: str, partition: str) -> dict[str, object]:
    return {"relative_path": manifest_id, "partition": partition}


def test_build_final_refit_plan_selects_train_plus_validation_in_manifest_order(
) -> None:
    rows = [
        _row("train-b.png", "train"),
        _row("test.png", "test"),
        _row("validation.png", "validation"),
        _row("excluded.png", "excluded"),
        _row("train-a.png", "train"),
    ]

    plan = build_final_refit_plan(rows)

    assert [row["relative_path"] for row in plan.fit_rows] == [
        "train-b.png",
        "validation.png",
        "train-a.png",
    ]
    assert plan.training_record_count == 2
    assert plan.validation_record_count == 1
    assert plan.test_record_count == 1
    assert plan.excluded_record_count == 1
    assert plan.fit_ids_sha256 == hashlib.sha256(
        b"train-a.png\ntrain-b.png\nvalidation.png"
    ).hexdigest()


@pytest.mark.parametrize("partition", ["test", "excluded", "unknown"])
def test_validate_final_refit_fit_rows_rejects_non_development_partition(
    partition: str,
) -> None:
    rows = [
        _row("train.png", "train"),
        _row("validation.png", "validation"),
        _row("unexpected.png", partition),
    ]

    with pytest.raises(ValueError, match="only train and validation"):
        validate_final_refit_fit_rows(rows)


@pytest.mark.parametrize("missing_partition", ["train", "validation", "test"])
def test_build_final_refit_plan_requires_every_active_partition(
    missing_partition: str,
) -> None:
    rows = [
        _row(f"{partition}.png", partition)
        for partition in ("train", "validation", "test")
        if partition != missing_partition
    ]

    with pytest.raises(ValueError, match=f"requires {missing_partition} rows"):
        build_final_refit_plan(rows)


def test_build_final_refit_plan_rejects_duplicate_manifest_ids() -> None:
    rows = [
        _row("duplicate.png", "train"),
        _row("duplicate.png", "validation"),
        _row("test.png", "test"),
    ]

    with pytest.raises(ValueError, match="duplicate ID"):
        build_final_refit_plan(rows)


def test_select_classical_final_refit_data_preserves_planned_order() -> None:
    plan = build_final_refit_plan(
        [
            _row("train.png", "train"),
            _row("test.png", "test"),
            _row("validation.png", "validation"),
        ]
    )
    feature_cache = SimpleNamespace(
        features=np.asarray([[9.0], [2.0], [1.0]]),
        labels=np.asarray([1, 1, 0]),
        manifest_ids=("test.png", "validation.png", "train.png"),
    )

    selected = select_classical_final_refit_data(plan, feature_cache)

    assert selected.manifest_ids == ("train.png", "validation.png")
    assert selected.features.tolist() == [[1.0], [2.0]]
    assert selected.labels.tolist() == [0, 1]
    assert selected.features.flags.c_contiguous
    assert selected.labels.flags.c_contiguous
    assert selected.fit_ids_sha256 == plan.fit_ids_sha256


def test_select_classical_final_refit_data_rejects_missing_cache_row() -> None:
    plan = build_final_refit_plan(
        [
            _row("train.png", "train"),
            _row("validation.png", "validation"),
            _row("test.png", "test"),
        ]
    )
    feature_cache = SimpleNamespace(
        features=np.asarray([[1.0], [9.0]]),
        labels=np.asarray([0, 1]),
        manifest_ids=("train.png", "test.png"),
    )

    with pytest.raises(ValueError, match="missing final-refit manifest IDs"):
        select_classical_final_refit_data(plan, feature_cache)


class _FakePipeline:
    def __init__(self, model_key: str) -> None:
        self.model_key = model_key
        self.parameters: dict[str, object] = {}
        self.fit_features: np.ndarray | None = None
        self.fit_labels: np.ndarray | None = None

    def set_params(self, **parameters: object) -> "_FakePipeline":
        self.parameters = parameters
        return self

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "_FakePipeline":
        self.fit_features = features.copy()
        self.fit_labels = labels.copy()
        return self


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
            {"n_estimators": 200},
        ),
        SearchCandidate("svm-rbf-12", "svm", "rbf", {"C": 10, "gamma": 0.01}),
    )


def test_fit_frozen_classical_candidates_builds_fresh_train_plus_validation_pipelines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[_FakePipeline] = []

    def build(model_key: str, *_args: object, **_kwargs: object) -> _FakePipeline:
        pipeline = _FakePipeline(model_key)
        built.append(pipeline)
        return pipeline

    monkeypatch.setattr(
        "malaria_detection.finalization.final_refit.build_classical_pipeline",
        build,
    )
    data = ClassicalFinalRefitData(
        features=np.asarray([[0.0], [1.0], [2.0], [3.0]]),
        labels=np.asarray([0, 1, 0, 1]),
        manifest_ids=("train-a", "train-b", "validation-a", "validation-b"),
        fit_ids_sha256="a" * 64,
    )
    config = load_config("configs/pipeline.json")

    results = fit_frozen_classical_candidates(data, _frozen_candidates(), config)

    assert [result.candidate_id for result in results] == [
        "gaussian_naive_bayes-06",
        "random_forest-22",
        "svm-rbf-12",
    ]
    assert len({id(pipeline) for pipeline in built}) == 3
    for pipeline in built:
        assert pipeline.fit_features is not None
        assert pipeline.fit_features.tolist() == data.features.tolist()
        assert pipeline.fit_labels is not None
        assert pipeline.fit_labels.tolist() == data.labels.tolist()
    assert built[0].parameters == {"classifier__var_smoothing": 1e-7}
    assert built[2].parameters == {"classifier__C": 10, "classifier__gamma": 0.01}


def test_fit_frozen_classical_candidates_rejects_candidate_drift_before_building(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "malaria_detection.finalization.final_refit.build_classical_pipeline",
        lambda *_args, **_kwargs: pytest.fail("pipeline must not be built"),
    )
    candidates = list(_frozen_candidates())
    candidates[2] = SearchCandidate(
        "svm-rbf-16",
        "svm",
        "rbf",
        {"C": 100, "gamma": 0.01},
    )
    data = ClassicalFinalRefitData(
        features=np.asarray([[0.0], [1.0]]),
        labels=np.asarray([0, 1]),
        manifest_ids=("train", "validation"),
        fit_ids_sha256="a" * 64,
    )

    with pytest.raises(ValueError, match="svm-rbf-12"):
        fit_frozen_classical_candidates(
            data,
            candidates,
            load_config("configs/pipeline.json"),
        )
