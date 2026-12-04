from pathlib import Path

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from malaria_detection.classical.registry import (
    CLASSICAL_MODEL_KEYS,
    build_classical_pipeline,
)
from malaria_detection.config import load_config


@pytest.fixture
def pipeline_config() -> dict:
    return load_config(Path("configs/pipeline.json"))


def test_classical_registry_has_exact_model_keys() -> None:
    assert CLASSICAL_MODEL_KEYS == frozenset(
        {
            "gaussian_naive_bayes",
            "random_forest",
            "svm",
        }
    )


@pytest.mark.parametrize(
    ("model_key", "svm_branch", "expected_step_types"),
    [
        (
            "gaussian_naive_bayes",
            None,
            (StandardScaler, GaussianNB),
        ),
        (
            "random_forest",
            None,
            (RandomForestClassifier,),
        ),
        (
            "svm",
            "linear",
            (StandardScaler, LinearSVC),
        ),
        (
            "svm",
            "rbf",
            (StandardScaler, SVC),
        ),
    ],
)
def test_classical_pipeline_structure_matches_model_policy(
    model_key: str,
    svm_branch: str | None,
    expected_step_types: tuple[type, ...],
    pipeline_config: dict,
) -> None:
    pipeline = build_classical_pipeline(
        model_key,
        pipeline_config,
        svm_branch=svm_branch,
    )

    assert tuple(type(step) for step in pipeline) == expected_step_types
    assert "pca" not in pipeline.named_steps


def test_random_forest_routes_reproducibility_config(
    pipeline_config: dict,
) -> None:
    pipeline = build_classical_pipeline("random_forest", pipeline_config)
    classifier = pipeline.named_steps["classifier"]

    assert classifier.random_state == pipeline_config["models"]["random_forest"][
        "search"
    ]["random_seed"]
    assert classifier.n_jobs == pipeline_config["training"]["n_jobs"]


@pytest.mark.parametrize(
    ("svm_branch", "config_branch"),
    [
        ("linear", "linear"),
        ("rbf", "rbf"),
    ],
)
def test_svm_routes_fixed_branch_parameters(
    svm_branch: str,
    config_branch: str,
    pipeline_config: dict,
) -> None:
    pipeline = build_classical_pipeline(
        "svm",
        pipeline_config,
        svm_branch=svm_branch,
    )
    classifier_parameters = pipeline.named_steps["classifier"].get_params()
    fixed_parameters = pipeline_config["models"]["svm"]["search"][
        "parameter_space"
    ][config_branch]["fixed_parameters"]

    assert {
        name: classifier_parameters[name] for name in fixed_parameters
    } == fixed_parameters


@pytest.mark.parametrize(
    ("model_key", "svm_branch"),
    [
        ("gaussian_naive_bayes", None),
        ("random_forest", None),
        ("svm", "linear"),
        ("svm", "rbf"),
    ],
)
def test_classical_pipeline_factory_returns_fresh_estimators(
    model_key: str,
    svm_branch: str | None,
    pipeline_config: dict,
) -> None:
    first = build_classical_pipeline(
        model_key,
        pipeline_config,
        svm_branch=svm_branch,
    )
    second = build_classical_pipeline(
        model_key,
        pipeline_config,
        svm_branch=svm_branch,
    )

    assert first is not second
    for step_name in first.named_steps:
        assert first.named_steps[step_name] is not second.named_steps[step_name]


def test_classical_pipeline_factory_rejects_unknown_model_key(
    pipeline_config: dict,
) -> None:
    with pytest.raises(ValueError, match="Unknown classical model key"):
        build_classical_pipeline("cnn", pipeline_config)


@pytest.mark.parametrize("unknown_branch", [None, "polynomial", "RBF"])
def test_svm_pipeline_factory_rejects_unknown_branch(
    unknown_branch: str | None,
    pipeline_config: dict,
) -> None:
    with pytest.raises(ValueError, match="Unknown SVM branch"):
        build_classical_pipeline(
            "svm",
            pipeline_config,
            svm_branch=unknown_branch,
        )


@pytest.mark.parametrize("model_key", ["gaussian_naive_bayes", "random_forest"])
def test_non_svm_pipeline_factory_rejects_svm_branch(
    model_key: str,
    pipeline_config: dict,
) -> None:
    with pytest.raises(ValueError, match="only valid for the svm"):
        build_classical_pipeline(
            model_key,
            pipeline_config,
            svm_branch="linear",
        )
