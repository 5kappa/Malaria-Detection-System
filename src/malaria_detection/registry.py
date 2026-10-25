"""Closed construction registry for the classical baseline pipelines."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

Config = Mapping[str, Any]
PipelineBuilder = Callable[[Config, str | None], Pipeline]


def _build_gaussian_naive_bayes(
    config: Config,
    svm_branch: str | None,
) -> Pipeline:
    """Build the fold-scaled Gaussian Naive Bayes estimator shell."""
    del config
    if svm_branch is not None:
        raise ValueError("svm_branch is only valid for the svm model key")

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", GaussianNB()),
        ]
    )


def _build_random_forest(config: Config, svm_branch: str | None) -> Pipeline:
    """Build the unscaled, reproducibly seeded Random Forest shell."""
    if svm_branch is not None:
        raise ValueError("svm_branch is only valid for the svm model key")

    model_config = config["models"]["random_forest"]
    return Pipeline(
        [
            (
                "classifier",
                RandomForestClassifier(
                    random_state=model_config["search"]["random_seed"],
                    n_jobs=config["training"]["n_jobs"],
                ),
            )
        ]
    )


def _build_svm(config: Config, svm_branch: str | None) -> Pipeline:
    """Build one configured, fold-scaled SVM branch."""
    branch_config = config["models"]["svm"]["search"]["parameter_space"]

    if svm_branch == "linear":
        classifier: ClassifierMixin = LinearSVC(
            **branch_config["linear"]["fixed_parameters"]
        )
    elif svm_branch == "rbf":
        classifier = SVC(**branch_config["rbf"]["fixed_parameters"])
    else:
        allowed = "linear, rbf"
        raise ValueError(f"Unknown SVM branch {svm_branch!r}; expected one of: {allowed}")

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


_CLASSICAL_PIPELINE_BUILDERS: Mapping[str, PipelineBuilder] = {
    "gaussian_naive_bayes": _build_gaussian_naive_bayes,
    "random_forest": _build_random_forest,
    "svm": _build_svm,
}

CLASSICAL_MODEL_KEYS = frozenset(_CLASSICAL_PIPELINE_BUILDERS)


def build_classical_pipeline(
    model_key: str,
    config: Config,
    *,
    svm_branch: str | None = None,
) -> Pipeline:
    """Return a fresh unfitted pipeline for one allowlisted classical model."""
    try:
        builder = _CLASSICAL_PIPELINE_BUILDERS[model_key]
    except KeyError as error:
        allowed = ", ".join(sorted(CLASSICAL_MODEL_KEYS))
        raise ValueError(
            f"Unknown classical model key {model_key!r}; expected one of: {allowed}"
        ) from error

    return builder(config, svm_branch)
