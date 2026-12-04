"""Framework-independent single-image inference adapters."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.pipeline import Pipeline
from torch import nn

from malaria_detection.classical.features import extract_classical_features
from malaria_detection.preprocessing import (
    ImageInput,
    preprocess_classical_image,
    preprocess_cnn_image,
)

CLASSICAL_MODEL_KEYS = frozenset({"gaussian_naive_bayes", "random_forest", "svm"})


@dataclass(frozen=True)
class InferenceResult:
    """One normalized prediction while preserving native score semantics."""

    model_key: str
    predicted_class: str
    predicted_label: int
    model_score: float
    score_type: str
    decision_boundary: float | None
    calibrated: bool
    elapsed_seconds: float


def _single_value(values: object, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.size != 1:
        raise ValueError(f"Single-image {name} must contain exactly one value")
    return array.reshape(-1)


def _positive_probability(pipeline: Pipeline, features: np.ndarray) -> float:
    probabilities = np.asarray(pipeline.predict_proba(features), dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != 1:
        raise ValueError("Single-image class probabilities must have one row")
    classes = np.asarray(pipeline.classes_)
    positive_columns = np.flatnonzero(classes == 1)
    if positive_columns.size != 1:
        raise ValueError("Classical pipeline must expose exactly one positive class")
    positive_column = int(positive_columns[0])
    if positive_column >= probabilities.shape[1]:
        raise ValueError("Class probabilities do not align with pipeline classes")
    return float(probabilities[0, positive_column])


def predict_classical_image(
    model_key: str,
    pipeline: Pipeline,
    image_input: ImageInput,
    config: Mapping[str, Any],
) -> InferenceResult:
    """Predict one image through its canonical classical representation."""
    if model_key not in CLASSICAL_MODEL_KEYS:
        allowed = ", ".join(sorted(CLASSICAL_MODEL_KEYS))
        raise ValueError(
            f"Unknown classical inference model key {model_key!r}; "
            f"expected one of: {allowed}"
        )

    started = time.perf_counter()
    classical_image = preprocess_classical_image(
        image_input,
        config["image_preprocessing"]["shared"],
        config["image_preprocessing"]["classical"],
    )
    feature_vector = extract_classical_features(
        classical_image,
        config["image_preprocessing"]["classical"],
        config["features"],
    )
    features = feature_vector.reshape(1, -1)

    prediction = _single_value(pipeline.predict(features), "prediction")
    predicted_label = int(prediction[0])
    if predicted_label not in (0, 1):
        raise ValueError("Classical prediction label must be 0 or 1")

    score_config = config["models"][model_key]["score"]
    if model_key in {"gaussian_naive_bayes", "random_forest"}:
        model_score = _positive_probability(pipeline, features)
    else:
        decision_values = _single_value(
            pipeline.decision_function(features),
            "decision score",
        )
        model_score = float(decision_values[0])

    if not np.isfinite(model_score):
        raise ValueError("Classical model score must be finite")

    class_by_label = {
        int(label): class_name
        for class_name, label in config["data"]["class_mapping"].items()
    }
    elapsed_seconds = time.perf_counter() - started
    return InferenceResult(
        model_key=model_key,
        predicted_class=class_by_label[predicted_label],
        predicted_label=predicted_label,
        model_score=model_score,
        score_type=str(score_config["type"]),
        decision_boundary=score_config["decision_boundary"],
        calibrated=bool(score_config["calibrated"]),
        elapsed_seconds=elapsed_seconds,
    )


def predict_cnn_image(
    model: nn.Module,
    image_input: ImageInput,
    config: Mapping[str, Any],
) -> InferenceResult:
    """Predict one image with the canonical deterministic CNN transform."""
    started = time.perf_counter()
    model_config = config["models"]["cnn"]
    cnn_config = config["image_preprocessing"]["cnn"]
    backbone = str(model_config["backbone"])
    cnn_image = preprocess_cnn_image(
        image_input,
        config["image_preprocessing"]["shared"],
        cnn_config,
        backbone,
    )

    expected_shape = (3, int(cnn_config["height"]), int(cnn_config["width"]))
    if cnn_image.shape != expected_shape or cnn_image.dtype != np.float32:
        raise ValueError(
            "CNN preprocessing must return a float32 CHW image with shape "
            f"{expected_shape}"
        )
    if not np.isfinite(cnn_image).all():
        raise ValueError("CNN preprocessing output must be finite")

    inputs = torch.from_numpy(cnn_image).unsqueeze(0)
    model.eval()
    with torch.inference_mode():
        logits = model(inputs)
    if logits.shape != (1, 1):
        raise ValueError("Single-image CNN output must have shape (1, 1)")
    if not torch.isfinite(logits).all().item():
        raise ValueError("CNN logit must be finite")

    model_score = float(torch.sigmoid(logits)[0, 0].item())
    score_config = model_config["score"]
    decision_boundary = float(score_config["decision_boundary"])
    predicted_label = int(model_score >= decision_boundary)
    class_by_label = {
        int(label): class_name
        for class_name, label in config["data"]["class_mapping"].items()
    }
    elapsed_seconds = time.perf_counter() - started
    return InferenceResult(
        model_key="cnn",
        predicted_class=class_by_label[predicted_label],
        predicted_label=predicted_label,
        model_score=model_score,
        score_type=str(score_config["type"]),
        decision_boundary=decision_boundary,
        calibrated=bool(score_config["calibrated"]),
        elapsed_seconds=elapsed_seconds,
    )
