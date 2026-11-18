from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from malaria_detection import inference
from malaria_detection.config import load_config
from malaria_detection.inference import predict_classical_image, predict_cnn_image


class FakeClassicalPipeline:
    def __init__(
        self,
        *,
        predicted_label: int,
        probabilities: list[list[float]] | None = None,
        decision_margin: float | None = None,
    ) -> None:
        self.predicted_label = predicted_label
        self.probabilities = probabilities
        self.decision_margin = decision_margin
        self.classes_ = np.asarray([0, 1])
        self.received_features: list[np.ndarray] = []

    def predict(self, features: np.ndarray) -> np.ndarray:
        self.received_features.append(features.copy())
        return np.asarray([self.predicted_label])

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        self.received_features.append(features.copy())
        return np.asarray(self.probabilities, dtype=np.float64)

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        self.received_features.append(features.copy())
        return np.asarray([self.decision_margin], dtype=np.float64)


class FixedLogitModel(nn.Module):
    def __init__(self, output: torch.Tensor) -> None:
        super().__init__()
        self.output = output
        self.received_inputs: list[torch.Tensor] = []

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.received_inputs.append(inputs.detach().clone())
        return self.output


@pytest.fixture
def pipeline_config() -> dict:
    return load_config(Path("configs/pipeline.json"))


@pytest.fixture(autouse=True)
def canonical_classical_transform(monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    feature_vector = np.arange(1838, dtype=np.float64)
    monkeypatch.setattr(
        inference,
        "preprocess_classical_image",
        lambda image_input, shared_config, classical_config: "classical-image",
    )
    monkeypatch.setattr(
        inference,
        "extract_classical_features",
        lambda image, classical_config, features_config: feature_vector,
    )
    return feature_vector


@pytest.mark.parametrize("model_key", ["gaussian_naive_bayes", "random_forest"])
def test_probability_model_inference_returns_positive_class_score(
    model_key: str,
    pipeline_config: dict,
    canonical_classical_transform: np.ndarray,
) -> None:
    pipeline = FakeClassicalPipeline(
        predicted_label=1,
        probabilities=[[0.2, 0.8]],
    )

    result = predict_classical_image(
        model_key,
        pipeline,  # type: ignore[arg-type]
        b"image-bytes",
        pipeline_config,
    )

    assert result.predicted_class == "Parasitized"
    assert result.predicted_label == 1
    assert result.model_score == pytest.approx(0.8)
    assert result.score_type == "positive_class_probability"
    assert result.decision_boundary is None
    assert result.calibrated is False
    assert result.elapsed_seconds >= 0.0
    assert all(
        np.array_equal(features, canonical_classical_transform.reshape(1, -1))
        for features in pipeline.received_features
    )


@pytest.mark.parametrize(
    ("margin", "predicted_label", "predicted_class"),
    [(0.2, 1, "Parasitized"), (0.0, 1, "Parasitized"), (-0.1, 0, "Uninfected")],
)
def test_svm_inference_preserves_zero_decision_boundary(
    margin: float,
    predicted_label: int,
    predicted_class: str,
    pipeline_config: dict,
) -> None:
    pipeline = FakeClassicalPipeline(
        predicted_label=predicted_label,
        decision_margin=margin,
    )

    result = predict_classical_image(
        "svm",
        pipeline,  # type: ignore[arg-type]
        b"image-bytes",
        pipeline_config,
    )

    assert result.predicted_class == predicted_class
    assert result.model_score == pytest.approx(margin)
    assert result.score_type == "decision_margin"
    assert result.decision_boundary == 0.0


def test_classical_inference_rejects_unknown_model_before_preprocessing(
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        inference,
        "preprocess_classical_image",
        lambda *_args: pytest.fail("preprocessing should not run"),
    )

    with pytest.raises(ValueError, match="Unknown classical inference model key"):
        predict_classical_image(
            "cnn",
            FakeClassicalPipeline(predicted_label=1),  # type: ignore[arg-type]
            b"image-bytes",
            pipeline_config,
        )


def test_classical_inference_rejects_nonfinite_native_score(
    pipeline_config: dict,
) -> None:
    pipeline = FakeClassicalPipeline(
        predicted_label=1,
        decision_margin=float("nan"),
    )

    with pytest.raises(ValueError, match="score must be finite"):
        predict_classical_image(
            "svm",
            pipeline,  # type: ignore[arg-type]
            b"image-bytes",
            pipeline_config,
        )


@pytest.mark.parametrize(
    ("logit", "expected_score", "expected_label", "expected_class"),
    [
        (1.0, 0.7310586, 1, "Parasitized"),
        (0.0, 0.5, 1, "Parasitized"),
        (-1.0, 0.2689414, 0, "Uninfected"),
    ],
)
def test_cnn_inference_applies_sigmoid_once_and_uses_inclusive_boundary(
    logit: float,
    expected_score: float,
    expected_label: int,
    expected_class: str,
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformed = np.zeros((3, 128, 128), dtype=np.float32)
    received_arguments: list[tuple[object, object, object, str]] = []

    def fake_preprocess(
        image_input: object,
        shared_config: object,
        cnn_config: object,
        backbone: str,
    ) -> np.ndarray:
        received_arguments.append(
            (image_input, shared_config, cnn_config, backbone)
        )
        return transformed

    monkeypatch.setattr(inference, "preprocess_cnn_image", fake_preprocess)
    model = FixedLogitModel(torch.tensor([[logit]], dtype=torch.float32))

    result = predict_cnn_image(model, b"image-bytes", pipeline_config)

    assert result.model_key == "cnn"
    assert result.predicted_class == expected_class
    assert result.predicted_label == expected_label
    assert result.model_score == pytest.approx(expected_score)
    assert result.score_type == "sigmoid_probability"
    assert result.decision_boundary == 0.5
    assert result.calibrated is False
    assert result.elapsed_seconds >= 0.0
    assert received_arguments == [
        (
            b"image-bytes",
            pipeline_config["image_preprocessing"]["shared"],
            pipeline_config["image_preprocessing"]["cnn"],
            "efficientnet_b0",
        )
    ]
    assert len(model.received_inputs) == 1
    assert torch.equal(model.received_inputs[0], torch.from_numpy(transformed)[None])
    assert model.training is False
    assert model.received_inputs[0].requires_grad is False


@pytest.mark.parametrize(
    "transformed",
    [
        np.zeros((128, 128, 3), dtype=np.float32),
        np.zeros((3, 128, 128), dtype=np.float64),
    ],
)
def test_cnn_inference_rejects_invalid_preprocessing_contract(
    transformed: np.ndarray,
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        inference,
        "preprocess_cnn_image",
        lambda *_args: transformed,
    )
    model = FixedLogitModel(torch.tensor([[0.0]], dtype=torch.float32))

    with pytest.raises(ValueError, match="float32 CHW image"):
        predict_cnn_image(model, b"image-bytes", pipeline_config)

    assert model.received_inputs == []


def test_cnn_inference_rejects_nonfinite_preprocessing_output(
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformed = np.zeros((3, 128, 128), dtype=np.float32)
    transformed[0, 0, 0] = np.nan
    monkeypatch.setattr(
        inference,
        "preprocess_cnn_image",
        lambda *_args: transformed,
    )

    with pytest.raises(ValueError, match="preprocessing output must be finite"):
        predict_cnn_image(
            FixedLogitModel(torch.tensor([[0.0]], dtype=torch.float32)),
            b"image-bytes",
            pipeline_config,
        )


def test_cnn_inference_rejects_wrong_output_shape(
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        inference,
        "preprocess_cnn_image",
        lambda *_args: np.zeros((3, 128, 128), dtype=np.float32),
    )

    with pytest.raises(ValueError, match=r"shape \(1, 1\)"):
        predict_cnn_image(
            FixedLogitModel(torch.tensor([0.0], dtype=torch.float32)),
            b"image-bytes",
            pipeline_config,
        )


def test_cnn_inference_rejects_nonfinite_logit(
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        inference,
        "preprocess_cnn_image",
        lambda *_args: np.zeros((3, 128, 128), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="logit must be finite"):
        predict_cnn_image(
            FixedLogitModel(torch.tensor([[float("inf")]], dtype=torch.float32)),
            b"image-bytes",
            pipeline_config,
        )
