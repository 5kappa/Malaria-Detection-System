import numpy as np
import pytest
from PIL import Image

from malaria_detection.classical import features
from malaria_detection.classical.features import (
    extract_classical_features,
    extract_hog_features,
    extract_hsv_histogram,
    extract_lbp_histogram,
)

CLASSICAL_CONFIG = {
    "width": 64,
    "height": 64,
    "padding_color": [0, 0, 0],
}
HOG_CONFIG = {
    "color_input": "grayscale",
    "orientations": 9,
    "pixels_per_cell": [8, 8],
    "cells_per_block": [2, 2],
    "block_norm": "L2-Hys",
    "transform_sqrt": True,
    "feature_vector": True,
    "output_values": 1764,
}
LBP_CONFIG = {
    "color_input": "grayscale",
    "method": "uniform",
    "radius": 3,
    "points": 24,
    "histogram_bins": 26,
    "normalization": "l1",
    "exclude_black_background": True,
    "output_values": 26,
}
HSV_CONFIG = {
    "mode": "per_channel",
    "bins_per_channel": [16, 16, 16],
    "channel_ranges": [[0, 180], [0, 256], [0, 256]],
    "normalization": "l1",
    "exclude_black_background": True,
    "output_values": 48,
}
FEATURES_CONFIG = {
    "total_values": 1838,
    "order": ["hog", "lbp_histogram", "hsv_histogram"],
    "validate_finite_values": True,
    "hog": HOG_CONFIG,
    "lbp_histogram": LBP_CONFIG,
    "hsv_histogram": HSV_CONFIG,
}


def test_extract_hog_features_routes_locked_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_hog(image: np.ndarray, **kwargs: object) -> np.ndarray:
        captured["image"] = image
        captured.update(kwargs)
        return np.arange(1764, dtype=np.float64)

    monkeypatch.setattr(features, "skimage_hog", fake_hog)

    feature_block = extract_hog_features(
        Image.new("RGB", (64, 64), color=(120, 80, 40)),
        CLASSICAL_CONFIG,
        HOG_CONFIG,
    )

    assert feature_block.shape == (1764,)
    assert cast_array(captured["image"]).shape == (64, 64)
    assert captured["orientations"] == 9
    assert captured["pixels_per_cell"] == (8, 8)
    assert captured["cells_per_block"] == (2, 2)
    assert captured["block_norm"] == "L2-Hys"
    assert captured["transform_sqrt"] is True
    assert captured["feature_vector"] is True
    assert captured["channel_axis"] is None


def cast_array(value: object) -> np.ndarray:
    assert isinstance(value, np.ndarray)
    return value


def test_extract_hog_features_is_finite_and_repeatable() -> None:
    classical_image = Image.new("RGB", (64, 64), color=(20, 40, 80))
    for row in range(16, 48):
        for column in range(24, 40):
            classical_image.putpixel((column, row), (220, 160, 40))

    first = extract_hog_features(classical_image, CLASSICAL_CONFIG, HOG_CONFIG)
    second = extract_hog_features(classical_image, CLASSICAL_CONFIG, HOG_CONFIG)

    assert first.shape == (1764,)
    assert np.isfinite(first).all()
    assert np.array_equal(first, second)


def test_extract_lbp_histogram_returns_zeros_for_empty_foreground() -> None:
    classical_image = Image.new("RGB", (64, 64), color=(0, 0, 0))

    histogram = extract_lbp_histogram(
        classical_image,
        CLASSICAL_CONFIG,
        LBP_CONFIG,
    )

    assert histogram.shape == (26,)
    assert np.isfinite(histogram).all()
    assert np.count_nonzero(histogram) == 0


def test_extract_lbp_histogram_uses_only_foreground_and_l1_normalizes() -> None:
    classical_image = Image.new("RGB", (64, 64), color=(0, 0, 0))
    classical_image.putpixel((32, 32), (255, 255, 255))

    histogram = extract_lbp_histogram(
        classical_image,
        CLASSICAL_CONFIG,
        LBP_CONFIG,
    )

    assert histogram.shape == (26,)
    assert np.isfinite(histogram).all()
    assert histogram.sum() == pytest.approx(1.0)
    assert np.count_nonzero(histogram) == 1


def test_extract_hsv_histogram_returns_zeros_for_empty_foreground() -> None:
    classical_image = Image.new("RGB", (64, 64), color=(0, 0, 0))

    histogram = extract_hsv_histogram(
        classical_image,
        CLASSICAL_CONFIG,
        HSV_CONFIG,
    )

    assert histogram.shape == (48,)
    assert np.isfinite(histogram).all()
    assert np.count_nonzero(histogram) == 0


def test_extract_hsv_histogram_excludes_black_and_normalizes_each_channel() -> None:
    classical_image = Image.new("RGB", (64, 64), color=(0, 0, 0))
    classical_image.putpixel((32, 32), (255, 0, 0))

    histogram = extract_hsv_histogram(
        classical_image,
        CLASSICAL_CONFIG,
        HSV_CONFIG,
    )
    hue, saturation, value = np.split(histogram, 3)

    assert histogram.shape == (48,)
    assert np.isfinite(histogram).all()
    assert hue.sum() == pytest.approx(1.0)
    assert saturation.sum() == pytest.approx(1.0)
    assert value.sum() == pytest.approx(1.0)
    assert hue[0] == pytest.approx(1.0)
    assert saturation[0] == pytest.approx(0.0)
    assert saturation[-1] == pytest.approx(1.0)
    assert value[0] == pytest.approx(0.0)
    assert value[-1] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("extractor", "feature_config", "expected_shape"),
    [
        (extract_lbp_histogram, LBP_CONFIG, (26,)),
        (extract_hsv_histogram, HSV_CONFIG, (48,)),
    ],
)
def test_histogram_extractors_delegate_to_canonical_foreground_mask(
    monkeypatch: pytest.MonkeyPatch,
    extractor: object,
    feature_config: dict[str, object],
    expected_shape: tuple[int],
) -> None:
    classical_image = Image.new("RGB", (64, 64), color=(255, 0, 0))
    calls: list[tuple[Image.Image, object]] = []

    def empty_foreground_mask(
        received_image: Image.Image,
        received_config: object,
    ) -> np.ndarray:
        calls.append((received_image, received_config))
        return np.zeros((64, 64), dtype=bool)

    monkeypatch.setattr(features, "create_foreground_mask", empty_foreground_mask)

    histogram = extractor(  # type: ignore[operator]
        classical_image,
        CLASSICAL_CONFIG,
        feature_config,
    )

    assert calls == [(classical_image, CLASSICAL_CONFIG)]
    assert histogram.shape == expected_shape
    assert np.count_nonzero(histogram) == 0


@pytest.mark.parametrize(
    ("extractor", "feature_config"),
    [
        (extract_hog_features, HOG_CONFIG),
        (extract_lbp_histogram, LBP_CONFIG),
        (extract_hsv_histogram, HSV_CONFIG),
    ],
)
def test_extractors_reject_noncanonical_images(
    extractor: object,
    feature_config: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="must use RGB mode"):
        extractor(  # type: ignore[operator]
            Image.new("L", (64, 64)),
            CLASSICAL_CONFIG,
            feature_config,
        )

    with pytest.raises(ValueError, match="must match the configured image size"):
        extractor(  # type: ignore[operator]
            Image.new("RGB", (32, 64)),
            CLASSICAL_CONFIG,
            feature_config,
        )


def test_extract_classical_features_delegates_in_locked_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    classical_image = Image.new("RGB", (64, 64), color=(20, 40, 80))
    calls: list[tuple[str, Image.Image, object, object]] = []

    def feature_block(name: str, length: int, value: float) -> object:
        def fake_extractor(
            received_image: Image.Image,
            received_classical_config: object,
            received_feature_config: object,
        ) -> np.ndarray:
            calls.append(
                (
                    name,
                    received_image,
                    received_classical_config,
                    received_feature_config,
                )
            )
            return np.full(length, value, dtype=np.float64)

        return fake_extractor

    monkeypatch.setattr(
        features,
        "extract_hog_features",
        feature_block("hog", 1764, 1.0),
    )
    monkeypatch.setattr(
        features,
        "extract_lbp_histogram",
        feature_block("lbp_histogram", 26, 2.0),
    )
    monkeypatch.setattr(
        features,
        "extract_hsv_histogram",
        feature_block("hsv_histogram", 48, 3.0),
    )

    feature_vector = extract_classical_features(
        classical_image,
        CLASSICAL_CONFIG,
        FEATURES_CONFIG,
    )

    assert [call[0] for call in calls] == ["hog", "lbp_histogram", "hsv_histogram"]
    assert calls[0][1:] == (classical_image, CLASSICAL_CONFIG, HOG_CONFIG)
    assert calls[1][1:] == (classical_image, CLASSICAL_CONFIG, LBP_CONFIG)
    assert calls[2][1:] == (classical_image, CLASSICAL_CONFIG, HSV_CONFIG)
    assert feature_vector.shape == (1838,)
    assert feature_vector.flags.c_contiguous
    assert np.all(feature_vector[0:1764] == 1.0)
    assert np.all(feature_vector[1764:1790] == 2.0)
    assert np.all(feature_vector[1790:1838] == 3.0)


def test_extract_classical_features_preserves_normalized_histogram_boundaries() -> None:
    classical_image = Image.new("RGB", (64, 64), color=(0, 0, 0))
    classical_image.putpixel((32, 32), (255, 0, 0))

    feature_vector = extract_classical_features(
        classical_image,
        CLASSICAL_CONFIG,
        FEATURES_CONFIG,
    )

    lbp_histogram = feature_vector[1764:1790]
    hue, saturation, value = np.split(feature_vector[1790:1838], 3)
    assert lbp_histogram.sum() == pytest.approx(1.0)
    assert np.count_nonzero(lbp_histogram) == 1
    assert hue.sum() == pytest.approx(1.0)
    assert saturation.sum() == pytest.approx(1.0)
    assert value.sum() == pytest.approx(1.0)
    assert hue[0] == pytest.approx(1.0)
    assert saturation[0] == pytest.approx(0.0)
    assert saturation[-1] == pytest.approx(1.0)
    assert value[0] == pytest.approx(0.0)
    assert value[-1] == pytest.approx(1.0)


def test_extract_classical_features_keeps_empty_histograms_finite_and_zero() -> None:
    feature_vector = extract_classical_features(
        Image.new("RGB", (64, 64), color=(0, 0, 0)),
        CLASSICAL_CONFIG,
        FEATURES_CONFIG,
    )

    assert feature_vector.shape == (1838,)
    assert np.isfinite(feature_vector).all()
    assert np.count_nonzero(feature_vector[1764:1838]) == 0


def test_extract_classical_features_enforces_total_length_and_finiteness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    classical_image = Image.new("RGB", (64, 64), color=(20, 40, 80))
    wrong_length_config = {**FEATURES_CONFIG, "total_values": 1837}

    with pytest.raises(ValueError, match="must produce 1837 values"):
        extract_classical_features(
            classical_image,
            CLASSICAL_CONFIG,
            wrong_length_config,
        )

    monkeypatch.setattr(
        features,
        "extract_hsv_histogram",
        lambda *_args: np.full(48, np.nan),
    )
    with pytest.raises(ValueError, match="produced non-finite values"):
        extract_classical_features(
            classical_image,
            CLASSICAL_CONFIG,
            FEATURES_CONFIG,
        )
