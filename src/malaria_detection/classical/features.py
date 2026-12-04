"""Deterministic handcrafted feature extractors for canonical cell images."""

from collections.abc import Mapping
from typing import cast

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog as skimage_hog
from skimage.feature import local_binary_pattern

from malaria_detection.preprocessing import create_foreground_mask

CLASSICAL_FEATURE_ORDER = ("hog", "lbp_histogram", "hsv_histogram")


def _canonical_rgb_pixels(
    classical_image: Image.Image,
    classical_config: Mapping[str, object],
) -> np.ndarray:
    """Return pixels after enforcing the canonical classical-image contract."""
    expected_size = (
        cast(int, classical_config["width"]),
        cast(int, classical_config["height"]),
    )
    if classical_image.mode != "RGB":
        raise ValueError("Classical feature input must use RGB mode")
    if classical_image.size != expected_size:
        raise ValueError(
            "Classical feature input must match the configured image size "
            f"{expected_size[0]}x{expected_size[1]}"
        )
    return np.asarray(classical_image, dtype=np.uint8)


def _grayscale_pixels(rgb_pixels: np.ndarray) -> np.ndarray:
    """Convert canonical RGB pixels to the shared uint8 grayscale form."""
    return cv2.cvtColor(rgb_pixels, cv2.COLOR_RGB2GRAY)


def _l1_normalize(histogram: np.ndarray) -> np.ndarray:
    """L1-normalize counts, preserving an empty histogram as finite zeros."""
    normalized = np.asarray(histogram, dtype=np.float64)
    total = float(normalized.sum())
    if total == 0.0:
        return np.zeros_like(normalized)
    return normalized / total


def _validate_feature_block(
    feature_name: str,
    values: np.ndarray,
    expected_values: int,
) -> np.ndarray:
    """Enforce the locked one-dimensional, finite feature-block contract."""
    feature_block = np.asarray(values, dtype=np.float64)
    if feature_block.shape != (expected_values,):
        raise ValueError(
            f"{feature_name} must produce {expected_values} values; "
            f"received shape {feature_block.shape}"
        )
    if not np.isfinite(feature_block).all():
        raise ValueError(f"{feature_name} produced non-finite values")
    return np.ascontiguousarray(feature_block)


def extract_hog_features(
    classical_image: Image.Image,
    classical_config: Mapping[str, object],
    hog_config: Mapping[str, object],
) -> np.ndarray:
    """Extract the locked grayscale HOG block from one canonical image."""
    if hog_config["color_input"] != "grayscale":
        raise ValueError("HOG color input must be grayscale")

    rgb_pixels = _canonical_rgb_pixels(classical_image, classical_config)
    grayscale_pixels = _grayscale_pixels(rgb_pixels)
    features = skimage_hog(
        grayscale_pixels,
        orientations=cast(int, hog_config["orientations"]),
        pixels_per_cell=tuple(cast(list[int], hog_config["pixels_per_cell"])),
        cells_per_block=tuple(cast(list[int], hog_config["cells_per_block"])),
        block_norm=cast(str, hog_config["block_norm"]),
        transform_sqrt=cast(bool, hog_config["transform_sqrt"]),
        feature_vector=cast(bool, hog_config["feature_vector"]),
        channel_axis=None,
    )
    return _validate_feature_block(
        "HOG",
        features,
        cast(int, hog_config["output_values"]),
    )


def extract_lbp_histogram(
    classical_image: Image.Image,
    classical_config: Mapping[str, object],
    lbp_config: Mapping[str, object],
) -> np.ndarray:
    """Extract one foreground-only, L1-normalized uniform-LBP histogram."""
    if lbp_config["color_input"] != "grayscale":
        raise ValueError("LBP color input must be grayscale")
    if lbp_config["normalization"] != "l1":
        raise ValueError("LBP histogram normalization must be l1")
    if lbp_config["exclude_black_background"] is not True:
        raise ValueError("LBP histogram must exclude the black background")

    rgb_pixels = _canonical_rgb_pixels(classical_image, classical_config)
    foreground_mask = create_foreground_mask(classical_image, classical_config)
    grayscale_pixels = _grayscale_pixels(rgb_pixels)
    lbp_codes = local_binary_pattern(
        grayscale_pixels,
        P=cast(int, lbp_config["points"]),
        R=cast(float, lbp_config["radius"]),
        method=cast(str, lbp_config["method"]),
    )
    histogram_bins = cast(int, lbp_config["histogram_bins"])
    histogram, _ = np.histogram(
        lbp_codes[foreground_mask],
        bins=histogram_bins,
        range=(0, histogram_bins),
    )
    normalized_histogram = _l1_normalize(histogram)
    return _validate_feature_block(
        "LBP histogram",
        normalized_histogram,
        cast(int, lbp_config["output_values"]),
    )


def extract_hsv_histogram(
    classical_image: Image.Image,
    classical_config: Mapping[str, object],
    hsv_config: Mapping[str, object],
) -> np.ndarray:
    """Extract three foreground-only, independently L1-normalized HSV histograms."""
    if hsv_config["mode"] != "per_channel":
        raise ValueError("HSV histogram mode must be per_channel")
    if hsv_config["normalization"] != "l1":
        raise ValueError("HSV histogram normalization must be l1")
    if hsv_config["exclude_black_background"] is not True:
        raise ValueError("HSV histogram must exclude the black background")

    rgb_pixels = _canonical_rgb_pixels(classical_image, classical_config)
    foreground_mask = create_foreground_mask(classical_image, classical_config)
    hsv_pixels = cv2.cvtColor(rgb_pixels, cv2.COLOR_RGB2HSV)
    bins_per_channel = cast(list[int], hsv_config["bins_per_channel"])
    channel_ranges = cast(list[list[int | float]], hsv_config["channel_ranges"])

    channel_histograms = []
    for channel_index, (histogram_bins, channel_range) in enumerate(
        zip(bins_per_channel, channel_ranges, strict=True)
    ):
        histogram, _ = np.histogram(
            hsv_pixels[:, :, channel_index][foreground_mask],
            bins=histogram_bins,
            range=tuple(channel_range),
        )
        channel_histograms.append(_l1_normalize(histogram))

    histogram = np.concatenate(channel_histograms)
    return _validate_feature_block(
        "HSV histogram",
        histogram,
        cast(int, hsv_config["output_values"]),
    )


def extract_classical_features(
    classical_image: Image.Image,
    classical_config: Mapping[str, object],
    features_config: Mapping[str, object],
) -> np.ndarray:
    """Compose the locked HOG, LBP, and HSV blocks into one feature vector."""
    configured_order = tuple(cast(list[str], features_config["order"]))
    if configured_order != CLASSICAL_FEATURE_ORDER:
        raise ValueError("Classical feature order must be HOG, LBP, then HSV")
    if features_config["validate_finite_values"] is not True:
        raise ValueError("Classical feature vector must validate finite values")

    feature_vector = np.concatenate(
        (
            extract_hog_features(
                classical_image,
                classical_config,
                cast(Mapping[str, object], features_config["hog"]),
            ),
            extract_lbp_histogram(
                classical_image,
                classical_config,
                cast(Mapping[str, object], features_config["lbp_histogram"]),
            ),
            extract_hsv_histogram(
                classical_image,
                classical_config,
                cast(Mapping[str, object], features_config["hsv_histogram"]),
            ),
        )
    )
    return _validate_feature_block(
        "Classical feature vector",
        feature_vector,
        cast(int, features_config["total_values"]),
    )
