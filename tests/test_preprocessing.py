import random
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageOps

from malaria_detection import preprocessing
from malaria_detection.preprocessing import (
    ImageDecodingError,
    augment_cnn_training_image,
    create_foreground_mask,
    decode_image,
    preprocess_classical_image,
    preprocess_cnn_batch,
    preprocess_cnn_image,
    preprocess_cnn_training_batch,
    preprocess_cnn_training_image,
)

SHARED_CONFIG = {
    "exif_transpose": True,
    "output_color_mode": "RGB",
    "reject_empty_files": True,
    "minimum_source_width": 2,
    "minimum_source_height": 2,
    "maximum_source_pixels": 100,
}
CLASSICAL_CONFIG = {
    "width": 64,
    "height": 64,
    "resize_interpolation": "bilinear",
    "preserve_aspect_ratio": True,
    "padding_mode": "center_square",
    "padding_color": [0, 0, 0],
}
CNN_CONFIG = {
    "width": 128,
    "height": 128,
    "resize_interpolation": "bilinear",
    "preserve_aspect_ratio": True,
    "padding_mode": "center_square",
    "padding_color": [0, 0, 0],
    "normalization": {
        "source": "torchvision_weight_normalization",
        "weight_identifier_by_backbone": {
            "efficientnet_b0": "EfficientNet_B0_Weights.IMAGENET1K_V1",
            "resnet50": "ResNet50_Weights.IMAGENET1K_V2",
        },
    },
    "augmentation": {
        "enabled": True,
        "scope": "training_partition_only",
        "horizontal_flip_probability": 0.5,
        "vertical_flip_probability": 0.5,
        "rotation_degrees": [0, 90, 180, 270],
    },
}


def encode_image(image: Image.Image, *, image_format: str = "PNG") -> bytes:
    encoded_image = BytesIO()
    image.save(encoded_image, format=image_format)
    return encoded_image.getvalue()


def test_decode_image_bytes_applies_exif_orientation_and_normalizes_rgb() -> None:
    source_image = Image.new("L", (3, 2))
    source_image.putdata([10, 20, 30, 40, 50, 60])
    exif = Image.Exif()
    exif[274] = 6
    encoded_image = BytesIO()
    source_image.save(encoded_image, format="JPEG", exif=exif)

    decoded_image = decode_image(encoded_image.getvalue(), SHARED_CONFIG)

    assert decoded_image.size == (2, 3)
    assert decoded_image.mode == "RGB"
    assert decoded_image.getexif().get(274) is None


def test_decode_image_applies_exif_orientation_to_pillow_input() -> None:
    source_image = Image.new("RGB", (3, 2))
    exif = Image.Exif()
    exif[274] = 6
    source_image.info["exif"] = exif.tobytes()

    decoded_image = decode_image(source_image, SHARED_CONFIG)

    assert decoded_image.size == (2, 3)
    assert decoded_image.getexif().get(274) is None
    assert source_image.size == (3, 2)
    assert source_image.getexif().get(274) == 6


@pytest.mark.parametrize("source_mode", ["RGB", "L", "RGBA"])
def test_decode_image_normalizes_supported_pillow_modes_to_rgb(
    source_mode: str,
) -> None:
    source_image = Image.new(source_mode, (2, 2))

    decoded_image = decode_image(source_image, SHARED_CONFIG)

    assert decoded_image.mode == "RGB"
    assert source_image.mode == source_mode


@pytest.mark.parametrize(
    ("opencv_image", "expected_pixel"),
    [
        (np.full((2, 2), 25, dtype=np.uint8), (25, 25, 25)),
        (np.full((2, 2, 3), (10, 20, 30), dtype=np.uint8), (30, 20, 10)),
        (np.full((2, 2, 4), (10, 20, 30, 40), dtype=np.uint8), (30, 20, 10)),
    ],
)
def test_decode_image_converts_opencv_channel_layouts_to_rgb(
    opencv_image: np.ndarray,
    expected_pixel: tuple[int, int, int],
) -> None:
    decoded_image = decode_image(opencv_image, SHARED_CONFIG)

    assert decoded_image.mode == "RGB"
    assert decoded_image.getpixel((0, 0)) == expected_pixel


def test_decode_image_returns_image_detached_from_internal_stream() -> None:
    image_bytes = encode_image(Image.new("L", (2, 2), color=127))

    decoded_image = decode_image(image_bytes, SHARED_CONFIG)

    assert decoded_image.getpixel((0, 0)) == (127, 127, 127)


@pytest.mark.parametrize("invalid_bytes", [b"", b"not an image"])
def test_decode_image_rejects_empty_and_corrupt_bytes(invalid_bytes: bytes) -> None:
    with pytest.raises(ImageDecodingError, match="empty|could not be decoded"):
        decode_image(invalid_bytes, SHARED_CONFIG)


def test_decode_image_rejects_unsupported_input_type() -> None:
    with pytest.raises(ImageDecodingError, match="Unsupported image input type"):
        decode_image(Path("cell.png"), SHARED_CONFIG)  # type: ignore[arg-type]


def test_decode_image_rejects_unsupported_pillow_mode() -> None:
    with pytest.raises(ImageDecodingError, match="Unsupported Pillow image mode: F"):
        decode_image(Image.new("F", (2, 2)), SHARED_CONFIG)


@pytest.mark.parametrize(
    ("opencv_image", "expected_message"),
    [
        (np.empty((0, 0), dtype=np.uint8), "empty"),
        (np.zeros((2, 2), dtype=np.float32), "uint8"),
        (np.zeros((2, 2, 2), dtype=np.uint8), "shape"),
    ],
)
def test_decode_image_rejects_invalid_opencv_inputs(
    opencv_image: np.ndarray,
    expected_message: str,
) -> None:
    with pytest.raises(ImageDecodingError, match=expected_message):
        decode_image(opencv_image, SHARED_CONFIG)


@pytest.mark.parametrize(
    ("image_size", "expected_message"),
    [
        ((1, 2), "below the minimum"),
        ((10, 11), "maximum is 100"),
    ],
)
def test_decode_image_enforces_configured_dimension_limits(
    image_size: tuple[int, int],
    expected_message: str,
) -> None:
    with pytest.raises(ImageDecodingError, match=expected_message):
        decode_image(Image.new("RGB", image_size), SHARED_CONFIG)


def test_decode_image_rejects_oversized_pillow_before_copying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(_image: Image.Image) -> Image.Image:
        raise AssertionError("Oversized Pillow image was copied")

    monkeypatch.setattr(preprocessing, "_copy_pillow_image", fail_if_called)

    with pytest.raises(ImageDecodingError, match="maximum is 100"):
        decode_image(Image.new("RGB", (10, 11)), SHARED_CONFIG)


def test_decode_image_rejects_oversized_opencv_before_converting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(_image: np.ndarray, _code: int) -> np.ndarray:
        raise AssertionError("Oversized OpenCV image was converted")

    monkeypatch.setattr(preprocessing.cv2, "cvtColor", fail_if_called)

    with pytest.raises(ImageDecodingError, match="maximum is 100"):
        decode_image(np.zeros((11, 10, 3), dtype=np.uint8), SHARED_CONFIG)


def test_preprocess_classical_image_preserves_aspect_ratio_with_black_padding() -> None:
    source_image = Image.new("RGB", (4, 2), color=(200, 100, 50))
    expected_square = Image.new("RGB", (4, 4), color=(0, 0, 0))
    expected_square.paste(source_image, (0, 1))
    expected_image = expected_square.resize((64, 64), Image.Resampling.BILINEAR)

    preprocessed_image = preprocess_classical_image(
        source_image,
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
    )

    assert preprocessed_image.size == (64, 64)
    assert preprocessed_image.mode == "RGB"
    assert np.array_equal(np.asarray(preprocessed_image), np.asarray(expected_image))
    assert source_image.size == (4, 2)


def test_preprocess_classical_image_places_odd_extra_padding_on_bottom() -> None:
    source_image = Image.new("RGB", (3, 2), color=(200, 100, 50))
    expected_square = Image.new("RGB", (3, 3), color=(0, 0, 0))
    expected_square.paste(source_image, (0, 0))
    expected_image = expected_square.resize((64, 64), Image.Resampling.BILINEAR)

    preprocessed_image = preprocess_classical_image(
        source_image,
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
    )

    assert np.array_equal(np.asarray(preprocessed_image), np.asarray(expected_image))


def test_preprocess_classical_image_rejects_oversized_square_before_allocating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_image = Image.new("RGB", (2, 10))
    limited_config = {**SHARED_CONFIG, "maximum_source_pixels": 20}

    def fail_if_called(*_args: object, **_kwargs: object) -> Image.Image:
        raise AssertionError("Oversized padded square was allocated")

    monkeypatch.setattr(preprocessing.Image, "new", fail_if_called)

    with pytest.raises(
        ImageDecodingError,
        match=r"Padded square would contain 100 pixels; maximum is 20",
    ):
        preprocess_classical_image(
            source_image,
            limited_config,
            CLASSICAL_CONFIG,
        )


def test_preprocess_classical_image_uses_bilinear_interpolation() -> None:
    source_image = Image.new("RGB", (2, 2))
    source_image.putdata(
        [
            (0, 0, 0),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
        ]
    )
    expected_image = source_image.resize((64, 64), Image.Resampling.BILINEAR)

    preprocessed_image = preprocess_classical_image(
        source_image,
        SHARED_CONFIG,
        CLASSICAL_CONFIG,
    )

    assert np.array_equal(np.asarray(preprocessed_image), np.asarray(expected_image))


@pytest.mark.parametrize(
    ("source_mode", "source_color"),
    [
        ("RGB", (128, 128, 128)),
        ("L", 128),
        ("RGBA", (128, 128, 128, 255)),
    ],
)
def test_preprocess_cnn_image_returns_deterministic_chw_float32(
    source_mode: str,
    source_color: int | tuple[int, ...],
) -> None:
    source_image = Image.new(source_mode, (2, 2), color=source_color)

    preprocessed_image = preprocess_cnn_image(
        source_image,
        SHARED_CONFIG,
        CNN_CONFIG,
        "efficientnet_b0",
    )

    expected_rgb = np.full((128, 128, 3), 128, dtype=np.float32) / 255.0
    expected_image = (
        expected_rgb - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    assert preprocessed_image.shape == (3, 128, 128)
    assert preprocessed_image.dtype == np.float32
    assert preprocessed_image.flags.c_contiguous
    assert np.array_equal(preprocessed_image, expected_image.transpose(2, 0, 1))


@pytest.mark.parametrize("backbone", ["efficientnet_b0", "resnet50"])
def test_preprocess_cnn_image_preserves_aspect_ratio_with_black_padding(
    backbone: str,
) -> None:
    source_image = Image.new("RGB", (4, 2), color=(200, 100, 50))
    expected_square = Image.new("RGB", (4, 4), color=(0, 0, 0))
    expected_square.paste(source_image, (0, 1))
    expected_rgb = np.asarray(
        expected_square.resize((128, 128), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    expected_image = (
        expected_rgb - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

    preprocessed_image = preprocess_cnn_image(
        source_image,
        SHARED_CONFIG,
        CNN_CONFIG,
        backbone,
    )

    assert np.array_equal(preprocessed_image, expected_image.transpose(2, 0, 1))
    assert np.all(preprocessed_image[:, 0, 0] < 0.0)
    assert source_image.size == (4, 2)


def test_preprocess_cnn_image_rejects_unknown_backbone() -> None:
    with pytest.raises(ValueError, match="Unsupported CNN backbone"):
        preprocess_cnn_image(
            Image.new("RGB", (2, 2)),
            SHARED_CONFIG,
            CNN_CONFIG,
            "unknown_backbone",
        )


def test_preprocess_cnn_image_rejects_unknown_weight_identifier() -> None:
    cnn_config = {
        **CNN_CONFIG,
        "normalization": {
            **CNN_CONFIG["normalization"],
            "weight_identifier_by_backbone": {
                "efficientnet_b0": "Unknown_Weights.DEFAULT",
            },
        },
    }

    with pytest.raises(ValueError, match="Unsupported Torchvision weight identifier"):
        preprocess_cnn_image(
            Image.new("RGB", (2, 2)),
            SHARED_CONFIG,
            cnn_config,
            "efficientnet_b0",
        )


def test_augment_cnn_training_image_applies_seeded_orientation_without_mutation(
) -> None:
    source_image = Image.new("RGB", (2, 2))
    source_image.putdata(
        [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
        ]
    )
    original_pixels = np.asarray(source_image).copy()
    random_generator = Mock(spec=random.Random)
    random_generator.random.side_effect = [0.1, 0.9]
    random_generator.choice.return_value = 90
    expected_image = ImageOps.mirror(source_image).transpose(
        Image.Transpose.ROTATE_90
    )

    augmented_image = augment_cnn_training_image(
        source_image,
        CNN_CONFIG["augmentation"],
        random_generator,
    )

    assert np.array_equal(np.asarray(augmented_image), np.asarray(expected_image))
    assert np.array_equal(np.asarray(source_image), original_pixels)
    random_generator.choice.assert_called_once_with([0, 90, 180, 270])


@pytest.mark.parametrize(
    ("source_image", "expected_message"),
    [
        (Image.new("L", (2, 2)), "RGB mode"),
        (Image.new("RGB", (3, 2)), "square"),
    ],
)
def test_augment_cnn_training_image_rejects_noncanonical_input(
    source_image: Image.Image,
    expected_message: str,
) -> None:
    with pytest.raises(ValueError, match=expected_message):
        augment_cnn_training_image(
            source_image,
            CNN_CONFIG["augmentation"],
            random.Random(42),
        )


def test_preprocess_cnn_training_image_is_reproducible_for_fixed_seed() -> None:
    source_image = Image.new("RGB", (4, 2))
    source_image.putdata(
        [
            (10, 20, 30),
            (40, 50, 60),
            (70, 80, 90),
            (100, 110, 120),
            (130, 140, 150),
            (160, 170, 180),
            (190, 200, 210),
            (220, 230, 240),
        ]
    )

    first = preprocess_cnn_training_image(
        source_image,
        SHARED_CONFIG,
        CNN_CONFIG,
        "efficientnet_b0",
        random.Random(42),
    )
    second = preprocess_cnn_training_image(
        source_image,
        SHARED_CONFIG,
        CNN_CONFIG,
        "efficientnet_b0",
        random.Random(42),
    )

    assert np.array_equal(first, second)


def test_deterministic_cnn_preprocessing_never_calls_training_augmentation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(*_args: object, **_kwargs: object) -> Image.Image:
        raise AssertionError("Training augmentation reached deterministic preprocessing")

    monkeypatch.setattr(
        preprocessing,
        "augment_cnn_training_image",
        fail_if_called,
    )

    output = preprocess_cnn_image(
        Image.new("RGB", (2, 2), color=(128, 128, 128)),
        SHARED_CONFIG,
        CNN_CONFIG,
        "efficientnet_b0",
    )

    assert output.shape == (3, 128, 128)


def test_preprocess_cnn_training_batch_is_seeded_and_contiguous() -> None:
    image_inputs = [
        Image.new("RGB", (2, 2), color=(64, 32, 16)),
        Image.new("RGB", (2, 2), color=(16, 32, 64)),
    ]

    first = preprocess_cnn_training_batch(
        image_inputs,
        SHARED_CONFIG,
        CNN_CONFIG,
        "efficientnet_b0",
        random.Random(42),
    )
    second = preprocess_cnn_training_batch(
        image_inputs,
        SHARED_CONFIG,
        CNN_CONFIG,
        "efficientnet_b0",
        random.Random(42),
    )

    assert first.shape == (2, 3, 128, 128)
    assert first.dtype == np.float32
    assert first.flags.c_contiguous
    assert np.array_equal(first, second)


def test_preprocess_cnn_training_batch_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one image"):
        preprocess_cnn_training_batch(
            [],
            SHARED_CONFIG,
            CNN_CONFIG,
            "efficientnet_b0",
            random.Random(42),
        )


@pytest.mark.parametrize("backbone", ["efficientnet_b0", "resnet50"])
def test_preprocess_cnn_batch_matches_single_image_transform(backbone: str) -> None:
    source_image = Image.new("L", (4, 2))
    source_image.putdata([10, 40, 70, 100, 130, 160, 190, 220])
    exif = Image.Exif()
    exif[274] = 6
    encoded_image = BytesIO()
    source_image.save(encoded_image, format="JPEG", exif=exif)
    image_bytes = encoded_image.getvalue()

    single_image = preprocess_cnn_image(
        image_bytes,
        SHARED_CONFIG,
        CNN_CONFIG,
        backbone,
    )
    batch = preprocess_cnn_batch(
        [image_bytes],
        SHARED_CONFIG,
        CNN_CONFIG,
        backbone,
    )

    assert batch.shape == (1, 3, 128, 128)
    assert batch.dtype == np.float32
    assert batch.flags.c_contiguous
    assert batch[0].flags.c_contiguous
    assert np.array_equal(batch[0], single_image)


def test_preprocess_cnn_batch_delegates_each_image_to_canonical_transform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_inputs = [Image.new("RGB", (2, 2)), Image.new("L", (2, 2))]
    calls: list[Image.Image] = []

    def fake_preprocess_cnn_image(
        image_input: Image.Image,
        shared_config: object,
        cnn_config: object,
        backbone: str,
    ) -> np.ndarray:
        calls.append(image_input)
        assert shared_config is SHARED_CONFIG
        assert cnn_config is CNN_CONFIG
        assert backbone == "efficientnet_b0"
        return np.full((3, 128, 128), len(calls), dtype=np.float32)

    monkeypatch.setattr(
        preprocessing,
        "preprocess_cnn_image",
        fake_preprocess_cnn_image,
    )

    batch = preprocess_cnn_batch(
        image_inputs,
        SHARED_CONFIG,
        CNN_CONFIG,
        "efficientnet_b0",
    )

    assert calls == image_inputs
    assert np.all(batch[0] == np.float32(1.0))
    assert np.all(batch[1] == np.float32(2.0))


def test_preprocess_cnn_batch_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one image"):
        preprocess_cnn_batch(
            [],
            SHARED_CONFIG,
            CNN_CONFIG,
            "efficientnet_b0",
        )


def test_create_foreground_mask_excludes_only_exact_padding_color() -> None:
    classical_image = Image.new("RGB", (64, 64), color=(0, 0, 0))
    classical_image.putpixel((0, 0), (0, 0, 7))
    classical_image.putpixel((1, 0), (1, 0, 0))
    classical_image.putpixel((2, 0), (0, 1, 0))

    foreground_mask = create_foreground_mask(classical_image, CLASSICAL_CONFIG)

    assert foreground_mask.dtype == np.bool_
    assert foreground_mask.shape == (64, 64)
    assert foreground_mask[0, :4].tolist() == [True, True, True, False]
    assert np.count_nonzero(foreground_mask) == 3


def test_create_foreground_mask_returns_empty_mask_for_all_black_image() -> None:
    classical_image = Image.new("RGB", (64, 64), color=(0, 0, 0))

    foreground_mask = create_foreground_mask(classical_image, CLASSICAL_CONFIG)

    assert not foreground_mask.any()


@pytest.mark.parametrize(
    ("classical_image", "expected_message"),
    [
        (Image.new("L", (64, 64)), "RGB mode"),
        (Image.new("RGB", (32, 64)), "configured classical image size"),
    ],
)
def test_create_foreground_mask_rejects_noncanonical_input(
    classical_image: Image.Image,
    expected_message: str,
) -> None:
    with pytest.raises(ValueError, match=expected_message):
        create_foreground_mask(classical_image, CLASSICAL_CONFIG)
