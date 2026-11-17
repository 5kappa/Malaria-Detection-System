import random
from collections.abc import Iterable, Mapping
from io import BytesIO
from typing import TypeAlias, cast

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ImageInput: TypeAlias = bytes | bytearray | memoryview | Image.Image | np.ndarray

SUPPORTED_PIL_MODES = frozenset(
    {
        "1",
        "L",
        "LA",
        "P",
        "RGB",
        "RGBA",
        "CMYK",
        "YCbCr",
    }
)
RESAMPLING_METHODS = {
    "bilinear": Image.Resampling.BILINEAR,
}
TORCHVISION_NORMALIZATION_BY_WEIGHT_IDENTIFIER = {
    "EfficientNet_B0_Weights.IMAGENET1K_V1": (
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    ),
    "ResNet50_Weights.IMAGENET1K_V2": (
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    ),
}
ROTATION_TRANSPOSE_BY_DEGREES = {
    0: None,
    90: Image.Transpose.ROTATE_90,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_270,
}


class ImageDecodingError(ValueError):
    """Raised when an image cannot satisfy the shared decoding contract."""


def _validate_dimensions(
    width: int,
    height: int,
    shared_config: Mapping[str, object],
    *,
    enforce_minimum: bool,
) -> None:
    maximum_pixels = cast(int, shared_config["maximum_source_pixels"])

    if width <= 0 or height <= 0:
        raise ImageDecodingError("Image dimensions must be greater than zero")
    if width * height > maximum_pixels:
        raise ImageDecodingError(
            f"Image contains {width * height} pixels; maximum is {maximum_pixels}"
        )

    if not enforce_minimum:
        return

    minimum_width = cast(int, shared_config["minimum_source_width"])
    minimum_height = cast(int, shared_config["minimum_source_height"])
    if width < minimum_width or height < minimum_height:
        raise ImageDecodingError(
            f"Image dimensions {width}x{height} are below the minimum "
            f"{minimum_width}x{minimum_height}"
        )


def _decode_bytes(
    image_bytes: bytes | bytearray | memoryview,
    shared_config: Mapping[str, object],
) -> Image.Image:
    if cast(bool, shared_config["reject_empty_files"]) and len(image_bytes) == 0:
        raise ImageDecodingError("Image input is empty")

    try:
        with Image.open(BytesIO(bytes(image_bytes))) as image:
            _validate_dimensions(*image.size, shared_config, enforce_minimum=False)
            image.load()
            return image.copy()
    except ImageDecodingError:
        raise
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as error:
        raise ImageDecodingError("Image bytes could not be decoded") from error


def _copy_pillow_image(image: Image.Image) -> Image.Image:
    try:
        image.load()
        return image.copy()
    except (OSError, ValueError) as error:
        raise ImageDecodingError("Pillow image could not be decoded") from error


def _decode_opencv_image(
    image: np.ndarray,
    shared_config: Mapping[str, object],
) -> Image.Image:
    if image.size == 0:
        raise ImageDecodingError("OpenCV image input is empty")
    if image.dtype != np.uint8:
        raise ImageDecodingError("OpenCV image pixels must use uint8 values")

    if image.ndim == 2:
        conversion_code = cv2.COLOR_GRAY2RGB
    elif image.ndim == 3 and image.shape[2] == 3:
        conversion_code = cv2.COLOR_BGR2RGB
    elif image.ndim == 3 and image.shape[2] == 4:
        conversion_code = cv2.COLOR_BGRA2RGB
    else:
        raise ImageDecodingError(
            "OpenCV image must have shape HxW, HxWx3, or HxWx4"
        )

    height, width = image.shape[:2]
    _validate_dimensions(width, height, shared_config, enforce_minimum=False)

    try:
        rgb_image = cv2.cvtColor(image, conversion_code)
    except cv2.error as error:
        raise ImageDecodingError("OpenCV image could not be decoded") from error

    return Image.fromarray(rgb_image)


def decode_image(
    image_input: ImageInput,
    shared_config: Mapping[str, object],
) -> Image.Image:
    """Decode, orient, validate, and normalize one image to detached RGB."""
    if isinstance(image_input, (bytes, bytearray, memoryview)):
        decoded_image = _decode_bytes(image_input, shared_config)
    elif isinstance(image_input, Image.Image):
        _validate_dimensions(
            *image_input.size,
            shared_config,
            enforce_minimum=False,
        )
        decoded_image = _copy_pillow_image(image_input)
    elif isinstance(image_input, np.ndarray):
        decoded_image = _decode_opencv_image(image_input, shared_config)
    else:
        raise ImageDecodingError(
            f"Unsupported image input type: {type(image_input).__name__}"
        )

    if cast(bool, shared_config["exif_transpose"]):
        try:
            decoded_image = ImageOps.exif_transpose(decoded_image)
        except (OSError, ValueError) as error:
            raise ImageDecodingError("Image EXIF orientation is invalid") from error

    _validate_dimensions(*decoded_image.size, shared_config, enforce_minimum=True)

    if decoded_image.mode not in SUPPORTED_PIL_MODES:
        raise ImageDecodingError(
            f"Unsupported Pillow image mode: {decoded_image.mode}"
        )

    output_mode = cast(str, shared_config["output_color_mode"])
    try:
        normalized_image = decoded_image.convert(output_mode)
        normalized_image.load()
        return normalized_image.copy()
    except (OSError, ValueError) as error:
        raise ImageDecodingError("Image could not be converted to RGB") from error


def _validated_square_size(
    width: int,
    height: int,
    shared_config: Mapping[str, object],
) -> int:
    """Return the square side length after bounding its allocation size."""
    square_size = max(width, height)
    square_pixels = square_size * square_size
    maximum_pixels = cast(int, shared_config["maximum_source_pixels"])
    if square_pixels > maximum_pixels:
        raise ImageDecodingError(
            f"Padded square would contain {square_pixels} pixels; "
            f"maximum is {maximum_pixels}"
        )
    return square_size


def _preprocess_spatial_image(
    image_input: ImageInput,
    shared_config: Mapping[str, object],
    family_config: Mapping[str, object],
    *,
    family_name: str,
) -> Image.Image:
    """Decode, square-pad, and resize one image for a model family."""
    decoded_image = decode_image(image_input, shared_config)
    width = cast(int, family_config["width"])
    height = cast(int, family_config["height"])
    interpolation_name = cast(str, family_config["resize_interpolation"])
    padding_mode = cast(str, family_config["padding_mode"])
    padding_color = tuple(cast(list[int], family_config["padding_color"]))

    try:
        resampling_method = RESAMPLING_METHODS[interpolation_name]
    except KeyError as error:
        raise ValueError(
            f"Unsupported {family_name} resize interpolation: {interpolation_name}"
        ) from error

    if padding_mode != "center_square":
        raise ValueError(f"Unsupported {family_name} padding mode: {padding_mode}")

    source_width, source_height = decoded_image.size
    square_size = _validated_square_size(
        source_width,
        source_height,
        shared_config,
    )
    horizontal_offset = (square_size - source_width) // 2
    vertical_offset = (square_size - source_height) // 2
    padded_image = Image.new("RGB", (square_size, square_size), color=padding_color)
    padded_image.paste(decoded_image, (horizontal_offset, vertical_offset))

    return padded_image.resize((width, height), resample=resampling_method)


def preprocess_classical_image(
    image_input: ImageInput,
    shared_config: Mapping[str, object],
    classical_config: Mapping[str, object],
) -> Image.Image:
    """Decode, square-pad, and resize one image for classical feature extraction."""
    return _preprocess_spatial_image(
        image_input,
        shared_config,
        classical_config,
        family_name="classical",
    )


def preprocess_cnn_image(
    image_input: ImageInput,
    shared_config: Mapping[str, object],
    cnn_config: Mapping[str, object],
    backbone: str,
) -> np.ndarray:
    """Return one normalized CHW float32 image for the selected CNN backbone."""
    spatial_image = _preprocess_spatial_image(
        image_input,
        shared_config,
        cnn_config,
        family_name="CNN",
    )

    return _normalize_cnn_spatial_image(spatial_image, cnn_config, backbone)


def augment_cnn_training_image(
    spatial_image: Image.Image,
    augmentation_config: Mapping[str, object],
    random_generator: random.Random,
) -> Image.Image:
    """Return one seeded training-only orientation without mutating the input."""
    if spatial_image.mode != "RGB":
        raise ValueError("CNN augmentation input must use RGB mode")
    if spatial_image.width != spatial_image.height:
        raise ValueError("CNN augmentation input must be square")

    augmented_image = spatial_image.copy()
    horizontal_probability = cast(
        float,
        augmentation_config["horizontal_flip_probability"],
    )
    vertical_probability = cast(
        float,
        augmentation_config["vertical_flip_probability"],
    )
    rotation_degrees = cast(
        list[int],
        augmentation_config["rotation_degrees"],
    )

    if random_generator.random() < horizontal_probability:
        augmented_image = ImageOps.mirror(augmented_image)
    if random_generator.random() < vertical_probability:
        augmented_image = ImageOps.flip(augmented_image)

    selected_rotation = random_generator.choice(rotation_degrees)
    try:
        transpose_operation = ROTATION_TRANSPOSE_BY_DEGREES[selected_rotation]
    except KeyError as error:
        raise ValueError(
            f"Unsupported CNN augmentation rotation: {selected_rotation}"
        ) from error
    if transpose_operation is not None:
        augmented_image = augmented_image.transpose(transpose_operation)

    return augmented_image


def _normalize_cnn_spatial_image(
    spatial_image: Image.Image,
    cnn_config: Mapping[str, object],
    backbone: str,
) -> np.ndarray:
    """Normalize one canonical CNN image using its official weight contract."""

    normalization_config = cast(
        Mapping[str, object],
        cnn_config["normalization"],
    )
    normalization_source = cast(str, normalization_config["source"])
    if normalization_source != "torchvision_weight_normalization":
        raise ValueError(
            f"Unsupported CNN normalization source: {normalization_source}"
        )

    weight_identifiers = cast(
        Mapping[str, object],
        normalization_config["weight_identifier_by_backbone"],
    )
    try:
        weight_identifier = cast(str, weight_identifiers[backbone])
    except KeyError as error:
        raise ValueError(f"Unsupported CNN backbone: {backbone}") from error

    try:
        channel_mean, channel_standard_deviation = (
            TORCHVISION_NORMALIZATION_BY_WEIGHT_IDENTIFIER[weight_identifier]
        )
    except KeyError as error:
        raise ValueError(
            f"Unsupported Torchvision weight identifier: {weight_identifier}"
        ) from error

    scaled_pixels = np.asarray(spatial_image, dtype=np.float32) / np.float32(255.0)
    mean = np.asarray(channel_mean, dtype=np.float32)
    standard_deviation = np.asarray(
        channel_standard_deviation,
        dtype=np.float32,
    )
    normalized_pixels = (scaled_pixels - mean) / standard_deviation
    return np.ascontiguousarray(normalized_pixels.transpose(2, 0, 1))


def preprocess_cnn_training_image(
    image_input: ImageInput,
    shared_config: Mapping[str, object],
    cnn_config: Mapping[str, object],
    backbone: str,
    random_generator: random.Random,
) -> np.ndarray:
    """Return one seeded augmented training tensor for the selected backbone."""
    spatial_image = _preprocess_spatial_image(
        image_input,
        shared_config,
        cnn_config,
        family_name="CNN",
    )
    augmentation_config = cast(
        Mapping[str, object],
        cnn_config["augmentation"],
    )
    augmented_image = augment_cnn_training_image(
        spatial_image,
        augmentation_config,
        random_generator,
    )
    return _normalize_cnn_spatial_image(
        augmented_image,
        cnn_config,
        backbone,
    )


def preprocess_cnn_batch(
    image_inputs: Iterable[ImageInput],
    shared_config: Mapping[str, object],
    cnn_config: Mapping[str, object],
    backbone: str,
) -> np.ndarray:
    """Stack canonical deterministic CNN transforms into one NCHW batch."""
    preprocessed_images = [
        preprocess_cnn_image(
            image_input,
            shared_config,
            cnn_config,
            backbone,
        )
        for image_input in image_inputs
    ]
    if not preprocessed_images:
        raise ValueError("CNN batch must contain at least one image")
    return np.ascontiguousarray(np.stack(preprocessed_images, axis=0))


def preprocess_cnn_training_batch(
    image_inputs: Iterable[ImageInput],
    shared_config: Mapping[str, object],
    cnn_config: Mapping[str, object],
    backbone: str,
    random_generator: random.Random,
) -> np.ndarray:
    """Stack seeded training-only CNN transforms into one NCHW batch."""
    preprocessed_images = [
        preprocess_cnn_training_image(
            image_input,
            shared_config,
            cnn_config,
            backbone,
            random_generator,
        )
        for image_input in image_inputs
    ]
    if not preprocessed_images:
        raise ValueError("CNN training batch must contain at least one image")
    return np.ascontiguousarray(np.stack(preprocessed_images, axis=0))


def create_foreground_mask(
    classical_image: Image.Image,
    classical_config: Mapping[str, object],
) -> np.ndarray:
    """Return the shared foreground mask for one canonical classical image."""
    expected_size = (
        cast(int, classical_config["width"]),
        cast(int, classical_config["height"]),
    )
    if classical_image.mode != "RGB":
        raise ValueError("Foreground-mask input must use RGB mode")
    if classical_image.size != expected_size:
        raise ValueError(
            "Foreground-mask input must match the configured classical image size "
            f"{expected_size[0]}x{expected_size[1]}"
        )

    padding_color = np.asarray(
        cast(list[int], classical_config["padding_color"]),
        dtype=np.uint8,
    )
    rgb_pixels = np.asarray(classical_image, dtype=np.uint8)
    return np.any(rgb_pixels != padding_color, axis=2)
