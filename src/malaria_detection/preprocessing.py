from collections.abc import Mapping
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


def preprocess_classical_image(
    image_input: ImageInput,
    shared_config: Mapping[str, object],
    classical_config: Mapping[str, object],
) -> Image.Image:
    """Decode, square-pad, and resize one image for classical feature extraction."""
    decoded_image = decode_image(image_input, shared_config)
    width = cast(int, classical_config["width"])
    height = cast(int, classical_config["height"])
    interpolation_name = cast(str, classical_config["resize_interpolation"])
    padding_mode = cast(str, classical_config["padding_mode"])
    padding_color = tuple(cast(list[int], classical_config["padding_color"]))

    try:
        resampling_method = RESAMPLING_METHODS[interpolation_name]
    except KeyError as error:
        raise ValueError(
            f"Unsupported classical resize interpolation: {interpolation_name}"
        ) from error

    if padding_mode != "center_square":
        raise ValueError(f"Unsupported classical padding mode: {padding_mode}")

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
