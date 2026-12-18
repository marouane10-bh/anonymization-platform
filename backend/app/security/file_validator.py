"""Validate untrusted image files from their content, never from their name."""

import io
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image as PilImage
from PIL import ImageOps, UnidentifiedImageError

from app.core.exceptions import InvalidMediaError, MediaTooLargeError
from app.detection.base_detector import Image

ImageFormat = Literal["JPEG", "PNG"]

_SIGNATURES: dict[bytes, ImageFormat] = {b"\xff\xd8\xff": "JPEG", b"\x89PNG\r\n\x1a\n": "PNG"}


@dataclass(frozen=True)
class DecodedImage:
    pixels: Image
    format: ImageFormat


def decode_image(data: bytes, max_bytes: int, max_pixels: int) -> DecodedImage:
    """Decode a JPEG or PNG into upright BGR pixels."""
    if len(data) > max_bytes:
        raise MediaTooLargeError(f"The file exceeds the limit of {max_bytes} bytes")
    detected = next((fmt for magic, fmt in _SIGNATURES.items() if data.startswith(magic)), None)
    if detected is None:
        raise InvalidMediaError("The content is neither a JPEG nor a PNG image")
    try:
        with warnings.catch_warnings():
            # Our own limit, checked below before any pixel is decoded, replaces Pillow's.
            warnings.simplefilter("ignore", PilImage.DecompressionBombWarning)
            source = PilImage.open(io.BytesIO(data), formats=[detected])
        with source:
            if source.width * source.height > max_pixels:
                raise MediaTooLargeError(f"The image exceeds the limit of {max_pixels} pixels")
            if detected == "PNG" and getattr(source, "n_frames", 1) > 1:
                raise InvalidMediaError("Animated PNG images are not supported")
            # Phones store rotated pixels plus an EXIF orientation. The output has no EXIF,
            # so the rotation is applied here; detection also needs upright faces.
            upright = ImageOps.exif_transpose(source)
            pixels = np.asarray(_to_rgb(upright), dtype=np.uint8)
    except InvalidMediaError:
        raise
    except PilImage.DecompressionBombError as exc:
        raise MediaTooLargeError("The image dimensions are too large") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError) as exc:
        raise InvalidMediaError("The image is corrupted or truncated") from exc
    return DecodedImage(np.ascontiguousarray(pixels[:, :, ::-1]), detected)


def _to_rgb(image: PilImage.Image) -> PilImage.Image:
    if image.mode.startswith("I"):  # 16-bit grayscale PNG
        wide = np.asarray(image).astype(np.uint32)
        return PilImage.fromarray((wide >> 8).clip(0, 255).astype(np.uint8)).convert("RGB")
    if image.has_transparency_data:
        # Transparent pixels may hide a picture. Flatten on white: what is kept is what is seen.
        rgba = image.convert("RGBA")
        return PilImage.alpha_composite(
            PilImage.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba
        ).convert("RGB")
    return image.convert("RGB")
