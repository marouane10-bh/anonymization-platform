"""Write images without metadata, and check that none is left."""

import io

from PIL import Image as PilImage

from app.core.exceptions import AnonymizationError
from app.detection.base_detector import Image
from app.security.file_validator import ImageFormat

# Keys that describe the encoding itself and carry nothing about the subject or the device.
_TECHNICAL_KEYS = {"jfif", "jfif_version", "jfif_unit", "jfif_density", "dpi"}


def encode_clean(pixels: Image, image_format: ImageFormat) -> bytes:
    """Encode from raw pixels only, so EXIF, GPS, XMP, comments and thumbnails cannot survive."""
    buffer = io.BytesIO()
    image = PilImage.fromarray(pixels[:, :, ::-1])
    if image_format == "JPEG":
        image.save(buffer, "JPEG", quality=95, subsampling=0)
    else:
        image.save(buffer, "PNG")
    data = buffer.getvalue()
    if leftover := find_metadata(data):
        raise AnonymizationError(f"Unexpected metadata in the output: {sorted(leftover)}")
    return data


def find_metadata(data: bytes) -> set[str]:
    """Names (never values) of the metadata blocks present in an encoded image."""
    with PilImage.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as image:
        image.load()
        found = {str(key) for key in image.info if key not in _TECHNICAL_KEYS}
        if image.getexif():
            found.add("exif")
    return found
