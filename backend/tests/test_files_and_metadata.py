import io
import struct
import zlib
from collections.abc import Callable

import numpy as np
import pytest
from PIL import Image as PilImage
from PIL.PngImagePlugin import PngInfo

from app.core.exceptions import InvalidMediaError, MediaTooLargeError
from app.detection.base_detector import Image
from app.security.file_validator import decode_image
from app.security.metadata_cleaner import encode_clean, find_metadata

LIMITS = (10_000_000, 1_000_000)
OWNER = "Private Owner"


def test_png_round_trip_is_exact(noise: Image, encode: Callable[..., bytes]) -> None:
    decoded = decode_image(encode(noise), *LIMITS)
    assert decoded.format == "PNG"
    assert np.array_equal(decoded.pixels, noise)


@pytest.mark.parametrize("content", [b"", b"hello", b"GIF89a" + bytes(50), b"%PDF-1.7"])
def test_other_content_is_rejected(content: bytes) -> None:
    with pytest.raises(InvalidMediaError):
        decode_image(content, *LIMITS)


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
def test_truncated_file_is_rejected(
    noise: Image, encode: Callable[..., bytes], image_format: str
) -> None:
    content = encode(noise, image_format)
    for size in (12, len(content) // 2):
        with pytest.raises(InvalidMediaError):
            decode_image(content[:size], *LIMITS)


def test_size_limits(noise: Image, encode: Callable[..., bytes]) -> None:
    content = encode(noise)
    with pytest.raises(MediaTooLargeError):
        decode_image(content, len(content) - 1, 1_000_000)
    with pytest.raises(MediaTooLargeError):
        decode_image(content, len(content), 200 * 300 - 1)


def test_decompression_bomb_is_rejected_from_its_header() -> None:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    header = struct.pack(">IIBBBBB", 60_000, 60_000, 8, 2, 0, 0, 0)
    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")
    with pytest.raises(MediaTooLargeError):
        decode_image(bomb, *LIMITS)


def test_animated_png_is_rejected(noise: Image) -> None:
    buffer = io.BytesIO()
    frames = [PilImage.fromarray(noise), PilImage.fromarray(255 - noise)]
    frames[0].save(buffer, "PNG", save_all=True, append_images=frames[1:])
    with pytest.raises(InvalidMediaError, match="Animated"):
        decode_image(buffer.getvalue(), *LIMITS)


def test_exif_orientation_is_applied(noise: Image, encode: Callable[..., bytes]) -> None:
    exif = PilImage.Exif()
    exif[0x0112] = 6  # stored rotated by 90 degrees
    decoded = decode_image(encode(noise, "JPEG", exif=exif, quality=100), *LIMITS)
    assert decoded.pixels.shape == (300, 200, 3)


def test_pixels_hidden_by_transparency_are_discarded(noise: Image) -> None:
    alpha = np.zeros((*noise.shape[:2], 1), dtype=np.uint8)
    buffer = io.BytesIO()
    PilImage.fromarray(np.concatenate([noise, alpha], axis=2)).save(buffer, "PNG")
    assert (decode_image(buffer.getvalue(), *LIMITS).pixels == 255).all()


@pytest.mark.parametrize("mode", ["L", "1", "P", "LA", "I;16"])
def test_other_color_modes_are_converted(mode: str) -> None:
    gray = np.tile(np.arange(0, 250, 5, dtype=np.uint8), (20, 1))
    if mode == "I;16":
        source = PilImage.fromarray(gray.astype(np.uint16) * 257)
    else:
        source = PilImage.fromarray(gray).convert(mode)
    buffer = io.BytesIO()
    source.save(buffer, "PNG")
    pixels = decode_image(buffer.getvalue(), *LIMITS).pixels
    assert pixels.shape == (20, 50, 3)
    if mode != "1":
        assert np.abs(pixels[:, :, 0].astype(int) - gray).max() <= 3


def test_all_metadata_is_removed(noise: Image, encode: Callable[..., bytes]) -> None:
    exif = PilImage.Exif()
    exif[0x013B] = OWNER  # artist
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = "N", (33.0, 58.0, 48.0)
    jpeg = encode(noise, "JPEG", exif=exif, comment=OWNER.encode())
    text = PngInfo()
    text.add_text("Author", OWNER)
    png = encode(noise, "PNG", pnginfo=text, exif=exif)

    for content in (jpeg, png):
        assert OWNER.encode() in content
        assert "exif" in find_metadata(content)
        decoded = decode_image(content, *LIMITS)
        cleaned = encode_clean(decoded.pixels, decoded.format)
        assert find_metadata(cleaned) == set()
        assert OWNER.encode() not in cleaned
        assert b"Exif" not in cleaned
