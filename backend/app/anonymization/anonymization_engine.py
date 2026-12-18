"""Apply anonymization methods to regions of an image."""

from collections.abc import Sequence
from dataclasses import dataclass

from app.anonymization.blur import gaussian_blur
from app.anonymization.pixelate import pixelate
from app.anonymization.redact import black_box
from app.core.config import AnonymizationSettings, Method
from app.detection.base_detector import BBox, Image

# From the weakest to the strongest.
_ORDER = (Method.GAUSSIAN_BLUR, Method.PIXELATION, Method.BLACK_BOX)


@dataclass(frozen=True)
class Region:
    bbox: BBox  # margin already included
    method: Method


class AnonymizationEngine:
    def __init__(self, settings: AnonymizationSettings) -> None:
        self._settings = settings

    def apply(self, image: Image, regions: Sequence[Region]) -> Image:
        """Return an anonymized copy; pixels outside the regions are unchanged.

        Overlapping regions are treated one after the other on the current result, the
        strongest method last. Each step only reads treated pixels, so an overlap can never
        bring original content back.
        """
        output = image.copy()
        for region in sorted(regions, key=lambda r: _ORDER.index(r.method)):
            x0, y0, x1, y1 = region.bbox
            output[y0:y1, x0:x1] = self._treat(output[y0:y1, x0:x1], region.method)
        return output

    def _treat(self, pixels: Image, method: Method) -> Image:
        match method:
            case Method.GAUSSIAN_BLUR:
                return gaussian_blur(pixels, self._settings.blur_strength)
            case Method.PIXELATION:
                return pixelate(pixels, self._settings.pixelation_blocks)
            case Method.BLACK_BOX:
                return black_box(pixels)
