"""Black rectangle."""

import numpy as np

from app.detection.base_detector import Image


def black_box(region: Image) -> Image:
    """The only method of the three that keeps no information about the original pixels."""
    return np.zeros_like(region)
