"""Gaussian blur."""

import cv2
import numpy as np

from app.detection.base_detector import Image


def gaussian_blur(region: Image, strength: float) -> Image:
    """Blur with a sigma proportional to the region, so that large faces are hidden as well.

    Only the region's own pixels are used: its surroundings never leak in, nor out.
    """
    sigma = max(1.0, strength * max(region.shape[:2]))
    return np.asarray(cv2.GaussianBlur(region, (0, 0), sigma), dtype=np.uint8)
