"""Pixelation."""

import cv2
import numpy as np

from app.detection.base_detector import Image


def pixelate(region: Image, blocks: int) -> Image:
    """Replace the region by a mosaic of averages, with `blocks` cells on its longest side."""
    height, width = region.shape[:2]
    cell = max(height, width) / blocks
    grid = (max(1, round(width / cell)), max(1, round(height / cell)))
    if grid[0] >= width or grid[1] >= height:
        # Smaller than the mosaic itself: averaging would leave the pixels intact.
        grid = (1, 1)
    small = cv2.resize(region, grid, interpolation=cv2.INTER_AREA)
    mosaic = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    return np.asarray(mosaic, dtype=np.uint8)
