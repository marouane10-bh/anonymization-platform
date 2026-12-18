"""Box geometry: overlaps, duplicate suppression, tiling."""

import numpy as np
from numpy.typing import NDArray

from app.detection.base_detector import BBox

Floats = NDArray[np.float64]


def area(box: BBox) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection(a: BBox, b: BBox) -> int:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def expand(box: BBox, margin: float, width: int, height: int) -> BBox:
    """Grow a box by `margin` times its size on each side, within the image."""
    dx = int(np.ceil((box[2] - box[0]) * margin))
    dy = int(np.ceil((box[3] - box[1]) * margin))
    return (
        max(0, box[0] - dx),
        max(0, box[1] - dy),
        min(width, box[2] + dx),
        min(height, box[3] + dy),
    )


def suppress_duplicates(
    boxes: Floats, scores: Floats, iou_threshold: float = 0.4, containment: float = 0.9
) -> list[int]:
    """Non-maximum suppression; returns the indices to keep, best score first.

    A box is also dropped when it lies almost entirely inside a better-scored one, which is
    what a face cut by a tile border produces. The reverse is kept: dropping a large box
    because of a small one inside it would leave sensitive pixels uncovered.
    """
    areas = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        best, rest = int(order[0]), order[1:]
        keep.append(best)
        low = np.maximum(boxes[best, :2], boxes[rest, :2])
        high = np.minimum(boxes[best, 2:], boxes[rest, 2:])
        inter = np.prod(np.clip(high - low, 0, None), axis=1)
        iou = inter / np.maximum(areas[best] + areas[rest] - inter, 1e-9)
        inside = inter / np.maximum(areas[rest], 1e-9)
        order = rest[(iou <= iou_threshold) & (inside < containment)]
    return keep


def tiles(width: int, height: int, size: int, overlap: int) -> list[BBox]:
    """Cover an image with overlapping tiles no larger than `size`."""

    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        return [*range(0, length - size, size - overlap), length - size]

    return [
        (x, y, min(width, x + size), min(height, y + size))
        for y in starts(height)
        for x in starts(width)
    ]
