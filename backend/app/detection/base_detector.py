"""Common interface and output structure shared by every detector."""

from abc import ABC, abstractmethod
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Category, TextSettings

# BGR, uint8, shape (height, width, 3): the OpenCV convention, used across the code base.
Image = NDArray[np.uint8]
# Integer pixels [x_min, y_min, x_max, y_max]; the max side is exclusive.
BBox = tuple[int, int, int, int]


class Detection(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    type: Category
    # Kind of sensitive element ("email", "person"), never its content.
    label: str | None = None
    bbox: BBox
    confidence: Annotated[float, Field(ge=0, le=1)]
    model_name: str
    model_version: str


class BaseDetector(ABC):
    """A detector of one category. The constructor raises ModelUnavailableError if unusable."""

    category: Category
    name: str
    version: str

    @abstractmethod
    def detect(
        self, image: Image, threshold: float, text: TextSettings | None = None
    ) -> list[Detection]:
        """Return every detection whose confidence is at least `threshold`.

        `text` holds the patterns of the policy; only text detectors use it.
        """

    def _to_detections(
        self, boxes: NDArray[np.floating], scores: NDArray[np.floating], image: Image
    ) -> list[Detection]:
        """Round boxes outwards, clip them to the image and drop the empty ones."""
        height, width = image.shape[:2]
        detections = []
        for (x0, y0, x1, y1), score in zip(boxes.tolist(), scores.tolist(), strict=True):
            bbox = (
                max(0, int(np.floor(x0))),
                max(0, int(np.floor(y0))),
                min(width, int(np.ceil(x1))),
                min(height, int(np.ceil(y1))),
            )
            if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                detections.append(
                    Detection(
                        type=self.category,
                        bbox=bbox,
                        confidence=min(1.0, max(0.0, score)),
                        model_name=self.name,
                        model_version=self.version,
                    )
                )
        return detections
