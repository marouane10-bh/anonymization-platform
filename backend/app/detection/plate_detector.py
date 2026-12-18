"""License plate detector: YOLOv9 from github.com/ankandrew/open-image-models (MIT).

It locates plates and does not read them.
"""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from app.core.config import Category
from app.core.exceptions import ModelUnavailableError
from app.detection.base_detector import Image
from app.detection.face_detector import Raw, TiledDetector
from app.detection.model_store import resolve_model

_PADDING = 114


class PlateDetector(TiledDetector):
    category = Category.LICENSE_PLATE
    name = "yolov9_plates"
    max_side = 1280
    overlap = 256

    def __init__(self, models_dir: Path, threads: int = 0) -> None:
        path, entry = resolve_model(models_dir, self.name)
        self.version = entry.version
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        try:
            self._session = ort.InferenceSession(
                str(path), options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise ModelUnavailableError(f"ONNX Runtime cannot load '{self.name}'") from exc
        self._input = self._session.get_inputs()[0]
        self._size = int(self._input.shape[2])

    def _infer(self, image: Image, threshold: float) -> Raw:
        """The network has a fixed square input: resize, then center on a gray background."""
        height, width = image.shape[:2]
        scale = self._size / max(height, width)
        new = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = cv2.resize(image, new, interpolation=cv2.INTER_LINEAR)
        left, top = (self._size - new[0]) // 2, (self._size - new[1]) // 2
        canvas = np.full((self._size, self._size, 3), _PADDING, np.uint8)
        canvas[top : top + new[1], left : left + new[0]] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        # One row per detection: batch, x0, y0, x1, y1, class, score.
        rows = np.asarray(self._session.run(None, {self._input.name: blob})[0], dtype=np.float64)
        rows = rows.reshape(-1, 7)
        rows = rows[rows[:, 6] >= threshold]
        boxes = (rows[:, 1:5] - np.array([left, top, left, top])) / np.array(
            [new[0] / width, new[1] / height] * 2
        )
        return boxes, rows[:, 6]
