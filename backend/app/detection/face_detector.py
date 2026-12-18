"""Face detectors: RetinaFace (primary) and YuNet (independent, used for validation)."""

import math
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from app.core.config import Category, TextSettings
from app.core.exceptions import ModelUnavailableError
from app.detection.base_detector import BaseDetector, Detection, Image
from app.detection.geometry import Floats, suppress_duplicates, tiles
from app.detection.model_store import resolve_model

Raw = tuple[Floats, Floats]  # boxes (n, 4) and scores (n,)


class TiledDetector(BaseDetector):
    """Runs a detector on the whole image, plus native-resolution tiles when it is large.

    The whole image is downscaled to `max_side`, which handles large faces but would shrink
    small ones below what the model can see. Tiles recover those.
    """

    max_side: int
    overlap: int

    def _infer(self, image: Image, threshold: float) -> Raw:
        raise NotImplementedError

    def detect(
        self, image: Image, threshold: float, text: TextSettings | None = None
    ) -> list[Detection]:
        height, width = image.shape[:2]
        scale = min(1.0, self.max_side / max(height, width))
        if scale < 1.0:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            reduced = np.asarray(
                cv2.resize(image, size, interpolation=cv2.INTER_AREA), dtype=np.uint8
            )
            boxes, scores = self._infer(reduced, threshold)
            ratio = np.array([width / size[0], height / size[1]] * 2)
            found = [(boxes * ratio, scores)]
            for x0, y0, x1, y1 in tiles(width, height, self.max_side, self.overlap):
                boxes, scores = self._infer(np.ascontiguousarray(image[y0:y1, x0:x1]), threshold)
                found.append((boxes + np.array([x0, y0, x0, y0]), scores))
        else:
            found = [self._infer(image, threshold)]
        all_boxes = np.concatenate([boxes for boxes, _ in found])
        all_scores = np.concatenate([scores for _, scores in found])
        keep = suppress_duplicates(all_boxes, all_scores)
        return self._to_detections(all_boxes[keep], all_scores[keep], image)


class RetinaFaceDetector(TiledDetector):
    """RetinaFace exported to ONNX by github.com/yakhyo/retinaface-pytorch."""

    category = Category.FACE
    name = "retinaface_r34"
    max_side = 1280
    overlap = 256

    # Anchor settings of the exported network (upstream config.py).
    _STEPS = (8, 16, 32)
    _MIN_SIZES = ((16, 32), (64, 128), (256, 512))
    _VARIANCE = (0.1, 0.2)
    _BGR_MEAN = (104.0, 117.0, 123.0)

    def __init__(self, models_dir: Path, threads: int = 0, enlargement: float = 1.0) -> None:
        path, entry = resolve_model(models_dir, self.name)
        self.version = entry.version
        self._enlargement = enlargement
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # Input sizes vary: the arena would keep the memory of the largest image forever.
        options.enable_cpu_mem_arena = False
        try:
            self._session = ort.InferenceSession(
                str(path), options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # ONNX Runtime has no common public base exception
            raise ModelUnavailableError(f"ONNX Runtime cannot load '{self.name}'") from exc

    def detect(
        self, image: Image, threshold: float, text: TextSettings | None = None
    ) -> list[Detection]:
        if self._enlargement == 1.0:
            return super().detect(image, threshold)
        enlarged = cv2.resize(
            image, None, fx=self._enlargement, fy=self._enlargement, interpolation=cv2.INTER_LINEAR
        )
        found = super().detect(np.asarray(enlarged, dtype=np.uint8), threshold)
        boxes = np.array([d.bbox for d in found], dtype=np.float64).reshape(-1, 4)
        scores = np.array([d.confidence for d in found], dtype=np.float64)
        return self._to_detections(boxes / self._enlargement, scores, image)

    def _infer(self, image: Image, threshold: float) -> Raw:
        blob = image.astype(np.float32) - np.array(self._BGR_MEAN, dtype=np.float32)
        loc, conf, _ = self._session.run(None, {"input": blob.transpose(2, 0, 1)[None]})
        scores = conf[0, :, 1].astype(np.float64)
        selected = scores >= threshold
        anchors = self._anchors(image.shape[0], image.shape[1])[selected]
        offsets = loc[0][selected].astype(np.float64)
        centers = anchors[:, :2] + offsets[:, :2] * self._VARIANCE[0] * anchors[:, 2:]
        sizes = anchors[:, 2:] * np.exp(offsets[:, 2:] * self._VARIANCE[1])
        boxes = np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1)
        return boxes, scores[selected]

    @classmethod
    def _anchors(cls, height: int, width: int) -> Floats:
        """Anchor boxes as (center x, center y, width, height), in pixels."""
        levels = []
        for step, min_sizes in zip(cls._STEPS, cls._MIN_SIZES, strict=True):
            rows, cols = np.mgrid[: math.ceil(height / step), : math.ceil(width / step)]
            centers = np.stack([(cols + 0.5) * step, (rows + 0.5) * step], axis=-1)
            per_size = [
                np.concatenate([centers, np.full_like(centers, size)], axis=-1)
                for size in min_sizes
            ]
            levels.append(np.stack(per_size, axis=2).reshape(-1, 4))
        return np.concatenate(levels)


class YuNetDetector(TiledDetector):
    """YuNet, from the OpenCV model zoo. Different architecture and authors than RetinaFace."""

    category = Category.FACE
    name = "yunet"
    # YuNet is documented for faces of about 10 to 300 pixels, hence the smaller working size.
    max_side = 800
    overlap = 160

    def __init__(self, models_dir: Path) -> None:
        path, entry = resolve_model(models_dir, self.name)
        self.version = entry.version
        # cv2 detectors hold per-call state (input size), so calls are serialized.
        self._lock = threading.Lock()
        try:
            self._net = cv2.FaceDetectorYN.create(str(path), "", (320, 320))
        except cv2.error as exc:
            raise ModelUnavailableError(f"OpenCV cannot load '{self.name}'") from exc

    def _infer(self, image: Image, threshold: float) -> Raw:
        with self._lock:
            self._net.setInputSize((image.shape[1], image.shape[0]))
            self._net.setScoreThreshold(threshold)
            faces = self._net.detect(image)[1]
        if faces is None:
            return np.empty((0, 4)), np.empty(0)
        rows = np.asarray(faces, dtype=np.float64)
        boxes = np.concatenate([rows[:, :2], rows[:, :2] + rows[:, 2:4]], axis=1)
        return boxes, rows[:, 14]
