"""OCR with the PP-OCRv5 models of PaddleOCR, run by ONNX Runtime.

Two networks: the first one finds lines of text, the second one reads each line. The position
of every character is known from the second network, which gives one box per word.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from app.core.exceptions import ModelUnavailableError
from app.detection.base_detector import Image
from app.detection.model_store import resolve_model
from app.detection.text_detector import Word

Floats = NDArray[np.float32]

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MIN_SIDE, _MAX_SIDE = 736, 2560
_PIXEL_THRESHOLD = 0.3
_LINE_THRESHOLD = 0.5
_UNCLIP = 1.8
_LINE_HEIGHT = 48
_MAX_LINE_WIDTH = 3200


@dataclass(frozen=True)
class _Character:
    value: str
    position: float  # from 0 to 1 along the line
    score: float


class PaddleOnnxOcr:
    name = "pp_ocrv5"

    def __init__(self, models_dir: Path, threads: int = 0) -> None:
        detection, entry = resolve_model(models_dir, "pp_ocrv5_det")
        recognition, _ = resolve_model(models_dir, "pp_ocrv5_latin_rec")
        self.version = entry.version
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.enable_cpu_mem_arena = False
        try:
            self._detector, self._reader = (
                ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                for path in (detection, recognition)
            )
            characters = self._reader.get_modelmeta().custom_metadata_map["character"]
        except Exception as exc:
            raise ModelUnavailableError("ONNX Runtime cannot load the OCR models") from exc
        # Class 0 is the CTC blank; the space comes last.
        self._alphabet = ["", *characters.split("\n"), " "]
        classes = self._reader.get_outputs()[0].shape[2]
        if isinstance(classes, int) and classes != len(self._alphabet):
            self._alphabet = ["", *characters.splitlines(), " "]
            if classes != len(self._alphabet):
                raise ModelUnavailableError("The OCR alphabet does not match its model")

    def read(self, image: Image) -> list[Word]:
        words = []
        for corners in self._find_lines(image):
            words += self._read_line(image, corners)
        return words

    def _find_lines(self, image: Image) -> list[Floats]:
        """Corners of each line: top left, top right, bottom right, bottom left."""
        height, width = image.shape[:2]
        scale = max(1.0, _MIN_SIDE / min(height, width))
        scale = min(scale, _MAX_SIDE / max(height, width))
        size = (
            max(32, round(width * scale / 32) * 32),
            max(32, round(height * scale / 32) * 32),
        )
        resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
        blob = ((resized / 255 - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)
        heat = np.asarray(self._detector.run(None, {"x": blob})[0])[0, 0]
        mask = (heat > _PIXEL_THRESHOLD).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        ratio = np.array([width / size[0], height / size[1]], dtype=np.float32)
        lines = []
        for contour in contours:
            (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
            if min(w, h) < 3:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            inside = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(inside, [contour - np.array([x, y])], -1, 1, -1)
            if float(heat[y : y + bh, x : x + bw][inside > 0].mean()) < _LINE_THRESHOLD:
                continue
            # The network predicts shrunken lines: grow them back.
            grow = w * h * _UNCLIP / (2 * (w + h)) * 2
            box = cv2.boxPoints(((cx, cy), (w + grow, h + grow), angle))
            lines.append(_order(np.asarray(box, dtype=np.float32) * ratio))
        return lines

    def _read_line(self, image: Image, corners: Floats) -> list[Word]:
        width = float(np.linalg.norm(corners[1] - corners[0]))
        height = float(np.linalg.norm(corners[3] - corners[0]))
        if width < 2 or height < 2:
            return []
        target = min(_MAX_LINE_WIDTH, max(_LINE_HEIGHT, round(width * _LINE_HEIGHT / height)))
        destination = np.array(
            [[0, 0], [target, 0], [target, _LINE_HEIGHT], [0, _LINE_HEIGHT]], dtype=np.float32
        )
        transform = cv2.getPerspectiveTransform(corners, destination)
        line = cv2.warpPerspective(
            image, transform, (target, _LINE_HEIGHT), borderMode=cv2.BORDER_REPLICATE
        )
        blob = (line.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        steps = np.asarray(self._reader.run(None, {"x": blob})[0])[0]
        characters = self._decode(steps)
        words = []
        for group in _split(characters):
            # A character is about as wide as the distance between its neighbors.
            spacing = (
                (group[-1].position - group[0].position) / (len(group) - 1)
                if len(group) > 1
                else _LINE_HEIGHT / 2 / target
            )
            start = max(0.0, group[0].position - 0.8 * spacing)
            end = min(1.0, group[-1].position + 0.8 * spacing)
            words.append(
                Word(
                    text="".join(c.value for c in group),
                    bbox=_bounds(corners, start, end),
                    score=float(np.mean([c.score for c in group])),
                )
            )
        return words

    def _decode(self, steps: Floats) -> list[_Character]:
        """Greedy CTC decoding: merge repetitions, drop blanks."""
        best = steps.argmax(axis=1)
        characters = []
        start = 0
        for end in range(1, len(best) + 1):
            if end < len(best) and best[end] == best[start]:
                continue
            if best[start] != 0:
                characters.append(
                    _Character(
                        self._alphabet[int(best[start])],
                        (start + end) / 2 / len(best),
                        float(steps[start:end, best[start]].max()),
                    )
                )
            start = end
        return characters


def _split(characters: list[_Character]) -> list[list[_Character]]:
    words: list[list[_Character]] = [[]]
    for character in characters:
        if character.value.isspace():
            words.append([])
        else:
            words[-1].append(character)
    return [word for word in words if word]


def _order(box: Floats) -> Floats:
    """Corners in reading order, assuming text that runs along its longest side."""
    center = box.mean(axis=0)
    angles = np.arctan2(box[:, 1] - center[1], box[:, 0] - center[0])
    ordered = box[np.argsort(angles)]  # clockwise, from the top left
    width = np.linalg.norm(ordered[1] - ordered[0])
    height = np.linalg.norm(ordered[3] - ordered[0])
    if height > 1.5 * width:
        ordered = np.roll(ordered, -1, axis=0)
    return ordered.astype(np.float32)


def _bounds(corners: Floats, start: float, end: float) -> tuple[int, int, int, int]:
    """Upright box around a part of a line."""
    top, bottom = corners[1] - corners[0], corners[2] - corners[3]
    points = np.array(
        [
            corners[0] + top * start,
            corners[0] + top * end,
            corners[3] + bottom * start,
            corners[3] + bottom * end,
        ]
    )
    low, high = np.floor(points.min(axis=0)), np.ceil(points.max(axis=0))
    return int(low[0]), int(low[1]), int(high[0]), int(high[1])
