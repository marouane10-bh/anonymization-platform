"""Sensitive text: OCR finds the words, the classifier tells which ones are sensitive.

Recognized text only lives in memory during `detect`. It never reaches a result, log or error.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.core.config import Category, TextSettings
from app.detection.base_detector import BaseDetector, BBox, Detection, Image
from app.detection.ner_detector import SensitiveSpan, SensitiveTextClassifier


@dataclass(frozen=True)
class Word:
    """A word or, when the engine does not split lines, several words."""

    text: str
    bbox: BBox
    score: float


class OcrEngine(Protocol):
    name: str
    version: str

    def read(self, image: Image) -> list[Word]: ...


class TextDetector(BaseDetector):
    category = Category.SENSITIVE_TEXT

    def __init__(self, engine: OcrEngine, classifier: SensitiveTextClassifier) -> None:
        self._engine = engine
        self._classifier = classifier
        self.name = engine.name
        self.version = f"{engine.version}+{classifier.version}"

    def detect(
        self, image: Image, threshold: float, text: TextSettings | None = None
    ) -> list[Detection]:
        settings = text or TextSettings()
        height, width = image.shape[:2]
        words = [w for w in self._engine.read(image) if w.score >= settings.min_ocr_score]
        detections = []
        for row in group_rows(words):
            content = " ".join(word.text for word in row)
            for span in _without_nested(self._classifier.classify(content, settings)):
                located = _locate(span, row)
                if located is None:
                    continue
                (x0, y0, x1, y1), score = located
                bbox = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
                confidence = round(score * span.confidence, 4)
                if confidence >= threshold and bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                    detections.append(
                        Detection(
                            type=self.category,
                            label=span.label,
                            bbox=bbox,
                            confidence=confidence,
                            model_name=self.name,
                            model_version=self.version,
                        )
                    )
        return detections


def group_rows(words: Sequence[Word]) -> list[list[Word]]:
    """Put words side by side in the same row, so that "Name:" meets its value.

    Rows are cut at wide gaps: distant columns are unrelated, and joining them would create
    sentences that do not exist.
    """
    rows: list[list[Word]] = []
    for word in sorted(words, key=lambda w: w.bbox[1] + w.bbox[3]):
        center = (word.bbox[1] + word.bbox[3]) / 2
        for row in reversed(rows):
            top = sum(w.bbox[1] for w in row) / len(row)
            bottom = sum(w.bbox[3] for w in row) / len(row)
            if top < center < bottom:
                row.append(word)
                break
        else:
            rows.append([word])
    pieces = []
    for row in rows:
        row.sort(key=lambda w: w.bbox[0])
        piece = [row[0]]
        for previous, word in itertools.pairwise(row):
            line_height = previous.bbox[3] - previous.bbox[1]
            if word.bbox[0] - previous.bbox[2] > 12 * line_height:
                pieces.append(piece)
                piece = []
            piece.append(word)
        pieces.append(piece)
    return pieces


def _without_nested(spans: list[SensitiveSpan]) -> list[SensitiveSpan]:
    """One element found by several rules is reported once, under the most confident rule."""
    kept: list[SensitiveSpan] = []
    for span in sorted(spans, key=lambda s: (-s.confidence, s.start - s.end)):
        if not any(k.start <= span.start and span.end <= k.end for k in kept):
            kept.append(span)
    return kept


def _locate(span: SensitiveSpan, row: Sequence[Word]) -> tuple[BBox, float] | None:
    """Box of the characters [start, end) of the row, and the lowest OCR score involved."""
    boxes, scores = [], []
    offset = 0
    for word in row:
        start, end = max(0, span.start - offset), min(len(word.text), span.end - offset)
        offset += len(word.text) + 1
        if start >= end:
            continue
        x0, y0, x1, y1 = word.bbox
        if " " in word.text.strip():
            # A whole line: estimate the position from the characters, one extra on each side.
            step = (x1 - x0) / len(word.text)
            x0, x1 = (
                int(x0 + step * max(0, start - 1)),
                int(x0 + step * min(len(word.text), end + 1)) + 1,
            )
        boxes.append((x0, y0, x1, y1))
        scores.append(word.score)
    if not boxes:
        return None
    union = (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )
    return union, min(scores)
