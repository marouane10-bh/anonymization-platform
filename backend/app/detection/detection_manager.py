"""Run the detectors and report, for every category, whether it was really covered."""

import logging
import threading
from collections.abc import Callable, Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from app.core.config import Category, Settings, TextSettings
from app.core.exceptions import ModelUnavailableError
from app.detection.base_detector import BaseDetector, Detection, Image
from app.detection.face_detector import RetinaFaceDetector, YuNetDetector
from app.detection.ner_detector import SensitiveTextClassifier
from app.detection.ocr_engine import PaddleOnnxOcr
from app.detection.plate_detector import PlateDetector
from app.detection.text_detector import TextDetector

logger = logging.getLogger(__name__)

DetectorFactory = Callable[[], BaseDetector]


class CoverageStatus(StrEnum):
    COVERED = "covered"
    NOT_IMPLEMENTED = "not_implemented"
    NOT_ENABLED = "not_enabled"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class Coverage(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    category: Category
    status: CoverageStatus
    model_name: str | None = None
    model_version: str | None = None
    detail: str | None = None


class DetectionOutcome(BaseModel):
    detections: list[Detection]
    coverage: list[Coverage]

    def status_of(self, category: Category) -> CoverageStatus:
        return next(c.status for c in self.coverage if c.category is category)


class DetectionManager:
    """Holds one detector per category, loaded on first use.

    A failed load is not cached: installing the weights fixes the service without a restart.
    """

    def __init__(self, factories: Mapping[Category, DetectorFactory]) -> None:
        self._factories = dict(factories)
        self._loaded: dict[Category, BaseDetector] = {}
        self._lock = threading.Lock()

    def _get(self, category: Category) -> BaseDetector:
        with self._lock:
            if category not in self._loaded:
                self._loaded[category] = self._factories[category]()
            return self._loaded[category]

    def coverage(self, category: Category) -> Coverage:
        """Tell whether a category can be detected, without processing an image."""
        if category not in self._factories:
            return Coverage(
                category=category,
                status=CoverageStatus.NOT_IMPLEMENTED,
                detail="No detector exists for this category in this version",
            )
        try:
            detector = self._get(category)
        except ModelUnavailableError as exc:
            return Coverage(category=category, status=CoverageStatus.UNAVAILABLE, detail=str(exc))
        return Coverage(
            category=category,
            status=CoverageStatus.COVERED,
            model_name=detector.name,
            model_version=detector.version,
        )

    def run(
        self, image: Image, thresholds: Mapping[Category, float], text: TextSettings
    ) -> DetectionOutcome:
        detections: list[Detection] = []
        coverage: list[Coverage] = []
        for category, threshold in thresholds.items():
            state = self.coverage(category)
            if state.status is CoverageStatus.COVERED:
                try:
                    detections += self._get(category).detect(image, threshold, text)
                except Exception as exc:  # one failing detector must not hide the others
                    logger.error(
                        "detector failed category=%s error=%s", category, type(exc).__name__
                    )
                    state = state.model_copy(
                        update={
                            "status": CoverageStatus.FAILED,
                            "detail": f"The detector raised {type(exc).__name__}",
                        }
                    )
            coverage.append(state)
        return DetectionOutcome(detections=detections, coverage=coverage)


def primary_detectors(settings: Settings) -> DetectionManager:
    models, threads = settings.models_dir, settings.onnx_threads
    return DetectionManager(
        {
            Category.FACE: lambda: RetinaFaceDetector(models, threads, settings.face_enlargement),
            Category.LICENSE_PLATE: lambda: PlateDetector(models, threads),
            Category.SENSITIVE_TEXT: lambda: TextDetector(
                PaddleOnnxOcr(models, threads), SensitiveTextClassifier(settings.spacy_models)
            ),
        }
    )


def independent_detectors(settings: Settings) -> DetectionManager:
    """Second opinion, used only by the validator so that it stays independent."""
    return DetectionManager({Category.FACE: lambda: YuNetDetector(settings.models_dir)})
