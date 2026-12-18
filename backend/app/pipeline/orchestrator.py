"""Image and video pipelines: decode, detect, decide, anonymize, encode, validate."""

import hashlib
import logging
import tempfile
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from app.anonymization.anonymization_engine import AnonymizationEngine, Region
from app.core.config import Category, CategoryPolicy, Policy, Settings
from app.core.exceptions import InvalidMediaError, RequiredDetectorUnavailableError
from app.detection.base_detector import BBox
from app.detection.detection_manager import (
    Coverage,
    CoverageStatus,
    DetectionManager,
    independent_detectors,
    primary_detectors,
)
from app.pipeline.decision_engine import Decision, decide
from app.pipeline.validator import ValidationResult, Validator
from app.security.file_validator import DecodedImage, decode_image
from app.security.metadata_cleaner import encode_clean
from app.video.frame_extractor import check_limits, probe
from app.video.video_processor import TimedRegion, VideoProcessor

logger = logging.getLogger(__name__)

Progress = Callable[[float], None]


class CategoryStatistics(BaseModel):
    detected: int
    anonymized: int
    uncertain: int
    min_confidence: float
    mean_confidence: float


class VideoDetails(BaseModel):
    fps: float
    frames: int
    duration_seconds: float
    audio_preserved: bool


class ProcessingReport(BaseModel):
    """Describes a processing run. Contains no file name, picture or extracted text."""

    processing_id: str
    created_at: datetime
    kind: str
    input_format: str
    width: int
    height: int
    video: VideoDetails | None = None
    policy_version: str
    policy_sha256: str
    rules: dict[Category, CategoryPolicy]
    coverage: list[Coverage]
    statistics: dict[Category, CategoryStatistics]
    decisions: list[Decision]
    manual_corrections: int = 0
    warnings: list[str] = []
    validation: ValidationResult
    original_sha256: str
    anonymized_sha256: str
    duration_ms: int


@dataclass(frozen=True)
class ImageResult:
    report: ProcessingReport
    data: bytes


@dataclass(frozen=True)
class ManualRegion:
    """A region added by a reviewer. `start` and `end` are seconds, for videos only."""

    category: Category
    bbox: BBox
    start: float | None = None
    end: float | None = None


def summarize(decisions: Sequence[Decision]) -> dict[Category, CategoryStatistics]:
    groups: dict[Category, list[Decision]] = defaultdict(list)
    for decision in decisions:
        groups[decision.detection.type].append(decision)
    return {
        category: CategoryStatistics(
            detected=len(group),
            anonymized=sum(d.anonymize for d in group),
            uncertain=sum(d.needs_review for d in group),
            min_confidence=round(min(d.detection.confidence for d in group), 4),
            mean_confidence=round(sum(d.detection.confidence for d in group) / len(group), 4),
        )
        for category, group in groups.items()
    }


def sha256_path(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Pipeline:
    def __init__(
        self, settings: Settings, primary: DetectionManager, independent: DetectionManager
    ) -> None:
        self._settings = settings
        self._primary = primary
        self._validator = Validator(primary, independent)
        self._video = VideoProcessor(primary, independent)

    @classmethod
    def from_settings(cls, settings: Settings) -> "Pipeline":
        return cls(settings, primary_detectors(settings), independent_detectors(settings))

    def coverage(self, policy: Policy) -> list[Coverage]:
        return [self._primary.coverage(category) for category in policy.categories]

    # Images

    def process_image(
        self, data: bytes, policy: Policy, processing_id: str | None = None
    ) -> ImageResult:
        started = time.perf_counter()
        source = self._decode(data)
        height, width = source.pixels.shape[:2]
        outcome = self._primary.run(
            source.pixels,
            {c: rule.detection_floor for c, rule in policy.categories.items()},
            policy.text,
        )
        _require(policy, outcome.coverage, list(policy.categories))
        decisions = decide(outcome.detections, policy, width, height)
        regions = [Region(d.region, d.method) for d in decisions if d.method is not None]
        encoded, validation = self._treat_image(source, regions, decisions, policy)
        report = ProcessingReport(
            processing_id=processing_id or str(uuid.uuid4()),
            created_at=datetime.now(UTC),
            kind="image",
            input_format=source.format,
            width=width,
            height=height,
            policy_version=policy.version,
            policy_sha256=policy.digest,
            rules=policy.categories,
            coverage=outcome.coverage,
            statistics=summarize(decisions),
            decisions=decisions,
            validation=validation,
            original_sha256=hashlib.sha256(data).hexdigest(),
            anonymized_sha256=hashlib.sha256(encoded).hexdigest(),
            duration_ms=_elapsed(started),
        )
        _log(report)
        return ImageResult(report, encoded)

    def correct_image(
        self,
        data: bytes,
        report: ProcessingReport,
        policy: Policy,
        confirmed: set[int],
        manual: Sequence[ManualRegion],
    ) -> ImageResult:
        """Hide more regions in an output that is already anonymized."""
        started = time.perf_counter()
        source = self._decode(data)
        decisions = _confirm(report.decisions, policy, confirmed)
        regions = [
            Region(d.region, d.method)
            for i, d in enumerate(decisions)
            if i in confirmed and d.method is not None
        ]
        regions += [Region(m.bbox, policy.categories[m.category].method) for m in manual]
        # Regions treated earlier are unchanged this time: only compare the new ones.
        encoded, validation = self._treat_image(
            source, regions, decisions, policy, skip_change_check=True
        )
        updated = _corrected(report, decisions, validation, len(manual) + len(confirmed), started)
        updated.anonymized_sha256 = hashlib.sha256(encoded).hexdigest()
        _log(updated)
        return ImageResult(updated, encoded)

    def _decode(self, data: bytes) -> DecodedImage:
        return decode_image(data, self._settings.max_file_bytes, self._settings.max_image_pixels)

    def _treat_image(
        self,
        source: DecodedImage,
        regions: list[Region],
        decisions: list[Decision],
        policy: Policy,
        skip_change_check: bool = False,
    ) -> tuple[bytes, ValidationResult]:
        treated = AnonymizationEngine(policy.anonymization).apply(source.pixels, regions)
        encoded = encode_clean(treated, source.format)
        # Validate what is delivered, after compression, not the in-memory picture.
        delivered = decode_image(encoded, max(len(encoded), 1), self._settings.max_image_pixels)
        if skip_change_check:
            policy = policy.model_copy(
                update={
                    "validation": policy.validation.model_copy(update={"min_change_ratio": 0.0})
                }
            )
        return encoded, self._validator.validate(source.pixels, delivered.pixels, decisions, policy)

    # Videos: files are read from and written to a private temporary folder of the caller.

    def process_video(
        self,
        source: Path,
        target: Path,
        policy: Policy,
        progress: Progress = lambda _: None,
        processing_id: str | None = None,
    ) -> ProcessingReport:
        started = time.perf_counter()
        info = probe(source)
        check_limits(info, self._settings.max_video_seconds, self._settings.max_video_side)
        enabled = list(policy.video.categories)
        _require(policy, [self._primary.coverage(c) for c in enabled], enabled)
        analysis = self._video.analyze(source, info, policy, lambda p: progress(0.5 * p))
        _require(policy, analysis.coverage, enabled)
        frames = self._video.render(
            source, target, info, policy, analysis, [], lambda p: progress(0.5 + 0.1 * p)
        )
        validation = self._video.validate(
            target,
            info,
            frames,
            policy,
            analysis.coverage,
            analysis.decisions,
            analysis.spans,
            lambda p: progress(0.6 + 0.4 * p),
        )
        report = ProcessingReport(
            processing_id=processing_id or str(uuid.uuid4()),
            created_at=datetime.now(UTC),
            kind="video",
            input_format="MP4",
            width=info.width,
            height=info.height,
            video=VideoDetails(
                fps=round(float(info.fps), 3),
                frames=frames,
                duration_seconds=round(info.duration, 3),
                audio_preserved=info.has_audio,
            ),
            policy_version=policy.version,
            policy_sha256=policy.digest,
            rules=policy.categories,
            coverage=analysis.coverage,
            statistics=summarize(analysis.decisions),
            decisions=analysis.decisions,
            warnings=[
                *analysis.warnings,
                *(["The audio track is copied as is: voices are not anonymized"] * info.has_audio),
            ],
            validation=validation,
            original_sha256=sha256_path(source),
            anonymized_sha256=sha256_path(target),
            duration_ms=_elapsed(started),
        )
        _log(report)
        return report

    def correct_video(
        self,
        source: Path,
        target: Path,
        report: ProcessingReport,
        policy: Policy,
        manual: Sequence[ManualRegion],
        progress: Progress = lambda _: None,
    ) -> ProcessingReport:
        started = time.perf_counter()
        info = probe(source)
        timed = [
            TimedRegion(
                Region(m.bbox, policy.categories[m.category].method),
                int((m.start or 0) * info.fps),
                int(m.end * info.fps) + 1 if m.end is not None else 1 << 31,
            )
            for m in manual
        ]
        frames = self._video.render(
            source, target, info, policy, None, timed, lambda p: progress(0.2 * p)
        )
        validation = self._video.validate(
            target,
            info,
            frames,
            policy,
            report.coverage,
            report.decisions,
            [],
            lambda p: progress(0.2 + 0.8 * p),
        )
        updated = _corrected(report, report.decisions, validation, len(manual), started)
        updated.anonymized_sha256 = sha256_path(target)
        _log(updated)
        return updated


def _require(policy: Policy, coverage: Sequence[Coverage], categories: list[Category]) -> None:
    """Returning the input would pass an untouched original off as anonymized."""
    covered = {c.category for c in coverage if c.status is CoverageStatus.COVERED}
    missing = [c for c in categories if policy.categories[c].required and c not in covered]
    if missing:
        raise RequiredDetectorUnavailableError(
            f"Required detection is not available for: {', '.join(missing)}"
        )


def _confirm(decisions: list[Decision], policy: Policy, confirmed: set[int]) -> list[Decision]:
    if not confirmed <= set(range(len(decisions))):
        raise InvalidMediaError("Unknown detection number")
    return [
        d.model_copy(
            update={
                "anonymize": True,
                "needs_review": False,
                "method": d.method or policy.categories[d.detection.type].method,
            }
        )
        if i in confirmed
        else d
        for i, d in enumerate(decisions)
    ]


def _corrected(
    report: ProcessingReport,
    decisions: list[Decision],
    validation: ValidationResult,
    corrections: int,
    started: float,
) -> ProcessingReport:
    return report.model_copy(
        update={
            "decisions": decisions,
            "statistics": summarize(decisions),
            "validation": validation,
            "manual_corrections": report.manual_corrections + corrections,
            "duration_ms": report.duration_ms + _elapsed(started),
        }
    )


def _elapsed(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _log(report: ProcessingReport) -> None:
    logger.info(
        "processed id=%s kind=%s detections=%d status=%s duration_ms=%d",
        report.processing_id,
        report.kind,
        len(report.decisions),
        report.validation.status,
        report.duration_ms,
    )


def private_workspace() -> tempfile.TemporaryDirectory[str]:
    """A folder readable by this user only, removed with its content when closed."""
    return tempfile.TemporaryDirectory(prefix="anon-")
