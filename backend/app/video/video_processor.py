"""Video pipeline: detect on key frames, track, anonymize every frame, rebuild, validate."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.anonymization.anonymization_engine import AnonymizationEngine, Region
from app.core.config import Category, Policy
from app.core.exceptions import VideoProcessingError
from app.detection.base_detector import BBox, Detection, Image
from app.detection.detection_manager import Coverage, CoverageStatus, DetectionManager
from app.detection.geometry import expand
from app.pipeline.decision_engine import Decision, FrameSpan, decide
from app.pipeline.validator import Finding, ValidationResult, Validator, conclude
from app.video.frame_extractor import FrameWriter, VideoInfo, probe, read_frames
from app.video.tracker import Span, build_tracks, fill_track

Progress = Callable[[float], None]


@dataclass(frozen=True)
class TimedRegion:
    """A region drawn by a reviewer, on a range of frames (end excluded)."""

    region: Region
    start: int
    end: int


@dataclass(frozen=True)
class Analysis:
    coverage: list[Coverage]
    decisions: list[Decision]
    spans: list[Span]
    frames: int
    warnings: list[str]


class VideoProcessor:
    def __init__(self, primary: DetectionManager, independent: DetectionManager) -> None:
        self._primary = primary
        self._independent = independent

    def analyze(
        self, source: Path, info: VideoInfo, policy: Policy, progress: Progress
    ) -> Analysis:
        settings = policy.video
        floors = {c: policy.categories[c].detection_floor for c in settings.categories}
        keyframes: dict[int, list[Detection]] = {}
        cuts: set[int] = set()
        statuses: dict[Category, Coverage] = {
            c: self._primary.coverage(c) for c in settings.categories
        }

        def detect(number: int, frame: Image) -> None:
            outcome = self._primary.run(frame, floors, policy.text)
            keyframes[number] = outcome.detections
            for item in outcome.coverage:
                if item.status is CoverageStatus.FAILED:
                    statuses[item.category] = item

        previous: Image | None = None
        expected = max(1, round(info.duration * info.fps))
        frames = 0
        for number, frame in enumerate(read_frames(source, info)):
            frames += 1
            thumbnail = _thumbnail(frame)
            if previous is not None and _difference(previous, thumbnail) > settings.scene_cut:
                cuts.add(number)
            previous = thumbnail
            if number % settings.detect_every == 0 or number in cuts:
                detect(number, frame)
                progress(min(1.0, number / expected))

        # The last frames may hold an object that no key frame has seen.
        if previous is not None and frames - 1 not in keyframes:
            detect(frames - 1, frame)

        tracks = build_tracks(keyframes, cuts, settings)
        times = sorted(keyframes)
        spans, decisions, warnings = [], [], Counter[str]()
        for track in tracks:
            span = fill_track(track, times, cuts, frames, settings)
            (decision,) = decide([track.best], policy, info.width, info.height)
            missed = [f for f in times if track.first < f < track.last]
            gaps = sum(f not in track.observations for f in missed)
            if gaps:
                warnings["track(s) bridged over failed detections"] += 1
            if span.end < frames and span.end not in cuts and _inside(span.boxes[-1], info):
                warnings["track(s) ended while the object was not at the border"] += 1
            spans.append(span)
            decisions.append(
                decision.model_copy(
                    update={
                        "frames": FrameSpan(
                            track=track.id,
                            start=span.start,
                            end=span.end,
                            observations=len(track.observations),
                            missed=gaps,
                        )
                    }
                )
            )
        not_covered = [
            Coverage(
                category=c,
                status=CoverageStatus.NOT_ENABLED,
                detail="The policy does not analyze this category in videos",
            )
            for c in policy.categories
            if c not in settings.categories
        ]
        return Analysis(
            coverage=[*statuses.values(), *not_covered],
            decisions=decisions,
            spans=spans,
            frames=frames,
            warnings=[f"{count} {text}" for text, count in warnings.items()],
        )

    def render(
        self,
        source: Path,
        target: Path,
        info: VideoInfo,
        policy: Policy,
        analysis: Analysis | None,
        manual: list[TimedRegion],
        progress: Progress,
    ) -> int:
        """Write the anonymized video; returns its number of frames."""
        engine = AnonymizationEngine(policy.anonymization)
        pairs = list(zip(analysis.decisions, analysis.spans, strict=True)) if analysis else []
        expected = max(1, round(info.duration * info.fps))
        count = 0
        with FrameWriter(target, info, audio_from=source) as writer:
            for number, frame in enumerate(read_frames(source, info)):
                regions = [m.region for m in manual if m.start <= number < m.end]
                for decision, span in pairs:
                    box = span.at(number)
                    if box is not None and decision.method is not None:
                        margin = (
                            policy.categories[decision.detection.type].margin
                            + policy.video.motion_margin
                        )
                        regions.append(
                            Region(expand(box, margin, info.width, info.height), decision.method)
                        )
                writer.write(engine.apply(frame, regions))
                count += 1
                if number % 10 == 0:
                    progress(min(1.0, number / expected))
        return count

    def validate(
        self,
        output: Path,
        source: VideoInfo,
        frames: int,
        policy: Policy,
        coverage: list[Coverage],
        decisions: list[Decision],
        spans: list[Span],
        progress: Progress,
    ) -> ValidationResult:
        rules = policy.validation
        info = probe(output)
        if info.has_audio != source.has_audio:
            raise VideoProcessingError("The audio track was not preserved")
        checked = [c.category for c in coverage if c.status is CoverageStatus.COVERED]
        primary = dict.fromkeys(checked, rules.primary_threshold)
        independent = dict.fromkeys(checked, rules.independent_threshold)
        control: dict[Category, CoverageStatus] = {}
        second: dict[Category, CoverageStatus] = {}
        findings: list[Finding] = []
        count = 0
        # Half a step away from the key frames, where interpolation is the least certain.
        offset = policy.video.detect_every // 2
        for number, frame in enumerate(read_frames(output, info)):
            count += 1
            at_frame = [
                d.model_copy(update={"region": expand(box, 0.35, info.width, info.height)})
                for d, span in zip(decisions, spans, strict=True)
                if (box := span.at(number)) is not None
            ]
            if checked and number % rules.video_primary_every == offset:
                outcome = self._primary.run(frame, primary, policy.text)
                _keep_worst(control, outcome.coverage)
                findings += Validator.findings(outcome.detections, at_frame, number)
                progress(min(1.0, number / frames))
            if checked and number % rules.video_independent_every == 0:
                outcome = self._independent.run(frame, independent, policy.text)
                _keep_worst(second, outcome.coverage)
                findings += Validator.findings(outcome.detections, at_frame, number)
        if count != frames:
            raise VideoProcessingError("The rebuilt video does not have the expected length")
        if not control:  # shorter than the first control frame
            control = dict.fromkeys(checked, CoverageStatus.COVERED)
        return conclude(
            policy, list(policy.categories), control, second, findings, decisions, unchanged=[]
        )


def _thumbnail(frame: Image) -> Image:
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    return np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


def _difference(a: Image, b: Image) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def _inside(box: BBox, info: VideoInfo) -> bool:
    border = 0.02 * max(info.width, info.height)
    return (
        box[0] > border
        and box[1] > border
        and box[2] < info.width - border
        and box[3] < info.height - border
    )


def _keep_worst(seen: dict[Category, CoverageStatus], coverage: list[Coverage]) -> None:
    """A detector that failed on a single frame did not check the video."""
    for item in coverage:
        if seen.get(item.category, CoverageStatus.COVERED) is CoverageStatus.COVERED:
            seen[item.category] = item.status
