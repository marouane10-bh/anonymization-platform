"""Turn detections into decisions, according to the policy."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from app.core.config import LowConfidenceAction, Method, Policy
from app.detection.base_detector import BBox, Detection
from app.detection.geometry import expand


class Band(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class FrameSpan(BaseModel):
    """Video only: the frames where the element is treated (end excluded)."""

    model_config = ConfigDict(frozen=True)

    track: int
    start: int
    end: int
    observations: int
    missed: int


class Decision(BaseModel):
    """Every detection, or every track in a video, gets exactly one decision."""

    model_config = ConfigDict(frozen=True)

    detection: Detection  # for a track, its most confident detection
    band: Band
    anonymize: bool
    needs_review: bool
    method: Method | None  # None when the detection is only flagged
    region: BBox  # detection box plus the safety margin
    frames: FrameSpan | None = None


def decide(detections: list[Detection], policy: Policy, width: int, height: int) -> list[Decision]:
    decisions = []
    for detection in detections:
        rule = policy.categories[detection.type]
        if detection.confidence >= rule.auto_threshold:
            band, anonymize = Band.HIGH, True
        elif detection.confidence >= rule.review_threshold:
            band, anonymize = Band.MEDIUM, True
        else:
            band = Band.LOW
            anonymize = rule.low_confidence_action is LowConfidenceAction.ANONYMIZE
        decisions.append(
            Decision(
                detection=detection,
                band=band,
                anonymize=anonymize,
                needs_review=band is not Band.HIGH,
                method=rule.method if anonymize else None,
                region=expand(detection.bbox, rule.margin, width, height),
            )
        )
    return decisions
