"""Check an anonymized result. A pass means "nothing was found", never "nothing is left"."""

from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum

import numpy as np
from pydantic import BaseModel

from app.core.config import Category, Policy
from app.detection.base_detector import BBox, Detection, Image
from app.detection.detection_manager import CoverageStatus, DetectionManager
from app.detection.geometry import area, intersection
from app.pipeline.decision_engine import Decision

DISCLAIMER = (
    "A passed validation means that the detectors found no residual sensitive region in the "
    "covered categories. It does not guarantee complete anonymization."
)
# A long video can produce thousands of findings: the report lists the most confident ones.
_MAX_LISTED = 100


class ValidationStatus(StrEnum):
    PASSED = "passed"
    REVIEW_REQUIRED = "review_required"
    FAILED = "failed"


class ResidualKind(StrEnum):
    TREATED_REGION = "still_detectable_in_treated_region"
    FLAGGED_ONLY = "flagged_but_not_anonymized"
    OUTSIDE = "outside_treated_regions"


class Finding(BaseModel):
    detection: Detection
    kind: ResidualKind
    frame: int | None = None


class ValidationResult(BaseModel):
    status: ValidationStatus
    reasons: list[str]
    residual_count: int
    residuals: list[Finding]
    unchanged_regions: list[BBox]
    checked_categories: list[Category]
    unchecked_categories: list[Category]
    independently_checked: list[Category]
    disclaimer: str = DISCLAIMER


class Validator:
    def __init__(self, primary: DetectionManager, independent: DetectionManager) -> None:
        self._primary = primary
        self._independent = independent

    def validate(
        self, original: Image, output: Image, decisions: list[Decision], policy: Policy
    ) -> ValidationResult:
        """Compare the original pixels with the output as decoded from the final file."""
        rules = policy.validation
        first = self._primary.run(
            output, dict.fromkeys(policy.categories, rules.primary_threshold), policy.text
        )
        control = {c.category: c.status for c in first.coverage}
        checked = [c for c, s in control.items() if s is CoverageStatus.COVERED]
        second = self._independent.run(
            output, dict.fromkeys(checked, rules.independent_threshold), policy.text
        )
        unchanged = [
            d.region
            for d in decisions
            if d.anonymize and _is_unchanged(original, output, d.region, rules.min_change_ratio)
        ]
        return conclude(
            policy,
            list(policy.categories),
            control,
            {c.category: c.status for c in second.coverage},
            self.findings([*first.detections, *second.detections], decisions),
            decisions,
            unchanged,
        )

    @staticmethod
    def findings(
        detections: Sequence[Detection], decisions: list[Decision], frame: int | None = None
    ) -> list[Finding]:
        return [Finding(detection=d, kind=_classify(d, decisions), frame=frame) for d in detections]


def conclude(
    policy: Policy,
    categories: list[Category],
    control: Mapping[Category, CoverageStatus],
    independent: Mapping[Category, CoverageStatus],
    findings: list[Finding],
    decisions: list[Decision],
    unchanged: list[BBox],
) -> ValidationResult:
    """Turn every observation into a status. Anything unusual blocks the automatic validation."""
    reasons = []
    if unchanged:
        reasons.append(f"{len(unchanged)} region(s) look unchanged after anonymization")
    broken = [
        c for c, s in control.items() if s in (CoverageStatus.FAILED, CoverageStatus.UNAVAILABLE)
    ]
    if broken:
        reasons.append(f"The control detection could not run for: {', '.join(broken)}")
    checked = [c for c in categories if control.get(c) is CoverageStatus.COVERED]
    confirmed = [c for c in checked if independent.get(c) is CoverageStatus.COVERED]
    lacking = [c for c in policy.validation.require_independent_for if c not in confirmed]
    if lacking:
        reasons.append(f"The independent detector did not check: {', '.join(lacking)}")
    counts = Counter(f.kind for f in findings)
    frames = {f.frame for f in findings if f.frame is not None}
    where = f" on {len(frames)} frame(s)" if frames else ""
    reasons += [f"{n} residual detection(s){where}: {kind.value}" for kind, n in counts.items()]
    if pending := sum(d.needs_review for d in decisions):
        reasons.append(f"{pending} uncertain detection(s) need a manual review")

    if unchanged:
        status = ValidationStatus.FAILED
    elif reasons:
        status = ValidationStatus.REVIEW_REQUIRED
    else:
        status = ValidationStatus.PASSED
    listed = sorted(findings, key=lambda f: -f.detection.confidence)[:_MAX_LISTED]
    return ValidationResult(
        status=status,
        reasons=reasons,
        residual_count=len(findings),
        residuals=listed,
        unchanged_regions=unchanged,
        checked_categories=checked,
        unchecked_categories=[c for c in categories if c not in checked],
        independently_checked=confirmed,
    )


def _classify(residual: Detection, decisions: list[Decision]) -> ResidualKind:
    """Attribute a residual to the region that covers at least half of it, if any."""

    def covered(anonymized: bool) -> bool:
        return any(
            d.anonymize is anonymized
            and 2 * intersection(residual.bbox, d.region) >= area(residual.bbox)
            for d in decisions
        )

    if covered(anonymized=True):
        return ResidualKind.TREATED_REGION
    return ResidualKind.FLAGGED_ONLY if covered(anonymized=False) else ResidualKind.OUTSIDE


def _is_unchanged(original: Image, output: Image, region: BBox, min_ratio: float) -> bool:
    """Detect a treatment that had no effect, whatever the detectors say.

    The mean change is compared with the region's own contrast, so that dark, low-contrast
    faces are judged fairly. A uniform region holds nothing to hide and is accepted.
    """
    x0, y0, x1, y1 = region
    before = original[y0:y1, x0:x1].astype(np.float32)
    after = output[y0:y1, x0:x1].astype(np.float32)
    contrast = float(before.std(axis=(0, 1)).mean())
    if contrast < 3.0:
        return False
    return float(np.abs(before - after).mean()) / contrast < min_ratio
