"""Detection metrics.

Besides the usual IoU-based metrics, `covered recall` answers the privacy question: was the
annotated element hidden once the safety margin of the policy is added?
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from app.detection.base_detector import BBox
from app.detection.geometry import area, intersection
from mlops.common import Target

COVERAGE = 0.9


def iou(a: BBox, b: BBox) -> float:
    inter = intersection(a, b)
    return inter / max(area(a) + area(b) - inter, 1)


def covered_fraction(target: BBox, regions: Sequence[BBox]) -> float:
    """Part of the target hidden by the union of the regions."""
    x0, y0, x1, y1 = target
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for a, b, c, d in regions:
        mask[max(0, b - y0) : max(0, d - y0), max(0, a - x0) : max(0, c - x0)] = True
    return float(mask.mean()) if mask.size else 1.0


@dataclass
class Tally:
    """Accumulates results over images, for one operating threshold."""

    iou_threshold: float = 0.5
    targets: int = 0
    found: int = 0
    covered: int = 0
    false_alarms: int = 0
    scored: list[tuple[float, bool]] = field(default_factory=list)
    by_tag: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0, 0]))

    def add(
        self,
        targets: Sequence[Target],
        detections: Sequence[tuple[BBox, float]],
        regions: Sequence[BBox],
        threshold: float,
    ) -> None:
        """`detections` holds every score; `regions` only what the policy would hide."""
        taken: set[int] = set()
        for box, score in sorted(detections, key=lambda d: -d[1]):
            overlaps = [(iou(box, t.bbox), i) for i, t in enumerate(targets) if i not in taken]
            best, index = max(overlaps, default=(0.0, -1))
            if best >= self.iou_threshold and not targets[index].ignore:
                taken.add(index)
                self.scored.append((score, True))
            elif not any(
                t.ignore and 2 * intersection(box, t.bbox) >= area(box) for t in targets
            ) and not (best >= self.iou_threshold):
                self.scored.append((score, False))
                self.false_alarms += score >= threshold
        accepted = [box for box, score in detections if score >= threshold]
        for target in targets:
            if target.ignore:
                continue
            hit = any(iou(box, target.bbox) >= self.iou_threshold for box in accepted)
            hidden = covered_fraction(target.bbox, regions) >= COVERAGE
            self.targets += 1
            self.found += hit
            self.covered += hidden
            for tag in target.tags:
                counts = self.by_tag[tag]
                counts[0] += 1
                counts[1] += hit
                counts[2] += hidden

    def average_precision(self) -> float:
        """Area under the interpolated precision-recall curve."""
        if not self.scored or not self.targets:
            return 0.0
        ordered = np.array([good for _, good in sorted(self.scored, key=lambda s: -s[0])])
        hits = np.cumsum(ordered)
        recall = np.concatenate([[0.0], hits / self.targets])
        precision = np.concatenate([[1.0], hits / np.arange(1, len(ordered) + 1)])
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        return float(np.dot(np.diff(recall), precision[1:]).item())

    def summary(self) -> dict[str, float | int]:
        return {
            "targets": self.targets,
            "recall": ratio(self.found, self.targets),
            "covered_recall": ratio(self.covered, self.targets),
            "covered_recall_low": wilson_low(self.covered, self.targets),
            "precision": ratio(self.found, self.found + self.false_alarms),
            "ap50": round(self.average_precision(), 4),
            "false_alarms": self.false_alarms,
        }


def ratio(part: int, total: int) -> float:
    return round(part / total, 4) if total else 0.0


def wilson_low(successes: int, total: int, z: float = 1.96) -> float:
    """Lower bound of the 95% confidence interval: what the sample size really supports."""
    if not total:
        return 0.0
    p = successes / total
    center = p + z * z / (2 * total)
    spread = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5
    return float(round((center - spread) / (1 + z * z / total), 4))
