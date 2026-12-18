"""Link detections into tracks, then give each track a box on every frame it spans."""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from app.core.config import VideoSettings
from app.detection.base_detector import BBox, Detection

Corners = NDArray[np.float64]


@dataclass
class Track:
    id: int
    observations: dict[int, Detection] = field(default_factory=dict)  # by frame number

    @property
    def best(self) -> Detection:
        return max(self.observations.values(), key=lambda d: d.confidence)

    @property
    def first(self) -> int:
        return min(self.observations)

    @property
    def last(self) -> int:
        return max(self.observations)


@dataclass
class _Target:
    id: int
    box: Corners
    velocity: Corners
    misses: int = 0

    def predicted(self) -> Corners:
        return self.box + self.velocity * (self.misses + 1)


class _Association:
    """ByteTrack's two-step association (Zhang et al., 2022), for one category and one scene.

    Confident detections are matched first, then the remaining targets are matched with the
    uncertain ones: an object that becomes blurred or hidden keeps its identity. Differences
    with the original: constant velocity instead of a Kalman filter, greedy matching instead
    of the Hungarian algorithm, and every detection left over starts a track, because dropping
    an uncertain detection would be a privacy risk.
    """

    HIGH = 0.5
    MIN_IOU = 0.1

    def __init__(self, track_buffer: int) -> None:
        self._buffer = track_buffer
        self._targets: list[_Target] = []
        self._next_id = 0

    def update(self, detections: list[Detection]) -> list[int]:
        boxes = np.array([d.bbox for d in detections], dtype=np.float64).reshape(-1, 4)
        ids = [-1] * len(detections)
        free = list(self._targets)
        for confident in (True, False):
            group = [
                i for i, d in enumerate(detections) if (d.confidence >= self.HIGH) is confident
            ]
            pairs = sorted(
                (
                    (_similarity(target.predicted(), boxes[i]), t, i)
                    for t, target in enumerate(free)
                    for i in group
                ),
                reverse=True,
            )
            used: set[int] = set()
            for similarity, t, i in pairs:
                if similarity < self.MIN_IOU:
                    break
                if t in used or ids[i] >= 0:
                    continue
                target = free[t]
                measured = (boxes[i] - target.box) / (target.misses + 1)
                target.velocity = 0.5 * target.velocity + 0.5 * measured
                target.box, target.misses = boxes[i], 0
                ids[i] = target.id
                used.add(t)
            free = [target for t, target in enumerate(free) if t not in used]
        for target in free:
            target.misses += 1
        self._targets = [t for t in self._targets if t.misses <= self._buffer]
        for i, identifier in enumerate(ids):
            if identifier < 0:
                self._targets.append(_Target(self._next_id, boxes[i], np.zeros(4)))
                ids[i] = self._next_id
                self._next_id += 1
        return ids


def _similarity(a: Corners, b: Corners) -> float:
    sides = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    inter = float(np.prod(np.clip(sides, 0, None)))
    areas = float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]))
    return inter / max(areas - inter, 1e-9)


def build_tracks(
    keyframes: dict[int, list[Detection]], cuts: set[int], settings: VideoSettings
) -> list[Track]:
    """Every detection belongs to exactly one track."""
    tracks: list[Track] = []
    associations: dict[str, _Association] = {}
    known: dict[tuple[str, int], Track] = {}
    for frame in sorted(keyframes):
        if frame in cuts:
            associations, known = {}, {}
        groups: dict[str, list[Detection]] = defaultdict(list)
        for detection in keyframes[frame]:
            groups[detection.type].append(detection)
        for category in {*groups, *associations}:
            if category not in associations:
                associations[category] = _Association(settings.track_buffer)
            detections = groups.get(category, [])
            ids = associations[category].update(detections)
            for detection, tracker_id in zip(detections, ids, strict=True):
                track = known.get((category, tracker_id))
                if track is None:
                    track = known[category, tracker_id] = Track(id=len(tracks) + 1)
                    tracks.append(track)
                track.observations[frame] = detection
    return tracks


@dataclass(frozen=True)
class Span:
    """Frames covered by a track, with the box to treat on each of them."""

    start: int
    boxes: list[BBox]

    @property
    def end(self) -> int:
        """First frame after the track."""
        return self.start + len(self.boxes)

    def at(self, frame: int) -> BBox | None:
        return self.boxes[frame - self.start] if self.start <= frame < self.end else None


def fill_track(
    track: Track, keyframes: list[int], cuts: set[int], frames: int, settings: VideoSettings
) -> Span:
    """Interpolate between observations, and cover the moments before and after the track.

    The object was somewhere before its first detection and after its last one. During `hold`
    detection intervals, without crossing a scene cut, the box is stretched from its nearest
    known place to where its speed would bring it.
    """
    observed = sorted(track.observations)
    margin = settings.hold * settings.detect_every
    scene_start = max((c for c in cuts if c <= observed[0]), default=0)
    scene_end = min((c for c in cuts if c > observed[-1]), default=frames)
    start = max(scene_start, observed[0] - margin)
    end = min(scene_end, observed[-1] + margin + 1)
    corners = np.array([track.observations[f].bbox for f in observed], dtype=float)
    positions = np.arange(start, end)
    columns = [np.interp(positions, observed, corners[:, i]) for i in range(4)]
    if len(observed) > 1:
        for side, nearest, other in (
            (positions < observed[0], 0, 1),
            (positions > observed[-1], -1, -2),
        ):
            speed = (corners[nearest] - corners[other]) / (observed[nearest] - observed[other])
            away = positions[side] - observed[nearest]
            for i, widen in enumerate((np.minimum, np.minimum, np.maximum, np.maximum)):
                columns[i][side] = widen(columns[i][side], corners[nearest, i] + speed[i] * away)
    low = [np.floor(columns[i]).astype(int) for i in (0, 1)]
    high = [np.ceil(columns[i]).astype(int) for i in (2, 3)]
    boxes = [
        (int(x0), int(y0), int(x1), int(y1)) for x0, y0, x1, y1 in zip(*low, *high, strict=True)
    ]
    return Span(start, boxes)
