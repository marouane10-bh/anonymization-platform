"""Video pipeline on generated clips. The "face" is a colored square found by its color."""

import shutil
import subprocess
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from app.core.config import Category, Method, Policy, Settings, VideoSettings
from app.core.exceptions import InvalidMediaError, MediaTooLargeError
from app.detection.base_detector import BaseDetector, Detection, Image
from app.detection.detection_manager import DetectionManager
from app.pipeline.orchestrator import ManualRegion, Pipeline
from app.pipeline.validator import ValidationStatus
from app.video.frame_extractor import check_limits, probe, read_frames
from app.video.tracker import build_tracks, fill_track

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")

SIZE = 30


class RedSquareDetector(BaseDetector):
    """Finds red pixels. `fails_at` simulates missed detections, by number of call."""

    category = Category.FACE
    name = "red"
    version = "test"

    def __init__(self, fails_at: set[int] | None = None, confidence: float = 0.95) -> None:
        self._fails_at = fails_at or set()
        self._confidence = confidence
        self.calls = 0

    def detect(self, image: Image, threshold: float, text: object = None) -> list[Detection]:
        self.calls += 1
        pixels = image.astype(int)
        red = (pixels[..., 2] > 150) & (pixels[..., 1] < 90) & (pixels[..., 0] < 90)
        if self.calls - 1 in self._fails_at or red.sum() < 20:
            return []
        rows, columns = np.where(red)
        box = (int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1)
        return [
            Detection(
                type=self.category,
                bbox=box,
                confidence=self._confidence,
                model_name=self.name,
                model_version=self.version,
            )
        ]


def red_manager(**options: object) -> DetectionManager:
    detector = RedSquareDetector(**options)
    return DetectionManager({Category.FACE: lambda: detector})


Clip = Callable[..., Path]


@pytest.fixture
def policy(policy: Policy) -> Policy:
    """Black boxes: whatever red is left in an output is a leak, not a blurred square."""
    return policy.with_method(Category.FACE, Method.BLACK_BOX)


@pytest.fixture
def clip(tmp_path: Path) -> Clip:
    """A red square crossing a textured background."""

    def _clip(frames: int = 60, audio: bool = True, speed: float = 3, start: int = 0) -> Path:
        background = np.random.default_rng(2).integers(60, 120, (180, 320, 3), dtype=np.uint8)
        path = tmp_path / "Private Owner.mp4"
        command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"]
        command += ["-s", "320x180", "-r", "30", "-i", "pipe:0"]
        if audio:
            command += ["-f", "lavfi", "-i", f"sine=440:duration={frames / 30}", "-c:a", "aac"]
        command += ["-metadata", "title=Private Owner", "-metadata", "location=+33.9-006.8/"]
        command += ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)]
        data = bytearray()
        for number in range(frames):
            frame = background.copy()
            if number >= start:
                x = int(10 + speed * (number - start))
                frame[70 : 70 + SIZE, x : x + SIZE] = (20, 20, 230)
            data += frame.tobytes()
        subprocess.run(command, input=bytes(data), check=True)
        return path

    return _clip


def visible(path: Path) -> list[int]:
    """Frames where the red square still shows."""
    detector = RedSquareDetector()
    info = probe(path)
    return [n for n, frame in enumerate(read_frames(path, info)) if detector.detect(frame, 0.1)]


def test_no_frame_shows_the_object(
    clip: Clip, settings: Settings, policy: Policy, tmp_path: Path
) -> None:
    source, target = clip(), tmp_path / "out.mp4"
    assert len(visible(source)) == 60
    progress: list[float] = []
    pipeline = Pipeline(settings, red_manager(), red_manager())
    report = pipeline.process_video(source, target, policy, progress.append)
    assert visible(target) == []
    assert report.validation.status is ValidationStatus.PASSED
    assert len(report.decisions) == 1, "one object, one track"
    assert report.decisions[0].frames.observations == 13
    assert progress == sorted(progress)

    before, after = probe(source), probe(target)
    assert after.has_audio
    assert (after.width, after.height, after.fps) == (before.width, before.height, Fraction(30))
    assert report.video.frames == 60
    assert any("voices" in w for w in report.warnings)
    content = target.read_bytes()
    assert b"Private Owner" in source.read_bytes()
    assert b"Private Owner" not in content
    assert b"+33.9" not in content
    assert "Private Owner" not in report.model_dump_json()


def test_failed_detections_are_bridged_with_a_warning(
    clip: Clip, settings: Settings, policy: Policy, tmp_path: Path
) -> None:
    primary = red_manager(fails_at={4, 5, 6})
    report = Pipeline(settings, primary, red_manager()).process_video(
        clip(), tmp_path / "out.mp4", policy
    )
    assert visible(tmp_path / "out.mp4") == []
    assert len(report.decisions) == 1
    assert report.decisions[0].frames.missed == 3
    assert any("bridged" in w for w in report.warnings)


def test_object_appearing_between_key_frames_is_covered(
    clip: Clip, settings: Settings, policy: Policy, tmp_path: Path
) -> None:
    source = clip(start=21)
    Pipeline(settings, red_manager(), red_manager()).process_video(
        source, tmp_path / "out.mp4", policy
    )
    assert visible(source)[0] == 21
    assert visible(tmp_path / "out.mp4") == []


def test_reappearing_object_blocks_the_validation(
    clip: Clip, settings: Settings, policy: Policy, tmp_path: Path
) -> None:
    """The main detector goes blind for the second half: the second one must notice."""
    primary = red_manager(fails_at=set(range(5, 200)))
    report = Pipeline(settings, primary, red_manager()).process_video(
        clip(), tmp_path / "out.mp4", policy
    )
    assert visible(tmp_path / "out.mp4") != []
    assert report.validation.status is ValidationStatus.REVIEW_REQUIRED
    assert report.validation.residual_count > 0
    assert any("frame(s)" in r for r in report.validation.reasons)


def test_manual_correction_applies_to_its_time_range(
    clip: Clip, settings: Settings, policy: Policy, tmp_path: Path
) -> None:
    source, first, second = clip(speed=0), tmp_path / "1.mp4", tmp_path / "2.mp4"
    blind = Pipeline(settings, red_manager(fails_at=set(range(1000))), red_manager())
    report = blind.process_video(source, first, policy)
    region = ManualRegion(Category.FACE, (5, 65, 45, 105), start=0.0, end=1.0)
    corrected = blind.correct_video(first, second, report, policy, [region])
    assert visible(second) == list(range(31, 60))
    assert corrected.manual_corrections == 1
    assert corrected.validation.status is ValidationStatus.REVIEW_REQUIRED
    assert corrected.original_sha256 == report.original_sha256


def test_silent_video(clip: Clip, settings: Settings, policy: Policy, tmp_path: Path) -> None:
    report = Pipeline(settings, red_manager(), red_manager()).process_video(
        clip(frames=20, audio=False), tmp_path / "out.mp4", policy
    )
    assert not report.video.audio_preserved


def test_invalid_videos(clip: Clip, tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    for content in (b"", b"\x00\x00\x00\x18ftypisom" + bytes(100), clip().read_bytes()[:3000]):
        broken.write_bytes(content)
        with pytest.raises(InvalidMediaError):
            probe(broken)
    info = probe(clip())
    with pytest.raises(MediaTooLargeError):
        check_limits(info, max_seconds=1, max_side=1920)
    with pytest.raises(MediaTooLargeError):
        check_limits(info, max_seconds=60, max_side=300)


def test_playlist_disguised_as_video_is_refused(tmp_path: Path) -> None:
    """FFmpeg must not follow references to local or remote files."""
    path = tmp_path / "x.mp4"
    path.write_text("#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n")
    with pytest.raises(InvalidMediaError):
        probe(path)


def face(x: int, confidence: float = 0.9) -> Detection:
    return Detection(
        type=Category.FACE,
        bbox=(x, 0, x + 40, 40),
        confidence=confidence,
        model_name="m",
        model_version="1",
    )


def test_every_detection_belongs_to_a_track() -> None:
    frames = {0: [face(0), face(200)], 5: [face(4), face(500, 0.31)], 10: [face(8), face(204)]}
    tracks = build_tracks(frames, set(), VideoSettings())
    assert sum(len(t.observations) for t in tracks) == 6
    assert sorted(len(t.observations) for t in tracks) == [1, 2, 3]


def test_tracks_do_not_cross_scene_cuts() -> None:
    frames = {0: [face(0)], 5: [face(0)], 7: [face(0)], 10: [face(0)]}
    settings = VideoSettings()
    tracks = build_tracks(frames, {7}, settings)
    assert [sorted(t.observations) for t in tracks] == [[0, 5], [7, 10]]
    spans = [fill_track(t, sorted(frames), {7}, 11, settings) for t in tracks]
    assert [(s.start, s.end) for s in spans] == [(0, 7), (7, 11)]


def test_boxes_are_interpolated() -> None:
    settings = VideoSettings()
    (track,) = build_tracks({10: [face(0)], 20: [face(10)]}, set(), settings)
    span = fill_track(track, [0, 5, 10, 15, 20, 25], set(), 100, settings)
    assert (span.start, span.end) == (0, 31)
    assert span.at(0) == (-10, 0, 40, 40), "stretched by the speed of the object"
    assert span.at(15) == (5, 0, 45, 40)
    assert span.at(30) == (10, 0, 60, 40)
    assert span.at(31) is None
