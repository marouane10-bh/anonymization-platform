"""Count the video frames where a face stays visible, with the real detectors.

    python -m mlops.video_eval

A public-domain portrait (NASA, from scikit-image) moves along known paths, so the position of
the face is exact on every frame. Each scenario is a typical failure: speed, hidden moments,
darkness, sudden appearance, scene cut. One face and drawn motion: this checks the tracking
logic, and does not measure recall on real videos.
"""

import json
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from skimage import data

from app.core.config import Category, Method, Settings, load_policy
from app.detection.base_detector import BBox, Image
from app.detection.detection_manager import independent_detectors, primary_detectors
from app.detection.geometry import expand
from app.pipeline.orchestrator import Pipeline
from app.video.frame_extractor import probe
from app.video.video_processor import VideoProcessor
from mlops.common import REPORTS
from mlops.metrics import covered_fraction

WIDTH, HEIGHT, FRAMES, FPS = 640, 360, 75, 25
FACE = (85, 25, 182, 142)  # on the cropped portrait, which is 260 x 220
Scenario = Callable[[int], tuple[int, int, float, bool] | None]  # x, y, brightness, hidden


def slow(n: int) -> tuple[int, int, float, bool]:
    return 40 + 4 * n, 60, 1.0, False


def fast(n: int) -> tuple[int, int, float, bool]:
    return int(190 + 180 * np.sin(n / 6)), 60, 1.0, False


def occluded(n: int) -> tuple[int, int, float, bool]:
    return 150 + n, 60, 1.0, 30 <= n < 42


def darkness(n: int) -> tuple[int, int, float, bool]:
    return 150 + n, 60, 0.08 if 25 <= n < 50 else 1.0, False


def late(n: int) -> tuple[int, int, float, bool] | None:
    return None if n < 33 else (150, 60, 1.0, False)


def cut(n: int) -> tuple[int, int, float, bool]:
    return (60 if n < 37 else 330), 60, 1.0, False


SCENARIOS: dict[str, Scenario] = {
    f.__name__: f for f in (slow, fast, occluded, darkness, late, cut)
}


def render(path: Path, scenario: Scenario) -> list[BBox | None]:
    photo = data.astronaut()  # type: ignore[no-untyped-call]
    portrait = np.ascontiguousarray(photo[40:260, 90:350, ::-1])
    generator = np.random.default_rng(3)
    scenes = [
        np.asarray(
            cv2.GaussianBlur(generator.integers(low, 220, (HEIGHT, WIDTH, 3), np.uint8), (0, 0), 6),
            dtype=np.uint8,
        )
        for low in (120, 0)
    ]
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    command += ["-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", "-c:v", "libx264"]
    frames, faces = bytearray(), []
    for number in range(FRAMES):
        scene: Image = scenes[int(scenario is cut and number >= 37)].copy()
        face: BBox | None = None
        if state := scenario(number):
            x, y, brightness, hidden = state
            scene[y : y + 220, x : x + 260] = portrait
            scene = np.asarray(scene * brightness, dtype=np.uint8)
            if hidden:
                scene[y : y + 220, x + 60 : x + 210] = 90
            else:
                face = (x + FACE[0], y + FACE[1], x + FACE[2], y + FACE[3])
        faces.append(face)
        frames += scene.tobytes()
    subprocess.run(
        [*command, "-crf", "16", "-pix_fmt", "yuv420p", str(path)], input=bytes(frames), check=True
    )
    return faces


def main() -> None:
    settings = Settings()
    policy = load_policy(settings.policy_path).with_method(Category.FACE, Method.BLACK_BOX)
    processor = VideoProcessor(primary_detectors(settings), independent_detectors(settings))
    pipeline = Pipeline(settings, primary_detectors(settings), independent_detectors(settings))
    margin = policy.categories[Category.FACE].margin + policy.video.motion_margin
    results = {}
    for name, scenario in SCENARIOS.items():
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "in.mp4", Path(folder) / "out.mp4"
            faces = render(source, scenario)
            info = probe(source)
            # The regions the application treats on each frame, as in VideoProcessor.render.
            analysis = processor.analyze(source, info, policy, lambda _: None)
            covered = []
            for number, face in enumerate(faces):
                if face is None:
                    continue
                regions = [
                    expand(box, margin, WIDTH, HEIGHT)
                    for decision, span in zip(analysis.decisions, analysis.spans, strict=True)
                    if decision.anonymize and (box := span.at(number)) is not None
                ]
                covered.append(covered_fraction(face, regions))
            report = pipeline.process_video(source, target, policy)
        results[name] = {
            "frames_with_face": len(covered),
            "frames_less_than_90_percent_hidden": sum(c < 0.9 for c in covered),
            "frames_less_than_50_percent_hidden": sum(c < 0.5 for c in covered),
            "tracks": len(report.decisions),
            "validation": report.validation.status.value,
            "warnings": report.warnings,
            "seconds": round(report.duration_ms / 1000, 1),
        }
        print(name, json.dumps(results[name]))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "video.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
