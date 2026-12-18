"""Validate videos and exchange raw frames with FFmpeg."""

import json
import subprocess
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from app.core.exceptions import InvalidMediaError, MediaTooLargeError, VideoProcessingError
from app.detection.base_detector import Image

# Untrusted files: force the MP4 demuxer, and forbid any access other than local files.
_SAFE_INPUT = ["-protocol_whitelist", "file", "-f", "mov"]
_PROBE_TIMEOUT = 60
_MAX_FPS = 60


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    duration: float
    has_audio: bool
    metadata_tags: frozenset[str]


def looks_like_mp4(head: bytes) -> bool:
    return head[4:8] == b"ftyp"


def probe(path: Path) -> VideoInfo:
    command = ["ffprobe", "-v", "error", *_SAFE_INPUT, "-show_streams", "-show_format"]
    try:
        result = subprocess.run(  # noqa: S603 - fixed program, no shell, generated path
            [*command, "-of", "json", str(path)],
            capture_output=True,
            timeout=_PROBE_TIMEOUT,
            check=True,
        )
        document = json.loads(result.stdout)
        streams = document["streams"]
        video = next(
            s
            for s in streams
            if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
        )
        width, height = int(video["width"]), int(video["height"])
        fps = Fraction(video["avg_frame_rate"])
        duration = float(video.get("duration") or document["format"]["duration"])
    except (
        OSError,
        subprocess.SubprocessError,
        StopIteration,
        KeyError,
        ValueError,
        ZeroDivisionError,
    ) as exc:
        raise InvalidMediaError("The video cannot be read") from exc
    if width <= 0 or height <= 0 or fps <= 0 or duration <= 0:
        raise InvalidMediaError("The video is empty")
    rotation = next(
        (int(d["rotation"]) for d in video.get("side_data_list", []) if "rotation" in d), 0
    )
    if rotation % 180:
        width, height = height, width  # FFmpeg rotates the frames while decoding
    tags = {*document["format"].get("tags", {}), *(t for s in streams for t in s.get("tags", {}))}
    return VideoInfo(
        width=width,
        height=height,
        fps=min(fps, Fraction(_MAX_FPS)),
        duration=duration,
        has_audio=any(s["codec_type"] == "audio" for s in streams),
        metadata_tags=frozenset(tags),
    )


def check_limits(info: VideoInfo, max_seconds: float, max_side: int) -> None:
    if info.duration > max_seconds:
        raise MediaTooLargeError(f"The video exceeds the limit of {max_seconds:g} seconds")
    if max(info.width, info.height) > max_side:
        raise MediaTooLargeError(f"The video exceeds the limit of {max_side} pixels")


def read_frames(path: Path, info: VideoInfo) -> Iterator[Image]:
    """Yield upright BGR frames at a constant rate, identical from one call to the next."""
    command = ["ffmpeg", "-v", "error", "-nostdin", *_SAFE_INPUT, "-i", str(path), "-map", "0:V:0"]
    command += ["-vf", f"fps={info.fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    size = info.width * info.height * 3
    process = subprocess.Popen(  # noqa: S603
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size
    )
    if process.stdout is None:  # pragma: no cover - cannot happen with PIPE
        raise VideoProcessingError("FFmpeg has no output")
    try:
        count = 0
        while len(data := process.stdout.read(size)) == size:
            count += 1
            yield np.frombuffer(data, np.uint8).reshape(info.height, info.width, 3)
        if process.wait(timeout=_PROBE_TIMEOUT) or data or not count:
            raise InvalidMediaError("The video is corrupted or truncated")
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
        process.wait()


class FrameWriter:
    """Encode frames to MP4, copying the audio track of the source without reading it."""

    def __init__(self, target: Path, info: VideoInfo, audio_from: Path) -> None:
        command = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
        command += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{info.width}x{info.height}"]
        command += ["-r", str(info.fps), "-i", "pipe:0", *_SAFE_INPUT, "-i", str(audio_from)]
        # Only frames and audio are mapped: data, GPS and subtitle tracks are left behind.
        command += ["-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy"]
        command += ["-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact"]
        command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-flags:v", "+bitexact"]
        # yuv420p needs even sizes: an odd side is completed with one line.
        command += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"]
        command += ["-movflags", "+faststart", "-f", "mp4", str(target)]
        self._process = subprocess.Popen(  # noqa: S603
            command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL
        )

    def write(self, frame: Image) -> None:
        if self._process.stdin is None:  # pragma: no cover
            raise VideoProcessingError("FFmpeg has no input")
        try:
            self._process.stdin.write(frame.tobytes())
        except BrokenPipeError as exc:
            raise VideoProcessingError("FFmpeg stopped while encoding") from exc

    def __enter__(self) -> "FrameWriter":
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        if self._process.stdin is not None:
            with suppress(BrokenPipeError):
                self._process.stdin.close()
        if kind is not None:
            self._process.kill()
            self._process.wait()
        elif self._process.wait():
            raise VideoProcessingError("FFmpeg could not encode the video")
