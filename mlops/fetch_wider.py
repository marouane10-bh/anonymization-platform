"""Fetch a fixed sample of the WIDER FACE validation set.

License: CC BY-NC-ND 4.0 (http://shuoyang1213.me/WIDERFACE/). Non-commercial use only; the
images must not be redistributed, hence a script rather than files in the repository. Only the
selected images are downloaded, with HTTP range requests on the official archive.
"""

import argparse
import io
import random
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from mlops.common import DATA, Sample, Target, save

BASE = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data"
_BLOCK = 1 << 18


class RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, with retries and a block cache."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._position = 0
        self._cache: dict[int, bytes] = {}
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self._size = int(response.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._position = offset + {0: 0, 1: self._position, 2: self._size}[whence]
        return self._position

    def _block(self, number: int) -> bytes:
        if number not in self._cache:
            start = number * _BLOCK
            end = min(start + _BLOCK, self._size) - 1
            request = urllib.request.Request(self._url, headers={"Range": f"bytes={start}-{end}"})
            for attempt in range(40):
                try:
                    with urllib.request.urlopen(request, timeout=30) as response:
                        data = response.read()
                    if len(data) == end - start + 1:
                        break
                except OSError:
                    time.sleep(min(attempt + 1, 10))
            else:
                raise OSError("the server does not answer")
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[number] = data
        return self._cache[number]

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        if self._position >= self._size:
            return 0
        number, offset = divmod(self._position, _BLOCK)
        data = self._block(number)[offset : offset + len(buffer)]
        buffer[: len(data)] = data
        self._position += len(data)
        return len(data)


def remote(name: str) -> io.BufferedReader:
    return io.BufferedReader(RemoteFile(f"{BASE}/{name}"), _BLOCK)


def parse_labels(text: str) -> dict[str, list[Target]]:
    """Official format: path, number of faces, then x y w h and six attributes per face."""
    lines = iter(text.splitlines())
    result: dict[str, list[Target]] = {}
    for name in lines:
        targets = []
        for _ in range(max(1, int(next(lines)))):
            x, y, w, h, blur, _, light, invalid, occlusion, pose = map(int, next(lines).split())
            if w <= 0 or h <= 0:
                continue
            tags = ["large" if h >= 50 else "medium" if h >= 20 else "small"]
            tags += ["blurred"] * (blur > 0) + ["occluded"] * (occlusion > 0)
            tags += ["unusual_pose"] * (pose > 0) + ["extreme_light"] * (light > 0)
            # Below 10 pixels, a face cannot be recognized and annotations are unreliable.
            targets.append(
                Target(bbox=(x, y, x + w, y + h), tags=tags, ignore=bool(invalid) or h < 10)
            )
        result[name] = targets
    return result


def select(labels: dict[str, list[Target]], count: int, seed: int) -> list[str]:
    """The same number of images from each of the 61 events, as far as possible."""
    events = defaultdict(list)
    for name in sorted(labels):
        if any(not t.ignore for t in labels[name]):
            events[name.split("/")[0]].append(name)
    generator = random.Random(seed)
    for names in events.values():
        generator.shuffle(names)
    chosen: list[str] = []
    while len(chosen) < count and any(events.values()):
        for event in sorted(events):
            if events[event] and len(chosen) < count:
                chosen.append(events[event].pop())
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=244)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--labels", type=Path, help="local copy of wider_face_split.zip")
    args = parser.parse_args()
    source = args.labels or remote("wider_face_split.zip")
    with zipfile.ZipFile(source) as archive:
        text = archive.read("wider_face_split/wider_face_val_bbx_gt.txt").decode()
    labels = parse_labels(text)
    chosen = select(labels, args.count, args.seed)
    folder = DATA / "wider_face"
    samples = []
    with zipfile.ZipFile(remote("WIDER_val.zip")) as archive:
        # In archive order, so that consecutive images share downloaded blocks.
        for name in sorted(chosen):
            target = folder / "images" / Path(name).name
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(f"WIDER_val/images/{name}"))
            samples.append(
                Sample(image=f"images/{target.name}", split="test", targets=labels[name])
            )
    # A third calibrates the thresholds; the test part is only used for the final figures.
    order = random.Random(args.seed).sample(samples, len(samples))
    for sample in order[: len(order) // 3]:
        sample.split = "validation"
    save("wider_face", samples)
    print(f"{len(samples)} images, {sum(len(s.targets) for s in samples)} faces")


if __name__ == "__main__":
    main()
