"""Annotated datasets: one JSON document per line in `data/<dataset>/annotations.jsonl`."""

from collections.abc import Iterator

import cv2
import numpy as np
from pydantic import BaseModel

from app.core.config import PROJECT_ROOT
from app.detection.base_detector import BBox, Image

DATA = PROJECT_ROOT / "data"
REPORTS = PROJECT_ROOT / "evaluation"


class Target(BaseModel):
    bbox: BBox
    label: str | None = None
    tags: list[str] = []
    ignore: bool = False  # neither a miss when not found, nor a false alarm when found


class Sample(BaseModel):
    image: str  # relative to the dataset folder
    split: str
    targets: list[Target]


def load(dataset: str, split: str) -> Iterator[tuple[Sample, Image]]:
    folder = DATA / dataset
    with (folder / "annotations.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            sample = Sample.model_validate_json(line)
            if sample.split == split:
                image = cv2.imread(str(folder / sample.image), cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(f"{dataset}: an image is missing")
                yield sample, np.asarray(image, dtype=np.uint8)


def save(dataset: str, samples: list[Sample]) -> None:
    path = DATA / dataset / "annotations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(s.model_dump_json() + "\n" for s in samples), encoding="utf-8")


def darken(image: Image) -> Image:
    noise = np.random.default_rng(0).normal(0, 3, image.shape)
    return np.clip(image * 0.15 + noise, 0, 255).astype(np.uint8)


def blur(image: Image) -> Image:
    return np.asarray(cv2.GaussianBlur(image, (0, 0), 3), dtype=np.uint8)


def compress(image: Image) -> Image:
    data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 10])[1]
    return np.asarray(cv2.imdecode(data, cv2.IMREAD_COLOR), dtype=np.uint8)


CONDITIONS = {"clean": lambda image: image, "dark": darken, "blur": blur, "compressed": compress}
