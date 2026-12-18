"""Prepare the test split of a public license plate dataset.

Source: "Vehicle Registration Plates" by Augmented Startups (Roboflow), CC BY 4.0, mirrored at
huggingface.co/datasets/keremberke/license-plate-object-detection. The plates come from many
countries and are NOT specifically Moroccan. Their overlap with the training data of the
detector is unknown: results may be optimistic.

For Moroccan plates, put a COCO export in data/moroccan_plates/ and run `--coco` on it.
"""

import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

from mlops.common import DATA, Sample, Target, save

URL = (
    "https://huggingface.co/datasets/keremberke/license-plate-object-detection"
    "/resolve/main/data/test.zip"
)
ANNOTATIONS = "_annotations.coco.json"


def convert(folder: Path, dataset: str, limit: int | None) -> int:
    """Turn a COCO file into annotations: one third for validation, the rest for testing."""
    document = json.loads((folder / ANNOTATIONS).read_text(encoding="utf-8"))
    boxes: dict[int, list[Target]] = {image["id"]: [] for image in document["images"]}
    for item in document["annotations"]:
        x, y, w, h = item["bbox"]
        box = (int(x), int(y), int(x + w), int(y + h))
        if box[2] > box[0] and box[3] > box[1]:
            size = "small" if h < 20 else "medium" if h < 50 else "large"
            boxes[item["image_id"]].append(Target(bbox=box, tags=[size]))
    images = sorted((i for i in document["images"] if boxes[i["id"]]), key=lambda i: i["file_name"])
    random.Random(7).shuffle(images)
    images = images[:limit]
    root = DATA / dataset
    save(
        dataset,
        [
            Sample(
                image=str((folder / image["file_name"]).relative_to(root)),
                split="validation" if number < len(images) // 3 else "test",
                targets=boxes[image["id"]],
            )
            for number, image in enumerate(images)
        ],
    )
    return len(images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local copy of test.zip")
    parser.add_argument("--coco", type=Path, help="folder in data/ holding a COCO export")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.coco:
        folder = args.coco.resolve()
        dataset = folder.relative_to(DATA).parts[0]
    else:
        dataset = "plates"
        folder = DATA / dataset / "images"
        if not folder.is_dir():
            folder.mkdir(parents=True)
            archive = args.archive or DATA / dataset / "test.zip"
            if not archive.is_file():
                with (
                    urllib.request.urlopen(URL, timeout=60) as response,
                    archive.open("wb") as out,
                ):
                    shutil.copyfileobj(response, out)
            with zipfile.ZipFile(archive) as content:
                content.extractall(folder)
    print(f"{convert(folder, dataset, args.limit)} images")


if __name__ == "__main__":
    main()
