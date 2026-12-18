"""Show how margins and thresholds trade missed elements for extra hidden area.

    python -m mlops.calibrate license_plate

Uses the validation split only, so that the test split keeps giving honest figures.
"""

import argparse
from itertools import product

from app.core.config import Category, Settings, load_policy
from app.detection.detection_manager import primary_detectors
from app.detection.geometry import area, expand
from mlops.common import CONDITIONS, load
from mlops.evaluate import DATASETS
from mlops.metrics import COVERAGE, covered_fraction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", type=Category, choices=list(Category))
    parser.add_argument("--conditions", nargs="+", default=["clean"], choices=CONDITIONS)
    args = parser.parse_args()
    settings = Settings()
    policy = load_policy(settings.policy_path)
    manager = primary_detectors(settings)
    cache = []
    for condition in args.conditions:
        for sample, image in load(DATASETS[args.category], "validation"):
            found = manager.run(CONDITIONS[condition](image), {args.category: 0.05}, policy.text)
            boxes = [(d.bbox, d.confidence) for d in found.detections]
            cache.append((sample, image.shape[:2], boxes))
    print("margin  threshold  hidden  false alarms  hidden area / image")
    for margin, threshold in product((0.05, 0.1, 0.15, 0.2, 0.3), (0.2, 0.3, 0.4, 0.5, 0.6)):
        total = hidden = alarms = 0
        surface = 0.0
        for sample, (height, width), boxes in cache:
            regions = [expand(b, margin, width, height) for b, s in boxes if s >= threshold]
            for target in sample.targets:
                if not target.ignore:
                    total += 1
                    hidden += covered_fraction(target.bbox, regions) >= COVERAGE
            alarms += sum(
                all(covered_fraction(t.bbox, [r]) < 0.3 for t in sample.targets) for r in regions
            )
            surface += sum(map(area, regions)) / (width * height)
        print(
            f"{margin:6.2f}  {threshold:9.2f}  {hidden / total:6.3f}  {alarms:12d}"
            f"  {surface / len(cache):.3f}"
        )


if __name__ == "__main__":
    main()
