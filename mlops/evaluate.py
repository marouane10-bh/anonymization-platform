"""Measure the detectors exactly as the application runs them.

    python -m mlops.evaluate face --split test

Writes evaluation/<category>-<split>.json, and records the run in MLflow when it is installed.
"""

import argparse
import hashlib
import json
import time
from collections.abc import Iterator

import numpy as np

from app.core.config import PROJECT_ROOT, Category, Settings, load_policy
from app.detection.base_detector import Image
from app.detection.detection_manager import (
    DetectionManager,
    independent_detectors,
    primary_detectors,
)
from app.detection.model_store import load_manifest
from app.pipeline.decision_engine import decide
from mlops.common import CONDITIONS, REPORTS, Sample, load
from mlops.metrics import Tally

DATASETS = {
    Category.FACE: "wider_face",
    Category.LICENSE_PLATE: "plates",
    Category.SENSITIVE_TEXT: "documents",
}
# Text boxes are compared with the annotations of one line: OCR merges or splits words.
IOU = {Category.SENSITIVE_TEXT: 0.3}


def limited(dataset: str, split: str, limit: int | None) -> Iterator[tuple[Sample, Image]]:
    for number, item in enumerate(load(dataset, split)):
        if limit is not None and number >= limit:
            return
        yield item


def fingerprint(category: Category) -> str:
    """Identifies what the figures depend on: weights, rules and treatment settings."""
    settings = Settings()
    policy = load_policy(settings.policy_path)
    prefixes = {
        Category.FACE: ("retinaface",),
        Category.LICENSE_PLATE: ("yolov9_plates",),
        Category.SENSITIVE_TEXT: ("pp_ocrv5",),
    }[category]
    weights = sorted(
        entry.sha256
        for name, entry in load_manifest(settings.models_dir).items()
        if name.startswith(prefixes)
    )
    parts = [*weights, policy.categories[category].model_dump_json(exclude={"method"})]
    if category is Category.FACE:
        parts.append(str(settings.face_enlargement))
    if category is Category.SENSITIVE_TEXT:
        parts += [policy.text.model_dump_json(), *settings.spacy_models]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def evaluate(
    manager: DetectionManager,
    category: Category,
    split: str,
    conditions: list[str],
    dataset: str,
    limit: int | None = None,
) -> dict[str, object]:
    policy = load_policy(Settings().policy_path)
    rule = policy.categories[category]
    floor = 0.05
    results: dict[str, object] = {}
    for condition in conditions:
        degrade = CONDITIONS[condition]
        iou_threshold = IOU.get(category, 0.5)
        # Two operating points: hidden automatically, and at least flagged for a person.
        treated, flagged = Tally(iou_threshold), Tally(iou_threshold)
        latencies, images = [], 0
        for sample, image in limited(dataset, split, limit):
            degraded = degrade(image)
            started = time.perf_counter()
            outcome = manager.run(degraded, {category: floor}, policy.text)
            latencies.append(time.perf_counter() - started)
            if outcome.coverage[0].status != "covered":
                raise RuntimeError(f"{category}: {outcome.coverage[0].detail}")
            images += 1
            scored = [(d.bbox, d.confidence) for d in outcome.detections]
            height, width = image.shape[:2]
            decisions = decide(
                [d for d in outcome.detections if d.confidence >= rule.detection_floor],
                policy,
                width,
                height,
            )
            hidden = [d.region for d in decisions if d.anonymize]
            treated.add(sample.targets, scored, hidden, rule.review_threshold)
            flagged.add(sample.targets, scored, [d.region for d in decisions], rule.detection_floor)
        results[condition] = {
            "images": images,
            "hidden": treated.summary(),
            "hidden_or_flagged": flagged.summary(),
            "latency_ms": {
                "median": round(float(np.median(latencies)) * 1000),
                "p95": round(float(np.percentile(latencies, 95)) * 1000),
            },
            "by_tag": {
                tag: {
                    "targets": total,
                    "recall": round(found / total, 4),
                    "covered_recall": round(covered / total, 4),
                }
                for tag, (total, found, covered) in sorted(treated.by_tag.items())
            },
        }
        print(condition, json.dumps(results[condition]["hidden"]))  # type: ignore[index]
    coverage = manager.coverage(category)
    return {
        "category": category.value,
        "model": coverage.model_name,
        "model_version": coverage.model_version,
        "dataset": dataset,
        "split": split,
        "policy_version": policy.version,
        "fingerprint": fingerprint(category),
        "thresholds": {"hidden": rule.review_threshold, "flagged": rule.detection_floor},
        "conditions": results,
    }


def record(report: dict[str, object], independent: bool) -> None:
    """Log to MLflow: parameters, metrics and the report. Images are never uploaded."""
    try:
        import mlflow
    except ImportError:
        print("MLflow is not installed: the run is not recorded")
        return
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment(f"detection-{report['category']}")
    with mlflow.start_run(run_name=f"{report['model']}-{report['split']}"):
        mlflow.log_params(
            {
                key: report[key]
                for key in ("model", "model_version", "dataset", "split", "policy_version")
            }
            | {"independent": independent}
        )
        for condition, result in report["conditions"].items():  # type: ignore[attr-defined]
            for point in ("hidden", "hidden_or_flagged"):
                for name, value in result[point].items():
                    mlflow.log_metric(f"{condition}.{point}.{name}", value)
            for name, value in result["latency_ms"].items():
                mlflow.log_metric(f"{condition}.latency_ms.{name}", value)
        mlflow.log_dict(report, "report.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", type=Category, choices=list(Category))
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--dataset", help="folder in data/, to use another dataset")
    parser.add_argument("--independent", action="store_true", help="evaluate the second detector")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    settings = Settings()
    manager = independent_detectors(settings) if args.independent else primary_detectors(settings)
    dataset = args.dataset or DATASETS[args.category]
    report = evaluate(manager, args.category, args.split, args.conditions, dataset, args.limit)
    suffix = "-independent" if args.independent else ""
    custom = f"-{args.dataset}" if args.dataset else ""
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{args.category}{custom}-{args.split}{suffix}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    record(report, args.independent)
    print(f"written to evaluation/{path.name}")


if __name__ == "__main__":
    main()
