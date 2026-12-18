"""Quality gate: refuse a model that does not hide enough, or less than the current one.

python -m mlops.gate face                  # check evaluation/face-test.json
python -m mlops.gate face --promote        # and register it as the champion in MLflow
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from app.core.config import PROJECT_ROOT, Category, Settings
from app.detection.model_store import load_manifest
from mlops.common import REPORTS
from mlops.evaluate import fingerprint as fingerprint

RULES = PROJECT_ROOT / "config" / "quality_gate.yaml"


def load_rules() -> dict[Category, dict[str, Any]]:
    return {Category(k): v for k, v in yaml.safe_load(RULES.read_text(encoding="utf-8")).items()}


def _measure(report: dict[str, Any], condition: str, name: str) -> float | None:
    point, _, metric = name.partition(".")
    value = report["conditions"].get(condition, {}).get(point, {}).get(metric)
    return None if value is None else float(value)


def _below(report: dict[str, Any], limits: dict[str, dict[str, float]]) -> list[str]:
    problems = []
    for condition, metrics in limits.items():
        for name, limit in metrics.items():
            value = _measure(report, condition, name)
            if value is None:
                problems.append(f"{condition} {name}: not measured")
            elif value < limit:
                problems.append(f"{condition} {name}: {value:.3f} < {limit:.3f}")
    return problems


def check(
    report: dict[str, Any], rules: dict[str, Any], champion: dict[str, Any] | None
) -> list[str]:
    """Reasons to refuse the promotion; empty when the model is accepted."""
    if report["split"] != "test":
        return ["the report does not come from the test split"]
    problems = _below(report, rules["minimum"])
    if champion is not None:
        margin = rules["max_regression"]
        for condition, metrics in rules["minimum"].items():
            for name in metrics:
                before, now = (_measure(r, condition, name) for r in (champion, report))
                if before is not None and (now is None or now < before - margin):
                    problems.append(f"{condition} {name}: worse than the champion ({before:.3f})")
    return problems


def _client() -> Any:
    import mlflow

    uri = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return mlflow


def champion_report(category: Category) -> dict[str, Any] | None:
    mlflow = _client()
    try:
        version = mlflow.MlflowClient().get_model_version_by_alias(
            f"detector-{category}", "champion"
        )
    except mlflow.exceptions.MlflowException:
        return None
    document: dict[str, Any] = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/report.json")
    return document


def promote(report: dict[str, Any], category: Category) -> str:
    """Register the weights' identity (hash and license), not the weights themselves."""
    mlflow = _client()
    client = mlflow.MlflowClient()
    name = f"detector-{category}"
    entries = load_manifest(Settings().models_dir)
    entry = entries.get(report["model"]) or next(
        e for n, e in entries.items() if n.startswith(report["model"])
    )
    mlflow.set_experiment(f"promotion-{category}")
    with mlflow.start_run() as run:
        mlflow.log_dict(report, "report.json")
        mlflow.log_dict(entry.model_dump(), "model.json")
    with contextlib.suppress(mlflow.exceptions.MlflowException):  # already registered
        client.create_registered_model(name)
    version = client.create_model_version(
        name,
        source=f"{run.info.artifact_uri}/model.json",
        run_id=run.info.run_id,
        tags={"sha256": entry.sha256, "license": entry.license, "model": report["model"]},
    )
    client.set_registered_model_alias(name, "champion", version.version)
    return str(version.version)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", type=Category, choices=list(Category))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args(argv)
    path = args.report or REPORTS / f"{args.category}-test.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    rules = load_rules()[args.category]
    champion = champion_report(args.category) if args.promote else None
    problems = check(report, rules, champion)
    if report.get("fingerprint") != fingerprint(args.category):
        problems.append("the report was measured with another model or policy: evaluate again")
    for problem in problems:
        print(f"REFUSED {args.category}: {problem}")
    for gap in _below(report, rules["target"]):
        print(f"target not reached, {args.category}: {gap}")
    if problems:
        return 1
    print(f"ACCEPTED {args.category}: {report['model']} {report['model_version']}")
    if args.promote:
        print(f"champion: version {promote(report, args.category)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
