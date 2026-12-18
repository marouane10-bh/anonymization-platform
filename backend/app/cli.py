"""Command line: anonymize one image or video, or every one in a folder."""

import argparse
import shutil
import sys
from pathlib import Path

from app.core.config import Category, Method, Policy, Settings, load_policy
from app.core.exceptions import AnonymizationError, InvalidMediaError
from app.core.logging import configure_logging
from app.pipeline.orchestrator import Pipeline, ProcessingReport, private_workspace
from app.pipeline.validator import ValidationStatus
from app.video.frame_extractor import looks_like_mp4

EXIT_OK, EXIT_ERROR, EXIT_REVIEW = 0, 1, 2
_EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "MP4": "mp4"}


def _collect(source: Path) -> list[Path]:
    """Every regular file: the decoder decides what is a picture, not the extension."""
    if source.is_dir():
        return sorted(p for p in source.rglob("*") if p.is_file() and not p.is_symlink())
    return [source]


def _process(
    pipeline: Pipeline, settings: Settings, policy: Policy, path: Path, output: Path
) -> ProcessingReport:
    """Write the anonymized file to `output` and return its report."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        video = looks_like_mp4(stream.read(12))
    if size > (settings.max_video_bytes if video else settings.max_file_bytes):
        raise InvalidMediaError("The file is too large")
    if video:
        return pipeline.process_video(path, output, policy)
    result = pipeline.process_image(path.read_bytes(), policy)
    output.write_bytes(result.data)
    return result.report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="anonymize", description=__doc__)
    parser.add_argument("input", type=Path, help="image, video or folder")
    parser.add_argument("output", type=Path, help="output folder")
    for category in Category:
        option = f"--{category.value.replace('_', '-')}"
        parser.add_argument(option, dest=category.value, type=Method, choices=list(Method))
    args = parser.parse_args(argv)

    if not args.input.exists():
        parser.error("the input does not exist")
    source, destination = args.input.resolve(), args.output.resolve()
    if source.is_dir() and destination.is_relative_to(source):
        parser.error("the output folder must be outside the input folder")

    settings = Settings()
    configure_logging("WARNING")
    processed = review = skipped = errors = 0
    uncovered: set[str] = set()
    try:
        policy = load_policy(settings.policy_path)
        for category in Category:
            if (method := getattr(args, category.value)) is not None:
                policy = policy.with_method(category, method)
        pipeline = Pipeline.from_settings(settings)
        files = _collect(source)
        destination.mkdir(parents=True, exist_ok=True)
        for number, path in enumerate(files, start=1):
            # Files are designated by position: a file name may contain a person's name.
            label = f"[{number}/{len(files)}]"
            with private_workspace() as folder:
                output = Path(folder) / "output"
                try:
                    report = _process(pipeline, settings, policy, path, output)
                except InvalidMediaError as exc:
                    skipped += 1
                    print(f"{label} NOT PROCESSED: {exc}", file=sys.stderr)
                    continue
                except OSError as exc:
                    errors += 1
                    print(f"{label} ERROR: {type(exc).__name__}", file=sys.stderr)
                    continue
                passed = report.validation.status is ValidationStatus.PASSED
                target = destination if passed else destination / "to_review"
                target.mkdir(exist_ok=True)
                name = report.processing_id
                shutil.copyfile(output, target / f"{name}.{_EXTENSIONS[report.input_format]}")
            (target / f"{name}.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
            processed += 1
            review += not passed
            uncovered.update(report.validation.unchecked_categories)
            treated = sum(d.anonymize for d in report.decisions)
            print(
                f"{label} {name}: {len(report.decisions)} detected, {treated} anonymized, "
                f"validation {report.validation.status} ({report.duration_ms} ms)"
            )
            for reason in [*report.validation.reasons, *report.warnings]:
                print(f"    - {reason}")
    except AnonymizationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    print(f"\n{processed} processed, {review} to review, {skipped} not processed, {errors} errors")
    if uncovered:
        print(f"NOT CHECKED in some files: {', '.join(sorted(uncovered))}")
    if skipped or errors:
        return EXIT_ERROR
    return EXIT_REVIEW if review else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
