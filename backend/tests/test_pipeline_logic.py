"""Orchestrator, manager and validator behavior, with stub detectors."""

import logging
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from app.core.config import Category, Policy, Settings
from app.core.exceptions import ModelUnavailableError, RequiredDetectorUnavailableError
from app.detection.base_detector import Image
from app.detection.detection_manager import CoverageStatus, DetectionManager, primary_detectors
from app.detection.model_store import resolve_model
from app.pipeline.decision_engine import decide
from app.pipeline.orchestrator import Pipeline
from app.pipeline.validator import ResidualKind, ValidationStatus, Validator

from .conftest import StubDetector, manager

BOX = (50, 50, 110, 120)


def unavailable() -> StubDetector:
    raise ModelUnavailableError("missing weights")


@pytest.fixture
def run(settings: Settings, policy: Policy, noise: Image, encode: Callable[..., bytes]):
    def _run(primary: DetectionManager, independent: DetectionManager | None = None):
        pipeline = Pipeline(settings, primary, independent or manager([]))
        return pipeline.process_image(encode(noise), policy).report

    return _run


def test_clean_run_passes_and_declares_what_is_not_covered(run) -> None:
    report = run(manager([(BOX, 0.95)], []))
    assert report.validation.status is ValidationStatus.PASSED
    assert report.validation.reasons == []
    assert report.validation.checked_categories == [Category.FACE]
    assert set(report.validation.unchecked_categories) == {
        Category.LICENSE_PLATE,
        Category.SENSITIVE_TEXT,
    }
    assert "does not guarantee" in report.validation.disclaimer


@pytest.mark.parametrize(
    ("first", "second", "kind"),
    [
        ([(BOX, 0.95)], [(BOX, 0.4)], ResidualKind.TREATED_REGION),
        ([(BOX, 0.25)], [(BOX, 0.4)], ResidualKind.FLAGGED_ONLY),
        ([], [(BOX, 0.4)], ResidualKind.OUTSIDE),
    ],
)
def test_residual_detection_blocks_validation(run, first, second, kind) -> None:
    report = run(manager(first, second))
    assert report.validation.status is ValidationStatus.REVIEW_REQUIRED
    assert [r.kind for r in report.validation.residuals] == [kind]


def test_independent_detector_alone_can_block(run) -> None:
    report = run(manager([]), manager([(BOX, 0.8)]))
    assert report.validation.status is ValidationStatus.REVIEW_REQUIRED
    assert report.validation.residuals[0].kind is ResidualKind.OUTSIDE


def test_uncertain_detection_needs_review_even_without_residual(run) -> None:
    report = run(manager([(BOX, 0.6)], []))
    assert report.decisions[0].anonymize
    assert report.validation.status is ValidationStatus.REVIEW_REQUIRED


def test_missing_independent_detector_blocks_validation(run) -> None:
    report = run(manager([]), DetectionManager({Category.FACE: unavailable}))
    assert report.validation.status is ValidationStatus.REVIEW_REQUIRED
    assert report.validation.independently_checked == []


def test_missing_required_detector_produces_nothing(run) -> None:
    with pytest.raises(RequiredDetectorUnavailableError, match="face"):
        run(DetectionManager({Category.FACE: unavailable}))


def test_crashing_detector_is_reported_without_its_message(
    policy: Policy, noise: Image, caplog: pytest.LogCaptureFixture
) -> None:
    class Crashing(StubDetector):
        def detect(self, image, threshold, text=None):
            raise RuntimeError("PRIVATE")

    outcome = DetectionManager({Category.FACE: Crashing}).run(
        noise, {Category.FACE: 0.3}, policy.text
    )
    assert outcome.status_of(Category.FACE) is CoverageStatus.FAILED
    assert "PRIVATE" not in outcome.model_dump_json() + caplog.text


def test_untreated_region_fails_validation(policy: Policy, noise: Image) -> None:
    detections = manager([(BOX, 0.95)]).run(noise, {Category.FACE: 0.3}, policy.text).detections
    decisions = decide(detections, policy, noise.shape[1], noise.shape[0])
    result = Validator(manager([]), manager([])).validate(noise, noise, decisions, policy)
    assert result.status is ValidationStatus.FAILED
    assert result.unchanged_regions == [decisions[0].region]


def test_dark_faces_are_not_mistaken_for_untreated_regions(
    settings: Settings, policy: Policy, astronaut: Image, encode: Callable[..., bytes]
) -> None:
    dark = (astronaut * 0.12).astype(np.uint8)
    pipeline = Pipeline(settings, manager([((175, 65, 272, 182), 0.95)], []), manager([]))
    for image_format in ("PNG", "JPEG"):
        report = pipeline.process_image(encode(dark, image_format), policy).report
        assert report.validation.unchanged_regions == []


def test_logs_hold_no_coordinates(run, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG):
        run(manager([((51, 53, 117, 119), 0.95)], []))
    assert "processed id=" in caplog.text
    assert "117" not in caplog.text.replace(caplog.records[-1].args[0], "")


def test_modified_weights_are_refused(settings: Settings, tmp_path: Path) -> None:
    shutil.copy(settings.models_dir / "manifest.yaml", tmp_path)
    with pytest.raises(ModelUnavailableError, match="missing"):
        resolve_model(tmp_path, "yunet")
    (tmp_path / "face_detection_yunet_2026may.onnx").write_bytes(b"tampered")
    with pytest.raises(ModelUnavailableError, match="SHA-256"):
        resolve_model(tmp_path, "yunet")
    missing = primary_detectors(settings.model_copy(update={"models_dir": tmp_path}))
    assert missing.coverage(Category.FACE).status is CoverageStatus.UNAVAILABLE
