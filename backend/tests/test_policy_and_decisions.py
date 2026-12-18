from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import (
    AnonymizationSettings,
    Category,
    CategoryPolicy,
    LowConfidenceAction,
    Method,
    Policy,
    load_policy,
)
from app.core.exceptions import ConfigurationError
from app.detection.base_detector import Detection
from app.pipeline.decision_engine import Band, decide


def face(confidence: float) -> Detection:
    return Detection(
        type=Category.FACE,
        bbox=(10, 10, 30, 30),
        confidence=confidence,
        model_name="m",
        model_version="1",
    )


@pytest.mark.parametrize(
    ("confidence", "band", "anonymize", "review"),
    [
        (0.97, Band.HIGH, True, False),
        (0.90, Band.HIGH, True, False),
        (0.89, Band.MEDIUM, True, True),
        (0.30, Band.MEDIUM, True, True),
        (0.29, Band.LOW, False, True),
        (0.20, Band.LOW, False, True),
    ],
)
def test_confidence_bands(
    policy: Policy, confidence: float, band: Band, anonymize: bool, review: bool
) -> None:
    (decision,) = decide([face(confidence)], policy, 100, 100)
    assert (decision.band, decision.anonymize, decision.needs_review) == (band, anonymize, review)
    assert (decision.method is not None) is anonymize
    assert decision.region == (6, 6, 34, 34)


def test_no_detection_is_dropped(policy: Policy) -> None:
    assert len(decide([face(c / 100) for c in range(101)], policy, 100, 100)) == 101


def test_low_confidence_can_be_anonymized(policy: Policy) -> None:
    rule = policy.categories[Category.FACE].model_copy(
        update={"low_confidence_action": LowConfidenceAction.ANONYMIZE}
    )
    strict = policy.model_copy(
        update={"categories": {Category.FACE: CategoryPolicy(**rule.model_dump())}}
    )
    (decision,) = decide([face(0.25)], strict, 100, 100)
    assert decision.anonymize
    assert decision.needs_review


def test_override_changes_the_digest_but_not_the_loaded_policy(policy: Policy) -> None:
    changed = policy.with_method(Category.FACE, Method.BLACK_BOX)
    assert changed.categories[Category.FACE].method is Method.BLACK_BOX
    assert policy.categories[Category.FACE].method is Method.GAUSSIAN_BLUR
    assert changed.digest != policy.digest


def test_unordered_thresholds_are_rejected() -> None:
    with pytest.raises(ValidationError):
        CategoryPolicy(
            method=Method.BLACK_BOX, auto_threshold=0.5, review_threshold=0.8, detection_floor=0.3
        )


def test_ineffective_strengths_are_rejected() -> None:
    with pytest.raises(ValidationError):
        AnonymizationSettings(blur_strength=0.01)
    with pytest.raises(ValidationError):
        AnonymizationSettings(pixelation_blocks=64)


@pytest.mark.parametrize(
    "content", ["", "version: 1", "a: [", "version: '1'\ncategories: {}\nx: 1"]
)
def test_invalid_policy_file(tmp_path: Path, content: str) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(content)
    with pytest.raises(ConfigurationError):
        load_policy(path)
