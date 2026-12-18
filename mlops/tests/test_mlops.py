import json
from pathlib import Path
from typing import Any

import pytest

from app.core.config import Category
from mlops import gate
from mlops.common import Target
from mlops.fetch_wider import parse_labels
from mlops.metrics import Tally, covered_fraction, wilson_low

FACE = Target(bbox=(0, 0, 100, 100), tags=["large"])
SMALL = Target(bbox=(200, 200, 210, 210), tags=["small"])
IGNORED = Target(bbox=(400, 400, 405, 405), ignore=True)


def test_union_of_regions_covers_the_target() -> None:
    assert covered_fraction((0, 0, 10, 10), [(0, 0, 5, 10), (5, 0, 10, 10)]) == 1.0
    assert covered_fraction((0, 0, 10, 10), [(0, 0, 5, 10), (2, 0, 5, 10)]) == 0.5
    assert covered_fraction((0, 0, 10, 10), []) == 0.0


def test_tally() -> None:
    tally = Tally()
    detections = [
        ((2, 2, 100, 100), 0.9),  # right
        ((0, 0, 96, 96), 0.6),  # duplicate of the same face
        ((300, 300, 340, 340), 0.8),  # nothing there
        ((400, 400, 405, 405), 0.8),  # ignored face
        ((200, 200, 210, 210), 0.2),  # right, but below the threshold
    ]
    tally.add([FACE, SMALL, IGNORED], detections, [(0, 0, 110, 110)], threshold=0.5)
    summary = tally.summary()
    assert summary["targets"] == 2
    assert summary["recall"] == 0.5
    assert summary["covered_recall"] == 0.5
    assert summary["false_alarms"] == 2
    assert summary["precision"] == pytest.approx(1 / 3, abs=1e-3)
    assert tally.by_tag["small"] == [1, 0, 0]
    # Ranking: hit, miss, miss, hit -> 0.5 * 1 + 0.5 * 0.5
    assert summary["ap50"] == pytest.approx(0.75)


def test_perfect_and_empty_detectors() -> None:
    perfect, empty = Tally(), Tally()
    perfect.add([FACE], [(FACE.bbox, 0.9)], [FACE.bbox], 0.5)
    empty.add([FACE], [], [], 0.5)
    assert perfect.summary()["ap50"] == 1.0
    assert empty.summary()["ap50"] == 0.0
    assert empty.summary()["recall"] == 0.0


def test_confidence_bound_reflects_the_sample_size() -> None:
    assert wilson_low(98, 100) < 0.95
    assert wilson_low(9800, 10000) > 0.97
    assert wilson_low(0, 0) == 0.0


def test_wider_labels() -> None:
    text = (
        "0--Parade/a.jpg\n2\n10 20 30 60 2 0 0 0 1 0\n5 5 4 4 0 0 0 0 0 0\n"
        "0--Parade/b.jpg\n0\n0 0 0 0 0 0 0 0 0 0\n"
    )
    labels = parse_labels(text)
    large, tiny = labels["0--Parade/a.jpg"]
    assert large.bbox == (10, 20, 40, 80)
    assert large.tags == ["large", "blurred", "occluded"]
    assert tiny.ignore
    assert labels["0--Parade/b.jpg"] == []


def report(recall: float, dark: float = 0.9) -> dict[str, object]:
    def condition(value: float) -> dict[str, object]:
        point = {"covered_recall": value, "precision": 0.9, "targets": 100}
        return {"hidden": point, "hidden_or_flagged": point}

    return {
        "category": "face",
        "model": "m",
        "model_version": "1",
        "split": "test",
        "conditions": {"clean": condition(recall), "dark": condition(dark)},
    }


RULES = {
    "minimum": {"clean": {"hidden.covered_recall": 0.8}, "dark": {"hidden.covered_recall": 0.5}},
    "target": {"clean": {"hidden.covered_recall": 0.98}},
    "max_regression": 0.01,
}


@pytest.mark.parametrize(
    ("candidate", "champion", "accepted"),
    [
        (report(0.85), None, True),
        (report(0.79), None, False),
        (report(0.85, dark=0.4), None, False),  # difficult cases count on their own
        (report(0.85), report(0.90), False),
        (report(0.895), report(0.90), True),
        ({**report(0.99), "conditions": {}}, None, False),  # a missing measure never passes
        ({**report(0.99), "split": "validation"}, None, False),
    ],
)
def test_gate(candidate: dict[str, Any], champion: dict[str, Any] | None, accepted: bool) -> None:
    assert (gate.check(candidate, RULES, champion) == []) is accepted


def test_gate_command_fails_below_the_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gate, "REPORTS", tmp_path)
    monkeypatch.setattr(gate, "load_rules", lambda: {Category.FACE: RULES})
    current = {"fingerprint": gate.fingerprint(Category.FACE)}
    (tmp_path / "face-test.json").write_text(json.dumps(report(0.5) | current))
    assert gate.main(["face"]) == 1
    assert "REFUSED" in capsys.readouterr().out
    (tmp_path / "face-test.json").write_text(json.dumps(report(0.9) | current))
    assert gate.main(["face"]) == 0
    assert "target not reached" in capsys.readouterr().out
    (tmp_path / "face-test.json").write_text(json.dumps(report(0.9) | {"fingerprint": "old"}))
    assert gate.main(["face"]) == 1
