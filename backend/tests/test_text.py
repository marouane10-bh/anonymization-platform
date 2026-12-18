"""Classification and coordinates of sensitive text, with a scripted OCR engine."""

from collections.abc import Sequence

import numpy as np
import pytest

from app.core.config import Policy, TextPattern
from app.detection.ner_detector import SensitiveSpan, SensitiveTextClassifier
from app.detection.text_detector import TextDetector, Word, group_rows

BLANK = np.zeros((400, 1000, 3), np.uint8)


class ScriptedOcr:
    name = "scripted"
    version = "1"

    def __init__(self, words: Sequence[Word]) -> None:
        self._words = list(words)

    def read(self, image):
        return self._words


@pytest.fixture(scope="module")
def patterns_only() -> SensitiveTextClassifier:
    return SensitiveTextClassifier([])


def labels(classifier: SensitiveTextClassifier, policy: Policy, text: str) -> dict[str, str]:
    return {s.label: text[s.start : s.end] for s in classifier.classify(text, policy.text)}


@pytest.mark.parametrize(
    ("text", "label", "value"),
    [
        ("Contact: a.b-c@mail.example.ma svp", "email", "a.b-c@mail.example.ma"),
        ("write to jane @ example . org", "email", "jane @ example . org"),
        ("Tél. 06 12 34 56 78", "phone", "06 12 34 56 78"),
        ("Call +212 612-345678 now", "phone", "+212 612-345678"),
        ("CIN : AB123456", "moroccan_id_card", "AB123456"),
        ("IBAN FR76 3000 6000 0112 3456 7890 189", "iban", "FR76 3000 6000 0112 3456 7890 189"),
        ("Carte 4111 1111 1111 1111", "payment_card", "4111 1111 1111 1111"),
        ("Né(e) le 12/03/1990 à Fès", "date_of_birth", "12/03/1990"),
        ("Date of birth: 1990-03-12", "date_of_birth", "1990-03-12"),
        ("NOM : EL AMRANI", "labelled_name", "EL AMRANI"),
        ("Last name: O'Neil", "labelled_name", "O'Neil"),
        ("Adresse : 12 rue des Lilas, Rabat", "labelled_address", "12 rue des Lilas, Rabat"),
    ],
)
def test_patterns(
    patterns_only: SensitiveTextClassifier, policy: Policy, text: str, label: str, value: str
) -> None:
    assert labels(patterns_only, policy, text).get(label) == value


@pytest.mark.parametrize(
    "text", ["Facture n° 2024-118", "Total: 1 250,00 MAD", "Version 2.10.3", "Page 12 sur 30"]
)
def test_ordinary_text_is_not_sensitive(
    patterns_only: SensitiveTextClassifier, policy: Policy, text: str
) -> None:
    assert labels(patterns_only, policy, text) == {}


def test_only_the_sensitive_words_are_located(
    patterns_only: SensitiveTextClassifier, policy: Policy
) -> None:
    words = [
        Word("Contact:", (10, 10, 100, 30), 0.99),
        Word("jane@example.org", (110, 10, 300, 30), 0.9),
        Word("merci", (310, 10, 360, 30), 0.99),
    ]
    detector = TextDetector(ScriptedOcr(words[::-1]), patterns_only)
    (found,) = detector.detect(BLANK, 0.2, policy.text)
    assert found.bbox == (110, 10, 300, 30)
    assert found.label == "email"
    assert found.confidence == pytest.approx(0.9 * 0.95)
    assert "jane" not in found.model_dump_json()


def test_label_and_value_in_separate_boxes_are_joined(
    patterns_only: SensitiveTextClassifier, policy: Policy
) -> None:
    words = [Word("Nom :", (10, 12, 60, 30), 1.0), Word("ALAMI", (120, 10, 200, 32), 1.0)]
    (found,) = TextDetector(ScriptedOcr(words), patterns_only).detect(BLANK, 0.2, policy.text)
    assert found.bbox == (120, 10, 200, 32)


def test_position_inside_a_whole_line_is_estimated(
    patterns_only: SensitiveTextClassifier, policy: Policy
) -> None:
    line = Word("mail: jane@example.org fin", (0, 0, 260, 20), 1.0)  # 10 px per character
    (found,) = TextDetector(ScriptedOcr([line]), patterns_only).detect(BLANK, 0.2, policy.text)
    assert found.bbox[0] <= 60
    assert found.bbox[2] >= 220
    assert found.bbox[0] >= 40
    assert found.bbox[2] <= 241


def test_rows_and_columns() -> None:
    words = [
        Word("a", (0, 0, 10, 10), 1),
        Word("far", (500, 0, 520, 10), 1),
        Word("b", (12, 1, 20, 11), 1),
        Word("below", (0, 30, 10, 40), 1),
    ]
    assert [[w.text for w in row] for row in group_rows(words)] == [["a", "b"], ["far"], ["below"]]


def test_catastrophic_pattern_is_interrupted(
    patterns_only: SensitiveTextClassifier, policy: Policy
) -> None:
    slow = policy.text.model_copy(update={"patterns": {"bad": TextPattern(regex=r"(a|aa|a?)+$")}})
    with pytest.raises(TimeoutError):
        patterns_only.classify("a" * 60 + "!", slow)


def test_names_are_found_by_the_language_models(model_settings, policy: Policy) -> None:
    classifier = SensitiveTextClassifier(model_settings.spacy_models)
    for text, name in [
        ("Le rapport a été signé par Claire Fontaine hier à Lyon.", "Claire Fontaine"),
        ("The report was signed by Margaret Thompson in London.", "Margaret Thompson"),
    ]:
        spans = [s for s in classifier.classify(text, policy.text) if s.label == "person"]
        assert any(name in text[s.start : s.end] for s in spans)
        assert all(isinstance(s, SensitiveSpan) and s.confidence == 0.6 for s in spans)
