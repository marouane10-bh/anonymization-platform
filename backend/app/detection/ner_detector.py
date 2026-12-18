"""Classify text: named entities (spaCy) and configurable patterns. Never logs any text."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import regex

from app.core.config import TextSettings
from app.core.exceptions import ModelUnavailableError

# Protects the service against a pattern with catastrophic backtracking.
_PATTERN_TIMEOUT_SECONDS = 1.0


@dataclass(frozen=True)
class SensitiveSpan:
    start: int
    end: int
    label: str
    confidence: float


class SensitiveTextClassifier:
    def __init__(self, models: Sequence[str]) -> None:
        self._pipelines: list[Any] = []
        self._lock = threading.Lock()
        if models:
            try:
                import spacy  # slow to import, and not needed for patterns alone
            except ImportError as exc:
                raise ModelUnavailableError("spaCy is not installed") from exc
        for name in models:
            try:
                # Only the entity recognizer and what it needs.
                self._pipelines.append(
                    spacy.load(name, exclude=["parser", "lemmatizer", "attribute_ruler"])
                )
            except (OSError, ValueError, ImportError) as exc:
                raise ModelUnavailableError(f"The spaCy model '{name}' is not installed") from exc
        self.version = "+".join(f"{p.meta['lang']}_{p.meta['name']}" for p in self._pipelines)
        self.version += f"-{self._pipelines[0].meta['version']}" if self._pipelines else "patterns"

    def classify(self, text: str, settings: TextSettings) -> list[SensitiveSpan]:
        spans = []
        for label, rule in settings.patterns.items():
            pattern = regex.compile(rule.regex, regex.IGNORECASE if rule.ignore_case else 0)
            for match in pattern.finditer(text, timeout=_PATTERN_TIMEOUT_SECONDS):
                group = "value" if "value" in pattern.groupindex else 0
                start, end = match.span(group)
                if end > start:
                    spans.append(SensitiveSpan(start, end, label, rule.confidence))
        with self._lock:
            for pipeline in self._pipelines:
                for entity in pipeline(text).ents:
                    if entity.label_ in settings.ner_labels:
                        spans.append(
                            SensitiveSpan(
                                entity.start_char,
                                entity.end_char,
                                "person",
                                settings.ner_confidence,
                            )
                        )
        return spans
