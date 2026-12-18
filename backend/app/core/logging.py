"""Logging setup.

Rule for the whole code base: log identifiers, counts, durations and error types only.
File names, image content, extracted text and box coordinates are never logged.
"""

import logging


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
