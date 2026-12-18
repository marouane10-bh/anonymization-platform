"""Shared fixtures.

The only real face used is NASA's public-domain portrait of an astronaut, read from the
installed scikit-image package: no photograph of a person is stored in this repository.
"""

import io
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PilImage
from skimage import data as sample_images

from app.core.config import Category, Policy, Settings, load_policy
from app.core.exceptions import ModelUnavailableError
from app.detection.base_detector import BaseDetector, BBox, Detection, Image
from app.detection.detection_manager import DetectionManager
from app.detection.model_store import load_manifest, resolve_model

# Face outline on the 512x512 portrait, set by hand (hairline to chin) and checked by eye.
ASTRONAUT_FACE: BBox = (175, 65, 272, 182)


class StubDetector(BaseDetector):
    """Replaces a model to test the logic around it. Never used outside the tests."""

    category = Category.FACE
    name = "stub"
    version = "test"

    def __init__(self, *passes: list[tuple[BBox, float]]) -> None:
        """One list of results per successive call; the last one repeats."""
        self._passes = list(passes) or [[]]

    def detect(self, image: Image, threshold: float, text: object = None) -> list[Detection]:
        found = self._passes.pop(0) if len(self._passes) > 1 else self._passes[0]
        return [
            Detection(
                type=self.category, bbox=box, confidence=c, model_name="stub", model_version="test"
            )
            for box, c in found
            if c >= threshold
        ]


def manager(*passes: list[tuple[BBox, float]]) -> DetectionManager:
    detector = StubDetector(*passes)
    return DetectionManager({Category.FACE: lambda: detector})


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        frontend_dir=tmp_path / "no-frontend",
        logins_per_minute=100,
    )


@pytest.fixture
def policy(settings: Settings) -> Policy:
    return load_policy(settings.policy_path)


@pytest.fixture(scope="session")
def astronaut() -> Image:
    return np.ascontiguousarray(sample_images.astronaut()[:, :, ::-1])


@pytest.fixture
def noise() -> Image:
    return np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8)


@pytest.fixture
def encode() -> Callable[..., bytes]:
    def _encode(pixels: Image, image_format: str = "PNG", **options: object) -> bytes:
        buffer = io.BytesIO()
        PilImage.fromarray(pixels[:, :, ::-1]).save(buffer, image_format, **options)
        return buffer.getvalue()

    return _encode


@pytest.fixture(scope="session")
def model_settings() -> Settings:
    """Settings with verified weights. Skips without them, unless ANON_REQUIRE_MODELS is set."""
    settings = Settings(_env_file=None)
    try:
        for name in load_manifest(settings.models_dir):
            resolve_model(settings.models_dir, name)
    except ModelUnavailableError as exc:
        if os.environ.get("ANON_REQUIRE_MODELS"):
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    return settings
