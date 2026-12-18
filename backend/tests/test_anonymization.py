import numpy as np
import pytest

from app.anonymization.anonymization_engine import AnonymizationEngine, Region
from app.anonymization.pixelate import pixelate
from app.core.config import AnonymizationSettings, Method
from app.detection.base_detector import Image

BOX = (40, 30, 140, 130)


@pytest.fixture
def engine() -> AnonymizationEngine:
    return AnonymizationEngine(AnonymizationSettings())


@pytest.mark.parametrize("method", list(Method))
def test_only_the_region_changes(engine: AnonymizationEngine, noise: Image, method: Method) -> None:
    before = noise.copy()
    output = engine.apply(noise, [Region(BOX, method)])
    changed = (output != before).any(axis=2)
    inside = np.zeros_like(changed)
    inside[30:130, 40:140] = True
    assert changed[inside].mean() > 0.95
    assert not changed[~inside].any()
    assert np.array_equal(noise, before), "the input must not be modified"


@pytest.mark.parametrize("method", list(Method))
@pytest.mark.parametrize("surroundings", [0, 255])
def test_region_does_not_depend_on_its_surroundings(
    engine: AnonymizationEngine, noise: Image, method: Method, surroundings: int
) -> None:
    other = np.full_like(noise, surroundings)
    other[30:130, 40:140] = noise[30:130, 40:140]
    first = engine.apply(noise, [Region(BOX, method)])
    second = engine.apply(other, [Region(BOX, method)])
    assert np.array_equal(first[30:130, 40:140], second[30:130, 40:140])


def test_black_box_is_black(engine: AnonymizationEngine, noise: Image) -> None:
    output = engine.apply(noise, [Region(BOX, Method.BLACK_BOX)])
    assert not output[30:130, 40:140].any()


def test_pixelation_keeps_few_distinct_values(noise: Image) -> None:
    mosaic = pixelate(noise, blocks=8)
    assert len(np.unique(mosaic.reshape(-1, 3), axis=0)) <= 8 * 5


@pytest.mark.parametrize("size", [(1, 1), (3, 5), (8, 8), (2, 40)])
def test_tiny_regions_are_never_left_intact(size: tuple[int, int]) -> None:
    region = np.random.default_rng(1).integers(0, 256, (*size, 3), dtype=np.uint8)
    mosaic = pixelate(region, blocks=8)
    assert mosaic.shape == region.shape
    if region.size > 3:
        assert not np.array_equal(mosaic, region)


@pytest.mark.parametrize("reverse", [False, True])
def test_strongest_method_wins_on_overlap(
    engine: AnonymizationEngine, noise: Image, reverse: bool
) -> None:
    regions = [
        Region((20, 20, 100, 100), Method.BLACK_BOX),
        Region((60, 60, 160, 160), Method.GAUSSIAN_BLUR),
        Region((10, 80, 90, 150), Method.PIXELATION),
    ]
    output = engine.apply(noise, regions[::-1] if reverse else regions)
    assert not output[20:100, 20:100].any()
    # Blur alone, outside the two other regions.
    assert output[110:150, 100:150].std() < noise[110:150, 100:150].std() / 3


def test_no_region_returns_an_identical_copy(engine: AnonymizationEngine, noise: Image) -> None:
    output = engine.apply(noise, [])
    assert np.array_equal(output, noise)
    assert output is not noise
