import numpy as np

from app.detection.geometry import expand, intersection, suppress_duplicates, tiles


def test_expand_adds_margin_and_stays_inside() -> None:
    assert expand((10, 20, 30, 60), 0.5, 100, 100) == (0, 0, 40, 80)
    assert expand((90, 90, 100, 100), 0.5, 100, 100) == (85, 85, 100, 100)


def test_intersection_of_disjoint_boxes_is_zero() -> None:
    assert intersection((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert intersection((0, 0, 10, 10), (5, 5, 15, 15)) == 25


def test_duplicates_are_suppressed() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    assert suppress_duplicates(boxes, np.array([0.8, 0.9, 0.5])) == [1, 2]


def test_partial_box_inside_a_better_one_is_suppressed() -> None:
    boxes = np.array([[0, 0, 100, 100], [0, 0, 100, 20]], dtype=float)
    assert suppress_duplicates(boxes, np.array([0.9, 0.6])) == [0]


def test_large_box_is_never_dropped_for_a_small_one() -> None:
    boxes = np.array([[0, 0, 100, 100], [0, 0, 100, 20]], dtype=float)
    assert suppress_duplicates(boxes, np.array([0.6, 0.9])) == [1, 0]


def test_tiles_cover_every_pixel() -> None:
    for width, height in [(50, 70), (100, 100), (101, 99), (333, 257)]:
        seen = np.zeros((height, width), dtype=bool)
        for x0, y0, x1, y1 in tiles(width, height, size=100, overlap=20):
            assert x1 - x0 <= 100
            assert y1 - y0 <= 100
            seen[y0:y1, x0:x1] = True
        assert seen.all()
