"""End-to-end checks with the real models.

These are functional tests on variants of one photograph. They are NOT an evaluation: recall,
precision and mAP need an annotated dataset (phase 8).
"""

from collections.abc import Callable

import cv2
import numpy as np
import pytest
from PIL import Image as PilImage
from PIL import ImageDraw, ImageFont
from skimage import data as sample_images

from app.core.config import Category, Method, Policy, Settings
from app.detection.base_detector import BaseDetector, BBox, Image
from app.detection.face_detector import RetinaFaceDetector, YuNetDetector
from app.detection.geometry import area, intersection
from app.detection.plate_detector import PlateDetector
from app.pipeline.orchestrator import Pipeline
from app.pipeline.validator import ValidationStatus

from .conftest import ASTRONAUT_FACE

pytestmark = pytest.mark.models


def iou(a: BBox, b: BBox) -> float:
    inter = intersection(a, b)
    return inter / (area(a) + area(b) - inter)


@pytest.fixture(scope="module", params=["retinaface", "yunet"])
def detector(request: pytest.FixtureRequest, model_settings: Settings) -> BaseDetector:
    if request.param == "retinaface":
        return RetinaFaceDetector(model_settings.models_dir)
    return YuNetDetector(model_settings.models_dir)


@pytest.fixture(scope="module")
def pipeline(model_settings: Settings) -> Pipeline:
    return Pipeline.from_settings(model_settings)


def test_box_matches_the_annotation(detector: BaseDetector, astronaut: Image) -> None:
    (found,) = detector.detect(astronaut, 0.5)
    assert found.type is Category.FACE
    assert found.confidence > 0.8
    assert iou(found.bbox, ASTRONAUT_FACE) > 0.75


def test_images_without_face(detector: BaseDetector) -> None:
    assert detector.detect(np.full((480, 640, 3), 128, np.uint8), 0.5) == []
    cat = np.ascontiguousarray(sample_images.chelsea()[:, :, ::-1])
    assert detector.detect(cat, 0.5) == []


def test_several_faces_and_dark_or_rotated_ones(detector: BaseDetector, astronaut: Image) -> None:
    dark = (astronaut * 0.15).astype(np.uint8)
    mosaic = np.hstack([astronaut, dark, cv2.rotate(astronaut, cv2.ROTATE_180)])
    x0, y0, x1, y1 = ASTRONAUT_FACE
    expected = [
        ASTRONAUT_FACE,
        (x0 + 512, y0, x1 + 512, y1),
        (1024 + 512 - x1, 512 - y1, 1024 + 512 - x0, 512 - y0),
    ]
    found = detector.detect(mosaic, 0.5)
    for face in expected:
        assert max(iou(d.bbox, face) for d in found) > 0.6


def test_small_face_in_a_large_image_is_found_thanks_to_tiles(
    detector: BaseDetector, astronaut: Image
) -> None:
    """The face is 20 px wide in a 4000 px image: downscaling alone would make it 4 to 6 px."""
    canvas = np.full((3000, 4000, 3), 90, np.uint8)
    small = cv2.resize(astronaut, (106, 106), interpolation=cv2.INTER_AREA)
    canvas[2000:2106, 3000:3106] = small
    scale = 106 / 512
    x0, y0, x1, y1 = ASTRONAUT_FACE
    face = (
        round(3000 + x0 * scale),
        round(2000 + y0 * scale),
        round(3000 + x1 * scale),
        round(2000 + y1 * scale),
    )
    found = detector.detect(canvas, 0.5)
    assert max((iou(d.bbox, face) for d in found), default=0) > 0.5


def test_enlargement_keeps_image_coordinates(model_settings: Settings, astronaut: Image) -> None:
    detector = RetinaFaceDetector(model_settings.models_dir, enlargement=2.0)
    found = detector.detect(astronaut, 0.5)
    assert max(iou(d.bbox, ASTRONAUT_FACE) for d in found) > 0.75


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
@pytest.mark.parametrize("method", list(Method))
def test_pipeline_hides_the_face(
    pipeline: Pipeline,
    policy: Policy,
    astronaut: Image,
    encode: Callable[..., bytes],
    method: Method,
    image_format: str,
) -> None:
    result = pipeline.process_image(
        encode(astronaut, image_format), policy.with_method(Category.FACE, method)
    )
    (decision,) = (d for d in result.report.decisions if d.detection.type is Category.FACE)
    assert decision.anonymize
    assert intersection(decision.region, ASTRONAUT_FACE) == area(ASTRONAUT_FACE)
    assert result.report.validation.status is ValidationStatus.PASSED
    assert result.report.validation.independently_checked == [Category.FACE]


def test_document_is_anonymized_and_its_text_stays_private(
    pipeline: Pipeline,
    policy: Policy,
    encode: Callable[..., bytes],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A document drawn here, with invented data, goes through OCR, NER and patterns."""
    lines = [
        ("Nom : Karim Benjelloun", "Karim Benjelloun"),
        ("CIN : AB123456", "AB123456"),
        ("Courriel : karim.b@example.org", "karim.b@example.org"),
        ("Total : 120,00 MAD", None),
    ]
    page = PilImage.new("RGB", (900, 420), "white")
    canvas, font = ImageDraw.Draw(page), ImageFont.load_default(30)
    boxes = []
    for number, (line, secret) in enumerate(lines):
        position = (50, 60 + 80 * number)
        canvas.text(position, line, "black", font)
        if secret:
            x = position[0] + canvas.textlength(line[: -len(secret)], font)
            boxes.append(canvas.textbbox((x, position[1]), secret, font))
    pixels = np.ascontiguousarray(np.asarray(page)[:, :, ::-1])
    with caplog.at_level("DEBUG"):
        result = pipeline.process_image(encode(pixels), policy)
    output = cv2.imdecode(np.frombuffer(result.data, np.uint8), cv2.IMREAD_COLOR)
    for x0, y0, x1, y1 in boxes:
        hidden = (output[int(y0) : int(y1), int(x0) : int(x1)] == 0).all(axis=2)
        assert hidden.mean() > 0.97
    assert np.array_equal(output[290:340], pixels[290:340]), "ordinary text is untouched"
    labels = {d.detection.label for d in result.report.decisions}
    assert {"labelled_name", "moroccan_id_card", "email"} <= labels
    for text in ("Karim", "Benjelloun", "AB123456", "example.org"):
        assert text not in result.report.model_dump_json() + caplog.text


def test_plate_detector_on_pictures_without_plate(model_settings: Settings) -> None:
    detector = PlateDetector(model_settings.models_dir)
    for name in ("chelsea", "coffee"):
        picture = np.ascontiguousarray(getattr(sample_images, name)()[:, :, ::-1])
        assert detector.detect(picture, 0.5) == []


def test_plate_detector_on_a_drawn_plate(model_settings: Settings) -> None:
    """An invented plate on a drawn car rear; real plates are measured in mlops/."""
    scene = np.full((720, 960, 3), (120, 125, 120), np.uint8)
    cv2.rectangle(scene, (200, 180), (760, 600), (40, 30, 130), -1)
    cv2.rectangle(scene, (280, 210), (680, 350), (70, 60, 50), -1)
    cv2.rectangle(scene, (210, 400), (290, 450), (30, 30, 220), -1)
    cv2.rectangle(scene, (670, 400), (750, 450), (30, 30, 220), -1)
    plate = (370, 430, 590, 480)
    cv2.rectangle(scene, plate[:2], plate[2:], (240, 240, 240), -1)
    cv2.rectangle(scene, plate[:2], plate[2:], (10, 10, 10), 2)
    cv2.putText(scene, "12345 A 6", (382, 467), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 3)
    found = PlateDetector(model_settings.models_dir).detect(scene, 0.3)
    assert max((iou(d.bbox, plate) for d in found), default=0) > 0.6
