"""Attack the anonymization methods, and measure what stays useful.

    python -m mlops.privacy

1. Recognition: can a face recognition model match a hidden face with the original photo of the
   same person? The attacker is strong: they know where the eyes, nose and mouth were.
2. Reversal: the same question after trying to undo the blur (Wiener filter, with the exact
   blur strength) or the mosaic (smooth enlargement).
3. Informed attacker: they own candidate photos, anonymize them the same way, and compare.
4. Utility: does an object detector still find the same objects in the anonymized picture?

The reference photo and the hidden one come from the same picture, which favors the attacker.
"""

import json

import cv2
import numpy as np
from numpy.typing import NDArray

from app.anonymization.anonymization_engine import AnonymizationEngine, Region
from app.core.config import Category, Method, Settings, load_policy
from app.detection.base_detector import BBox, Image
from app.detection.detection_manager import primary_detectors
from app.detection.geometry import expand, suppress_duplicates
from app.detection.model_store import resolve_model
from mlops.common import REPORTS, load
from mlops.metrics import iou

MIN_FACE = 70
SAME_PERSON = 0.363  # cosine threshold published with SFace
JITTER = 3  # pixels between the attacker's box and the real one


def wiener(region: Image, sigma: float) -> Image:
    """Deconvolution by the exact Gaussian kernel, the most favorable case for the attacker."""
    height, width = region.shape[:2]
    pad = min(height, width) // 2
    padded = cv2.copyMakeBorder(region, pad, pad, pad, pad, cv2.BORDER_REFLECT).astype(np.float32)
    fy = np.fft.fftfreq(padded.shape[0])[:, None]
    fx = np.fft.fftfreq(padded.shape[1])[None]
    kernel = np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    inverse = kernel / (kernel**2 + 1e-5)
    channels = [np.real(np.fft.ifft2(np.fft.fft2(padded[:, :, c]) * inverse)) for c in range(3)]
    restored = np.clip(np.stack(channels, axis=-1), 0, 255).astype(np.uint8)
    return np.asarray(restored[pad : pad + height, pad : pad + width], dtype=np.uint8)


class ObjectDetector:
    """YOLOX-S, trained on COCO."""

    def __init__(self, path: str) -> None:
        self._net = cv2.dnn.readNet(path)
        grids, strides = [], []
        for stride in (8, 16, 32):
            rows, columns = np.mgrid[: 640 // stride, : 640 // stride]
            grids.append(np.stack([columns, rows], axis=-1).reshape(-1, 2))
            strides.append(np.full((grids[-1].shape[0], 1), stride))
        self._grid, self._stride = np.concatenate(grids), np.concatenate(strides)

    def detect(self, image: Image) -> list[tuple[int, BBox]]:
        scale = 640 / max(image.shape[:2])
        resized = cv2.resize(image, None, fx=scale, fy=scale)
        canvas = np.full((640, 640, 3), 114, np.float32)
        canvas[: resized.shape[0], : resized.shape[1]] = resized[:640, :640, ::-1]
        self._net.setInput(canvas.transpose(2, 0, 1)[None])
        rows = np.asarray(self._net.forward())[0]
        centers = (rows[:, :2] + self._grid) * self._stride
        sizes = np.exp(rows[:, 2:4]) * self._stride
        scores = rows[:, 4:5] * rows[:, 5:]
        classes, best = scores.argmax(axis=1), scores.max(axis=1)
        boxes = np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1) / scale
        found = []
        for label in np.unique(classes[best > 0.5]):
            chosen = (classes == label) & (best > 0.5)
            for i in suppress_duplicates(boxes[chosen], best[chosen], 0.5, 1.1):
                x0, y0, x1, y1 = boxes[chosen][i]
                found.append((int(label), (int(x0), int(y0), int(x1), int(y1))))
        return found


def agreement(before: list[tuple[int, BBox]], after: list[tuple[int, BBox]]) -> tuple[int, int]:
    remaining, kept = list(after), 0
    for label, box in before:
        match = next((o for o in remaining if o[0] == label and iou(o[1], box) >= 0.5), None)
        if match:
            remaining.remove(match)
            kept += 1
    return kept, len(remaining)


def rank_one(probes: NDArray[np.float32], gallery: NDArray[np.float32]) -> tuple[float, float]:
    similarity = probes @ gallery.T
    ranks = float((similarity.argmax(axis=1) == np.arange(len(probes))).mean())
    return round(ranks, 4), round(float((np.diag(similarity) >= SAME_PERSON).mean()), 4)


def main() -> None:
    settings = Settings()
    policy = load_policy(settings.policy_path)
    models = settings.models_dir
    section = "evaluation_models"
    recognizer = cv2.FaceRecognizerSF.create(str(resolve_model(models, "sface", section)[0]), "")
    objects = ObjectDetector(str(resolve_model(models, "yolox", section)[0]))
    landmarks = cv2.FaceDetectorYN.create(
        str(resolve_model(models, "yunet")[0]), "", (320, 320), 0.8
    )
    faces = primary_detectors(settings)
    engine = AnonymizationEngine(policy.anonymization)
    margin = policy.categories[Category.FACE].margin
    generator = np.random.default_rng(0)

    def embed(image: Image, row: NDArray[np.float32]) -> NDArray[np.float32]:
        vector = recognizer.feature(recognizer.alignCrop(image, row)).ravel()
        return np.asarray(vector / np.linalg.norm(vector), dtype=np.float32)

    def undo(pixels: Image, method: Method) -> Image:
        if method is Method.GAUSSIAN_BLUR:
            sigma = max(1.0, policy.anonymization.blur_strength * max(pixels.shape[:2]))
            return wiener(pixels, sigma)
        blocks = policy.anonymization.pixelation_blocks
        small = cv2.resize(pixels, (blocks, blocks), interpolation=cv2.INTER_AREA)
        size = (pixels.shape[1], pixels.shape[0])
        return np.asarray(cv2.resize(small, size, interpolation=cv2.INTER_CUBIC), dtype=np.uint8)

    def thumbnail(image: Image, box: BBox) -> NDArray[np.float32]:
        x0, y0, x1, y1 = box
        small = cv2.resize(image[y0:y1, x0:x1], (16, 16), interpolation=cv2.INTER_AREA)
        return np.asarray(small, dtype=np.float32).ravel()

    names = ["compressed only", *Method, *(f"{m} reversed" for m in Method if m != "black_box")]
    gallery: list[NDArray[np.float32]] = []
    probes: dict[str, list[NDArray[np.float32]]] = {name: [] for name in names}
    targets: dict[Method, list[NDArray[np.float32]]] = {m: [] for m in Method}
    guesses: dict[Method, list[NDArray[np.float32]]] = {m: [] for m in Method}
    utility = {m: [0, 0, 0] for m in Method}
    for _, image in load("wider_face", "test"):
        height, width = image.shape[:2]
        # Utility: hide every face, as the application does.
        detections = faces.run(image, {Category.FACE: 0.5}, policy.text).detections
        boxes = [expand(d.bbox, margin, width, height) for d in detections]
        reference = objects.detect(image)
        for method in Method:
            hidden = engine.apply(image, [Region(b, method) for b in boxes])
            kept, new = agreement(reference, objects.detect(hidden))
            for i, value in enumerate((len(reference), kept, new)):
                utility[method][i] += value
        # Attacks: faces large enough to be recognized.
        landmarks.setInputSize((width, height))
        rows = landmarks.detect(image)[1]
        for row in rows if rows is not None else []:
            x, y, w, h = (int(v) for v in row[:4])
            if min(w, h) < MIN_FACE or x < 0 or y < 0 or x + w > width or y + h > height:
                continue
            gallery.append(embed(image, row))
            data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 50])[1]
            compressed = np.asarray(cv2.imdecode(data, cv2.IMREAD_COLOR), dtype=np.uint8)
            probes["compressed only"].append(embed(compressed, row))
            box = expand((x, y, x + w, y + h), margin, width, height)
            dx, dy = (int(v) for v in generator.integers(-JITTER, JITTER + 1, 2))
            guess = expand((x + dx, y + dy, x + w + dx, y + h + dy), margin, width, height)
            for method in Method:
                hidden = engine.apply(image, [Region(box, method)])
                probes[method].append(embed(hidden, row))
                targets[method].append(thumbnail(hidden, box))
                imitation = engine.apply(image, [Region(guess, method)])
                guesses[method].append(thumbnail(imitation, guess))
                if method is not Method.BLACK_BOX:
                    x0, y0, x1, y1 = box
                    restored = hidden.copy()
                    restored[y0:y1, x0:x1] = undo(hidden[y0:y1, x0:x1], method)
                    probes[f"{method} reversed"].append(embed(restored, row))

    known = np.stack(gallery)

    def informed(method: Method) -> float:
        hidden, imitations = np.stack(targets[method]), np.stack(guesses[method])
        distances = np.linalg.norm(hidden[:, None] - imitations[None], axis=2)
        return float((distances.argmin(axis=1) == np.arange(len(known))).mean())

    report = {
        "faces": len(known),
        "chance_level": round(1 / len(known), 4),
        "recognition": {
            str(name): dict(
                zip(
                    ("rank_1", "accepted_as_same_person"), rank_one(np.stack(v), known), strict=True
                )
            )
            for name, v in probes.items()
        },
        "informed_attacker_rank_1": {str(m): round(informed(m), 4) for m in Method},
        "objects": {
            str(m): {
                "before": total,
                "still_found": round(kept / total, 4),
                "new_objects": new,
            }
            for m, (total, kept, new) in utility.items()
        },
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "privacy.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
