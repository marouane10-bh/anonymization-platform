# Model cards

All figures were measured by this project on 2026-12-15, with `python -m mlops.evaluate`, on
the **test** splits, with policy 2.2. They are in `evaluation/*.json` and in MLflow.

Main metric: **covered recall**, the share of annotated elements hidden by at least 90% once the
policy margin is added. It answers the privacy question better than an IoU-based recall.
"Low" is the lower bound of its 95% confidence interval (Wilson). Degraded conditions are
applied to the same images: dark (15% of the light, plus noise), blur (Gaussian, sigma 3),
compressed (JPEG quality 10).

Measured on an i5-1155G7 laptop without GPU, while other programs were running.

## Faces: RetinaFace-ResNet34

| | |
|---|---|
| Source | github.com/yakhyo/retinaface-pytorch, release v0.0.1, ONNX export |
| Weights license | MIT. Trained on WIDER FACE (CC BY-NC-ND 4.0): academic, non-commercial use |
| Use | Detection, and control after anonymization |
| Evaluation data | 163 WIDER FACE validation images (1,186 faces of 10 px or more), never used for tuning |

| Condition | Covered recall (low) | Hidden or flagged | Precision | AP50 |
|---|---|---|---|---|
| Clean | **82.6%** (80.4%) | 85.0% | 79.5% | 0.82 |
| Dark | 65.2% (62.4%) | 69.7% | 84.5% | 0.70 |
| Blur | 51.4% (48.6%) | 54.9% | 83.6% | 0.56 |
| Compressed | 64.4% (61.7%) | 68.0% | 79.7% | 0.67 |

By difficulty, clean images: faces of 50 px or more **95.6%**, 20–50 px 89.7%, 10–20 px 62.4%;
occluded 68.7%; unusual pose 76.9%. Median time: 0.9 s per image.

Precision is underestimated: WIDER leaves many faces unannotated, mostly in crowds.

**Limitations.** Small, occluded, dark or blurred faces are often missed. WIDER is made of news
photos; children, elderly people and skin tones are not reported separately, so no fairness
claim can be made. `ANON_FACE_ENLARGEMENT=2` improved covered recall on the validation split
from 81.5% to 89.0% at threshold 0.3, seven times slower.

## Faces, second opinion: YuNet

| | |
|---|---|
| Source | OpenCV Zoo, `face_detection_yunet_2026may.onnx`, MIT |
| Use | Only the validation step, on every video frame and on images |
| Clean test | covered recall 84.9% at threshold 0.2; precision 46%; 0.1 s per image |

Both models are trained on WIDER FACE: their misses may coincide.

## License plates: YOLOv9-S 608

| | |
|---|---|
| Source | github.com/ankandrew/open-image-models, `yolo-v9-s-608-license-plates-end2end` |
| License | MIT; the author does not document the training data |
| Evaluation data | 240 images, test part of "Vehicle Registration Plates" (CC BY 4.0), many countries |

| Condition | Covered recall (low) | Precision | AP50 |
|---|---|---|---|
| Clean | **96.7%** (93.7%) | 98.3% | 0.96 |
| Dark | 93.9% (90.2%) | 98.3% | 0.95 |
| Blur | 66.1% (60.0%) | 89.5% | 0.70 |
| Compressed | 92.7% (88.7%) | 98.3% | 0.96 |

Small plates (under 20 px high): 86.8%. Median time: 0.2 s per image.

**Limitations.** **Not evaluated on Moroccan plates** (no dataset). The evaluation set may
overlap with the training data, which would make these figures optimistic. The plate margin
(30%) was chosen on the validation split: 98.4% hidden there, against 91.8% at 10%.

## Sensitive text: PP-OCRv5 + spaCy + patterns

| | |
|---|---|
| OCR | PaddleOCR PP-OCRv5 mobile detection and Latin recognition, ONNX export by RapidOCR, Apache-2.0 |
| Names | spaCy `fr_core_news_md` and `en_core_web_md` 3.8.0, MIT |
| Patterns | `config/policies/default.yaml`: e-mail, phone, IBAN, CIN, payment card, date of birth, labelled name and address |
| Evaluation data | 40 synthetic documents (300 values) drawn by `mlops/make_documents.py` |

| Condition | Covered recall (low) | Precision |
|---|---|---|
| Clean | **99.0%** (97.1%) | 84.6% |
| Compressed | 98.3% (96.2%) | 83.8% |
| Blur | 50.3% (44.7%) | 78.1% |

Names: 96.3%. Median time: 0.7 s per page.

**Limitations.** The documents were written by the same author as the patterns, in clear fonts
and straight lines: the figure is an upper bound. Real scans, handwriting, Arabic script, curved
or tiny text (such as the badge on our test portrait) are not covered. False alarms include
labels such as "Nom complet" taken for names.

## Quality gate

`config/quality_gate.yaml` refuses a model below the lower bounds above, or more than one point
below the current champion, in any condition. The 98% target is reported, not enforced: no
available model reaches it for faces or plates.

## Attacks on the methods (`evaluation/privacy.json`)

119 faces of at least 70 pixels, from the WIDER FACE test images. A face recognition model
(SFace, OpenCV Zoo) compares each hidden face with the original photos of all 119 faces; the
attacker knows the position of the eyes, nose and mouth. Chance level: 0.8%.

| Probe | Identified (rank 1) | Accepted as the same person |
|---|---|---|
| JPEG quality 50 only (control) | 100% | 100% |
| Gaussian blur | 2.5% | 1.7% |
| Pixelation | 1.7% | 0.8% |
| Black box | 1.7% | 0% |
| Blur, after Wiener deconvolution with the exact kernel | 1.7% | 0.8% |
| Pixelation, after smooth enlargement | 7.6% | 2.5% |
| **Attacker owning the original photos, who applies the same method** | blur **100%**, pixelation **100%**, black box 0.8% | – |

Recognition after any method is near chance against a generic recognizer. But blur and mosaic
are deterministic: whoever owns candidate pictures can tell which one was hidden. Only the black
box resists that attacker.

Utility: an object detector (YOLOX-S, COCO) still finds 67.4% (blur), 69.2% (pixelation) and
67.5% (black box) of the objects it found before, faces hidden. Most of the lost objects are the
people whose faces were hidden.

## Video (`evaluation/video.json`)

Six generated clips of 3 seconds, the NASA portrait moving along known paths: slow, fast and
irregular, hidden for half a second, in darkness, appearing late, across a scene cut. With the
real detectors, **no frame shows the face less than 90% hidden**. The fast clip produced a
warning "track ended while the object was not at the border". Processing took about 13 s per
3 s clip. One face on drawn motion: this checks the tracking logic, not recall on real videos.
