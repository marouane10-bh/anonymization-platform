# Technical decisions

Licenses and versions were checked on 2026-12-14 and 15. Measured figures come from
`evaluation/`; see [MODEL_CARDS.md](MODEL_CARDS.md).

## Detection

**D1. Faces: RetinaFace-ResNet34 on ONNX Runtime.** MIT weights, published WIDER FACE AP 95.1 /
93.5 / 84.4. MobileNetV2 is four times faster, but it kept reporting a face next to hidden ones on
our test portrait. Ultralytics YOLO was avoided: AGPL-3.0 would extend to the whole service.

**D2. Second face detector: YuNet, for validation only.** Different architecture and authors.
Merged into detection it would raise recall, but nothing independent would remain to check the
result.

**D3. Plates: YOLOv9-S 608 (open-image-models, MIT).** The best published recall among openly
licensed models (0.917 on its own set); we measured 96.7% covered recall with our margin.

**D4. OCR: the PaddleOCR PP-OCRv5 models, run by ONNX Runtime.** The specification asks for
PaddleOCR. Its models are used, but not its runtime: PaddlePaddle weighs about 200 MB, requires
another inference engine, and downloads models at run time. The ONNX exports (RapidOCR) are
checked by SHA-256 like the other weights, and the post-processing is 200 lines in
`ocr_engine.py`. Each character's position comes from the recognition network, which gives word
boxes instead of whole lines.

**D5. NER plus patterns.** spaCy finds names in sentences; patterns find structured values and
labelled fields ("Nom : X"), where NER fails on capitals. Words are grouped in rows so that a
label meets its value in another box. spaCy gives no score: names receive 0.6, hence a review.

**D6. Tracking: own implementation of the ByteTrack association.** The `supervision` package
would have brought `opencv-python` (conflicting with the headless build), SciPy and Matplotlib.
Our 80 lines keep the two-step idea, use constant velocity instead of a Kalman filter and greedy
matching instead of the Hungarian algorithm. Unlike ByteTrack, unmatched uncertain detections
start tracks instead of being dropped.

## Policy and validation

**D7. Calibrated on validation splits, measured on test splits.** Plates: margin 0.10 → 0.30
(hidden 91.8% → 98.4% on validation). Faces: review threshold 0.50 → 0.30 (78% → 82%). OCR:
minimum score 0.30 → 0.50 (PaddleOCR's default), after a false name on a cheek.

**D8. Covered recall as the main metric.** IoU-based recall says a box was found; covered recall
says the element disappeared, which is what matters here. Reports give both.

**D9. Validation never says "safe".** Both detectors run on the delivered file; any residual
detection, uncertain decision, failed control or missing second opinion blocks the release until
a person approves. A corrected result always needs a person.

**D10. Strengths proportional to the region, with floors.** Blur sigma 30% of the region,
mosaic of 8 blocks; the schema refuses sigma below 15% or more than 10 blocks.

## Security

**D11. Opaque sessions, not JWT.** Random tokens stored hashed: revocable at once, useless if the
database leaks. HttpOnly, SameSite=Strict cookie for the browser, plus a custom header on writes;
bearer token for scripts.

**D12. Everything on disk is encrypted.** AES-256-GCM in 1 MiB chunks, with position, last-chunk
flag and file identity authenticated. Videos must reach FFmpeg as files: they stay in a private
temporary folder, which is tmpfs in the container.

**D13. Raw request body instead of multipart.** Multipart is spooled to temporary files by the
framework. The raw body is read with an early size limit.

**D14. FFmpeg hardened by arguments.** Forced MP4 demuxer, `file` protocol only, no shell, only
image and sound mapped to the output, metadata and chapters removed.

**D15. One worker thread.** The models already use every core; parallel jobs would compete.
A queue service (Celery, Redis) would be needed for several servers.

## Tooling

| Need | Choice | Alternatives |
|---|---|---|
| Database | SQLite, SQLAlchemy (PostgreSQL by URL) | – |
| Passwords | Argon2 | bcrypt |
| PDF | ReportLab | WeasyPrint |
| Frontend | React 19, React Router, Vite, no UI library | Next.js (server not needed) |
| Experiment tracking, registry | MLflow, SQLite backend | Weights & Biases |
| Data versioning | DVC, no remote | Git LFS (unsuitable: license forbids redistribution) |
| Container | Python slim, non-root, read-only | Distroless (no FFmpeg package) |
| TLS | Caddy | Nginx with certbot |

## Known limitations

- Faces: 82.6% hidden on WIDER FACE test images, far from the 98% target; see the model cards.
- No Moroccan plate was ever tested.
- Text: measured on synthetic documents only; no Arabic script; tiny or curved text is missed.
- Video: 4 to 10 times the duration of the clip on this laptop (360p to 480p).
- Blur and mosaic do not resist an attacker owning the original picture; see
  `evaluation/privacy.json`.
- Sound is copied: voices are not anonymized.
- One process: limits, sessions and the worker are not shared between servers.
- Badges and tattoos are not detected (optional extension not done).
- Synthetic face replacement is not done (optional advanced module).
