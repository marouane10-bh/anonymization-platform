# Architecture

A modular monolith: one Python process, one package per responsibility, a React interface built
into static files, and a worker thread inside the process. Video makes the work long, so every
upload becomes a job processed in the background.

## Data flow

```mermaid
flowchart TD
    U[Upload: raw body, content-sniffed] --> E[(Encrypted storage)]
    E --> W[Worker]
    W -->|image| I[Decode, upright, size limits]
    W -->|video| V[FFmpeg: probe, constant-rate frames]
    I --> D[Detection manager<br>faces, plates, text]
    V --> K[Detection on key frames] --> T[Tracking and interpolation]
    D --> P[Decision engine<br>bands, margins]
    T --> P
    P --> A[Anonymization engine]
    A --> O[Encode without metadata<br>FFmpeg: video + copied audio]
    O --> C[Validator on the delivered file<br>main detectors + YuNet + change check]
    C -->|passed| R[Released]
    C -->|review required| H[Review: confirm, draw, approve or reject]
    H -->|correction| A
    O --> E
    C --> J[(Report in database)]
```

## Component dependencies

Arrows read "depends on".

```mermaid
flowchart LR
    WEB[frontend] --> API[api]
    API --> AUTH[api.auth]
    API --> JOBS[pipeline.jobs]
    API --> REP[reporting]
    CLI[cli] --> ORC
    JOBS --> ORC[pipeline.orchestrator]
    JOBS --> SEC[security: encryption, retention]
    AUTH --> DB[database]
    JOBS --> DB
    ORC --> MAN[detection_manager]
    ORC --> DEC[decision_engine]
    ORC --> ENG[anonymization]
    ORC --> VAL[validator]
    ORC --> VID[video]
    VID --> MAN
    VID --> ENG
    VAL --> MAN
    MAN --> FACE[face_detector]
    MAN --> PLATE[plate_detector]
    MAN --> TEXT[text_detector] --> OCR[ocr_engine] & NER[ner_detector]
    FACE & PLATE & OCR --> STORE[model_store]
    MLOPS[mlops] --> MAN
```

Detection, anonymization and video modules know nothing about HTTP or the database: the command
line and the evaluation scripts use them directly.

## Modules

| Module | Responsibility |
|---|---|
| `core/config.py` | Environment settings; policy schema, validation and hash |
| `detection/base_detector.py`, `geometry.py` | Detector interface and `Detection`; margins, duplicates, tiles |
| `detection/face_detector.py` | RetinaFace (main), YuNet (validation); tiles for large pictures |
| `detection/plate_detector.py` | YOLOv9 plates |
| `detection/ocr_engine.py` | PP-OCRv5 lines, characters and word boxes |
| `detection/ner_detector.py` | spaCy names and configurable patterns, with a timeout |
| `detection/text_detector.py` | Rows of words, classification, back to pixel coordinates |
| `detection/detection_manager.py` | Runs detectors, isolates failures, reports coverage |
| `detection/model_store.py` | Refuses weights whose SHA-256 differs from the manifest |
| `pipeline/decision_engine.py` | One decision per detection or track |
| `anonymization/*` | Blur, pixelation, black box; overlap rule |
| `video/frame_extractor.py` | Safe FFmpeg calls: probe, read, write |
| `video/tracker.py` | ByteTrack association, interpolation, motion before and after tracks |
| `video/video_processor.py` | Analysis, rendering and validation of every frame |
| `pipeline/validator.py` | Residual detections, change check, status |
| `pipeline/orchestrator.py` | Image and video sequences, corrections, report |
| `pipeline/jobs.py` | Background jobs, encrypted input and output |
| `security/*` | File validation, metadata, encryption, retention, rate limits |
| `database/*` | SQLAlchemy tables and every query, with object-level access rules |
| `reporting/*` | Audit trail, JSON and PDF reports |
| `api/*`, `main.py` | Routes, accounts and roles, security headers, single-page application |
| `cli.py`, `manage.py` | Batch processing; accounts and keys |
| `mlops/*` | Datasets, evaluation, calibration, quality gate, privacy experiments |

## Detection structure

```json
{
  "type": "sensitive_text",
  "label": "email",
  "bbox": [180, 415, 540, 454],
  "confidence": 0.95,
  "model_name": "pp_ocrv5",
  "model_version": "PP-OCRv5-mobile+fr_core_news_md+en_core_web_md-3.8.0"
}
```

`label` names the kind of element, never its content.

## Video

1. Frames are decoded at a constant rate, rotated upright by FFmpeg.
2. Detection runs every 5 frames, and on scene cuts.
3. Detections are linked into tracks (ByteTrack two-step association). Every detection belongs to
   a track: an uncertain one is never dropped.
4. Boxes are interpolated between detections. Before the first and after the last, the box is
   held and stretched in the direction of motion, for two detection intervals, without crossing
   a cut. An extra motion margin is added.
5. The video is encoded again with the original sound copied untouched and no metadata.
6. YuNet checks **every** output frame; the main detectors check one frame in 15, half-way
   between key frames. Any residual detection blocks the automatic validation.

## Access rules

| Role | Own jobs | Jobs to review of others | Policy | Accounts, audit |
|---|---|---|---|---|
| user | read, review, delete | – | read | – |
| reviewer | read, review, delete | read, review | read | – |
| admin | read, review, delete | – | read, new version | yes |

Administrators manage the service without access to any picture. A job that is not accessible
answers 404, like one that does not exist.

## Storage

| What | Where | Lifetime |
|---|---|---|
| Upload | Encrypted file | Deleted after processing, unless `ANON_STORE_ORIGINALS` |
| Original kept for review | Encrypted file | 24 h |
| Result | Encrypted file | 7 days |
| Report, reviews, audit | Database | 365 days |
| Video during processing | Private temporary folder (tmpfs in the container) | The job |
