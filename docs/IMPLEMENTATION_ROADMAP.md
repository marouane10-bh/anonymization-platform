# Implementation roadmap

| Phase | Content | State |
|---|---|---|
| 1 | Analysis and architecture | Done 2026-12-14 |
| 2 | Image anonymization MVP | Done 2026-12-14, validated |
| 3 | Plates, OCR, NER, patterns | Done 2026-12-15 |
| 4 | Video | Done 2026-12-15 |
| 5 | Privacy and security | Done 2026-12-15 |
| 6 | Validation and reporting | Done 2026-12-15 |
| 7 | React frontend | Done 2026-12-15 |
| 8 | MLOps and DevSecOps | Done 2026-12-15, except what needs a GitHub repository |

## Acceptance criteria and evidence

| Phase | Criterion | Evidence |
|---|---|---|
| 3 | Planted values hidden or flagged; no extracted text outside memory | `test_models.py::test_document_is_anonymized_and_its_text_stays_private`; 99% on 40 generated documents |
| 4 | No frame shows a face without a warning | `test_video.py` (6 cases, simulated failures included); `evaluation/video.json`: 0 frame below 90% hidden in 6 scenarios with the real detectors |
| 5 | No access to others' objects; expired files deleted | `test_api.py::test_users_cannot_reach_the_jobs_of_others`, `test_everything_requires_an_account`, `test_security.py::test_retention` |
| 6 | Blocked result released only through a recorded review | `test_api.py::test_blocked_job_is_released_by_a_recorded_review` |
| 7 | Complete flow in an automated browser | Chrome scenario run on 2026-12-15 with three roles: upload of a picture, a document and a video, correction, approval, download, PDF, policy version, accounts, audit, phone width |
| 8 | A model below the requirement cannot be promoted | `mlops/tests/test_mlops.py::test_gate*`; `config/quality_gate.yaml` |

## Security scans run locally on 2026-12-15

| Tool | Result |
|---|---|
| Bandit | No issue (skipped rules justified in `pyproject.toml`) |
| Gitleaks | No leak in the working tree |
| pip-audit, npm audit | No known vulnerability |
| Trivy, on the image | No fixable HIGH or CRITICAL vulnerability (Debian 13.8 and Python packages) |
| Syft | CycloneDX SBOM with 4,644 components |
| OWASP ZAP baseline, on the container | 0 failure, 0 warning, 65 rules passed, 3 justified exceptions (`deploy/zap-rules.tsv`) |

The image runs as user 10001, read-only, without capabilities. It weighs 2.1 GB: FFmpeg, OpenCV,
ONNX Runtime, spaCy and its two language models, and 147 MB of weights.

## Not done, or not verifiable here

| Item | Why | How to finish |
|---|---|---|
| CI run on GitHub, Cosign signature, image publication | No repository was created: nothing was committed or pushed | Create a private repository, push, then tag `v1.0.0` |
| Moroccan plates | No dataset | `mlops/README.md`, section "Moroccan plates" |
| 98% recall for faces and plates | Not reached: 82.6% and 96.7% | Fine-tuning on annotated data, enlargement option, GPU |
| Badges and tattoos | Optional extension | Same interface as the plate detector |
| Synthetic face replacement | Optional advanced module | Separate module after the black box, never instead of it |
| Arabic text | No Arabic recognition model or NER pipeline was chosen | PP-OCRv5 Arabic model, CAMeL Tools NER |
| Several servers | Limits, sessions and the worker live in one process | PostgreSQL, Redis, task queue |
