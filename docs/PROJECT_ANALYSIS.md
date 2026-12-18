# Project analysis

Date: 2026-12-14.

## 1. Starting point

No anonymization project existed on the development machine: no code, dataset, model, frontend or
container configuration. The repository was therefore created from scratch, and nothing was
overwritten.

| Resource | State |
|---|---|
| Python 3.12, Node 22, Docker 29, FFmpeg 7.1, Git | Available |
| CPU | Intel i5-1155G7, 4 cores / 8 threads |
| Memory | 15 GB, of which about 4 GB were free |
| GPU | None |
| Disk | 183 GB free |

Reusable from an earlier project of the same author (`churn-mlops`): the MLflow promotion-gate
approach, the GitHub Actions layout and the Docker layout. They become useful in phase 8; no code
was copied.

## 2. Coverage of the requirements

Every functional requirement is implemented, except the two optional extensions (badges and
tattoos, synthetic faces). See the [roadmap](IMPLEMENTATION_ROADMAP.md) for the evidence of each
phase and what remains.

## 3. Risks

| # | Risk | Evidence | Mitigation |
|---|---|---|---|
| R1 | **The 98% recall target is not reached** | Measured: 82.6% of faces and 96.7% of plates fully hidden on test images | Reported as such by the quality gate; recall preferred in thresholds and margins; manual review |
| R2 | **Video is slow without a GPU** | 4 to 10 s of processing per second of video at 360p to 480p, measured | Detection every 5 frames with tracking; a GPU for longer videos |
| R3 | **Training-data licenses** | WIDER FACE is published under CC BY-NC-ND. Both face models are trained on it, while their weights are distributed under MIT | Acceptable for non-commercial academic work. Any commercial use needs a legal check |
| R4 | **Re-identification through context** | In our own demo picture the face is hidden and the validation passes, yet the name badge remains readable | Text detection (phase 3), and an explicit list of unchecked categories in each result |
| R5 | **False alarms overload the reviewers** | Precision 79% for faces on WIDER, 85% for text on documents | Thresholds calibrated on validation splits; uncertain results grouped in the Review page |
| R6 | Blur and pixelation keep information | Measured: an attacker owning the original matches 100% of blurred or pixelated faces, 0.8% of black boxes | Black box available for every category; documented in the threat model |
| R7 | No Moroccan plate data | No dataset exists in the project | See the missing resources |
| R8 | The second detector shares the training set of the first one | Both are trained on WIDER FACE | Their architectures differ, but their blind spots may overlap. Evaluate jointly in phase 8 |

## 4. Missing resources

1. **An annotated Moroccan plate set.** 200 to 300 pictures would be enough to evaluate, not to
   train. Plates are personal data: collection needs an authorization and secure storage.
2. **A face test set** with the difficult cases labelled. WIDER FACE validation is usable under its
   license, without redistribution.
3. **A GPU**, for video and for any fine-tuning.
4. **A decision on languages.** French and English are assumed. Arabic needs a separate OCR model,
   and spaCy has no official Arabic NER pipeline.
