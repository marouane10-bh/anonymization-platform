# Evaluation and model lifecycle

```bash
pip install -e '.[dev,nlp,mlops]'
python scripts/download_models.py --evaluation
dvc repro                                  # datasets, evaluation, quality gate
python -m mlops.gate face --promote        # register the champion in MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

| Command | Purpose |
|---|---|
| `mlops.fetch_wider`, `fetch_plates`, `make_documents` | Build `data/` |
| `mlops.calibrate` | Choose margins and thresholds, on the **validation** split |
| `mlops.evaluate` | Measure on the **test** split, clean and degraded |
| `mlops.gate` | Refuse a model below the minimum, or worse than the champion |
| `mlops.privacy` | Re-identification, reversal and utility experiments |
| `mlops.export_feedback` | Export approved and authorized corrections |

`data/` and the weights are ignored by Git: DVC keeps their hashes. No DVC remote is configured;
WIDER FACE must not be put on a public one, because its license forbids redistribution.

## Datasets

| Folder | Content | License | Split |
|---|---|---|---|
| `wider_face` | 244 images of the WIDER FACE validation set, four per event | CC BY-NC-ND 4.0: no redistribution, no commercial use | 81 validation, 163 test |
| `plates` | 360 images of the test part of "Vehicle Registration Plates" | CC BY 4.0, Augmented Startups | 120 validation, 240 test |
| `documents` | 60 documents drawn with Faker, French and English | Generated here, invented people | 20 validation, 40 test |
| `feedback` | Authorized results of the application | Internal | – |

Annotation format: one JSON object per line in `annotations.jsonl`, see `mlops/common.py`.

## Moroccan plates

No Moroccan dataset was available, so **nothing is claimed about Moroccan plates**. To measure:

1. Collect 200 to 300 pictures with an authorization. A plate is personal data.
2. Annotate them, and export in COCO format to `data/moroccan_plates/images/`.
3. `python -m mlops.fetch_plates --coco data/moroccan_plates/images`
4. `python -m mlops.evaluate license_plate --dataset moroccan_plates --split test`
