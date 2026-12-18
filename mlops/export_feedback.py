"""Export reviewed results as candidate training data.

    python -m mlops.export_feedback

Only results that a reviewer approved AND explicitly authorized are exported, and only in
their anonymized version: the originals never leave the encrypted storage. These pictures can
teach what is not sensitive (hard negatives), and the regions drawn by reviewers show where the
detectors fail. They cannot teach a detector to recognize the faces it missed: that needs
identifiable pictures, hence a legal basis and a separate collection.

The export is a proposal: `data/feedback/` must be examined by a person before `dvc add`.
"""

import json

from app.core.config import Settings
from app.database.models import ReviewStatus
from app.main import open_repository, storage_key
from app.security.encryption import EncryptedStorage
from app.security.retention_manager import output_name
from mlops.common import DATA

EXTENSIONS = {"JPEG": "jpg", "PNG": "png"}


def export(settings: Settings) -> int:
    repository = open_repository(settings)
    storage = EncryptedStorage(settings.data_dir / "files", storage_key(settings))
    folder = DATA / "feedback"
    count = 0
    for job in repository.all_jobs():
        allowed = job.training_authorized and job.review_status == ReviewStatus.APPROVED
        if not allowed or job.kind != "image" or job.report is None:
            continue
        name = output_name(job.id)
        if not storage.exists(name):
            continue
        (folder / "images").mkdir(parents=True, exist_ok=True)
        image = f"images/{job.id}.{EXTENSIONS[job.report['input_format']]}"
        (folder / image).write_bytes(storage.read_all(name))
        record = {
            "image": image,
            "policy_version": job.report["policy_version"],
            "manual_corrections": job.report["manual_corrections"],
            "elements": [
                {
                    "category": d["detection"]["type"],
                    "bbox": d["detection"]["bbox"],
                    "confidence": d["detection"]["confidence"],
                    "confirmed": d["anonymize"],
                }
                for d in job.report["decisions"]
            ],
        }
        (folder / f"{job.id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        count += 1
    repository.close()
    return count


if __name__ == "__main__":
    print(f"{export(Settings())} results exported to data/feedback/")
