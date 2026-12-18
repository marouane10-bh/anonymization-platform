"""Delete files and reports when their retention period ends."""

import logging
from dataclasses import dataclass
from datetime import timedelta

from app.core.config import Settings
from app.database.models import utcnow
from app.database.repository import Repository
from app.security.encryption import EncryptedStorage

logger = logging.getLogger(__name__)


def original_name(job_id: str) -> str:
    return f"{job_id}.original"


def output_name(job_id: str) -> str:
    return f"{job_id}.output"


@dataclass(frozen=True)
class CleaningResult:
    originals: int
    outputs: int
    jobs: int
    orphans: int


class RetentionManager:
    def __init__(
        self, settings: Settings, repository: Repository, storage: EncryptedStorage
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._storage = storage

    def clean(self) -> CleaningResult:
        now = utcnow()
        originals = outputs = jobs = orphans = 0
        limit = now - timedelta(hours=self._settings.original_retention_hours)
        for job in self._repository.finished_before(limit):
            if job.original_deleted_at is None:
                self._storage.delete(original_name(job.id))
                self._repository.update_job(job.id, original_deleted_at=now)
                originals += 1
        limit = now - timedelta(hours=self._settings.output_retention_hours)
        for job in self._repository.finished_before(limit):
            if job.output_deleted_at is None:
                self._storage.delete(output_name(job.id))
                self._repository.update_job(job.id, output_deleted_at=now)
                outputs += 1
        limit = now - timedelta(days=self._settings.report_retention_days)
        for job in self._repository.finished_before(limit):
            self.delete_job(job.id)
            jobs += 1
        known = {job.id for job in self._repository.all_jobs()}
        for name in self._storage.names():
            if name.split(".")[0] not in known:
                self._storage.delete(name)
                orphans += 1
        result = CleaningResult(originals, outputs, jobs, orphans)
        if any((originals, outputs, jobs, orphans)):
            logger.info("retention %s", result)
        return result

    def delete_job(self, job_id: str) -> None:
        self._storage.delete(original_name(job_id))
        self._storage.delete(output_name(job_id))
        self._repository.delete_job(job_id)
