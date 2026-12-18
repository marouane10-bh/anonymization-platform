"""Background processing of jobs, one at a time, between encrypted storage and pipelines."""

import io
import logging
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

from app.core.config import Policy, Settings
from app.core.exceptions import AnonymizationError
from app.database.models import Job, JobStatus, ReviewStatus, utcnow
from app.database.repository import Repository
from app.pipeline.orchestrator import (
    ManualRegion,
    Pipeline,
    ProcessingReport,
    private_workspace,
)
from app.pipeline.validator import ValidationStatus
from app.reporting.audit_logger import AuditLogger
from app.security.encryption import EncryptedStorage
from app.security.retention_manager import RetentionManager, original_name, output_name

logger = logging.getLogger(__name__)

_RETENTION_PERIOD_SECONDS = 600.0


def _copy(chunks: Iterable[bytes], target: Path) -> None:
    with target.open("wb") as out:
        for chunk in chunks:
            out.write(chunk)


class JobService:
    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        storage: EncryptedStorage,
        pipeline: Pipeline,
        audit: AuditLogger,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._storage = storage
        self._pipeline = pipeline
        self._audit = audit
        self.retention = RetentionManager(settings, repository, storage)
        # The models already use every core: parallel jobs would only compete for them.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")
        self._stopping = threading.Event()
        self._cleaner = threading.Thread(target=self._clean_regularly, daemon=True)

    def start(self) -> None:
        if count := self._repository.fail_interrupted_jobs():
            logger.warning("interrupted jobs marked as failed count=%d", count)
        self._cleaner.start()

    def stop(self) -> None:
        self._stopping.set()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _clean_regularly(self) -> None:
        while True:
            try:
                self.retention.clean()
            except Exception as exc:  # the next pass must still happen
                logger.error("retention failed error=%s", type(exc).__name__)
            if self._stopping.wait(_RETENTION_PERIOD_SECONDS):
                return

    def submit(self, owner_id: str, kind: str, source: BinaryIO, policy: Policy) -> Job:
        job = self._repository.add_job(owner_id, kind, policy)
        try:
            self._storage.write(original_name(job.id), source)
        except BaseException:
            self._repository.delete_job(job.id)
            raise
        self._executor.submit(self._run, job.id, lambda: self._process(job, policy))
        return job

    def correct(self, job: Job, confirmed: set[int], manual: list[ManualRegion]) -> bool:
        """Queue a correction; False when the job is busy or its output is gone."""
        if not self._repository.claim_for_correction(job.id):
            return False
        self._executor.submit(self._run, job.id, lambda: self._correct(job, confirmed, manual))
        return True

    def _run(self, job_id: str, work: Callable[[], ProcessingReport]) -> None:
        correcting = self._repository.job(job_id)
        had_report = correcting is not None and correcting.report is not None
        try:
            self._repository.update_job(job_id, status=JobStatus.RUNNING)
            report = work()
            passed = report.validation.status is ValidationStatus.PASSED
            self._repository.update_job(
                job_id,
                status=JobStatus.DONE,
                progress=1.0,
                report=report.model_dump(mode="json"),
                # A corrected result is always confirmed by a person.
                review_status=ReviewStatus.NOT_REQUIRED
                if passed and not had_report
                else ReviewStatus.PENDING,
                finished_at=utcnow(),
            )
            self._audit.record("job.finished", object_id=job_id)
        except Exception as exc:
            logger.error("job failed id=%s error=%s", job_id, type(exc).__name__)
            message = str(exc) if isinstance(exc, AnonymizationError) else "Processing failed"
            if had_report:
                # The previous output is intact: the job returns to its earlier state.
                self._repository.update_job(
                    job_id, status=JobStatus.DONE, error=f"Correction failed: {message}"
                )
            else:
                self._storage.delete(original_name(job_id))
                now = utcnow()
                self._repository.update_job(
                    job_id,
                    status=JobStatus.FAILED,
                    error=message,
                    finished_at=now,
                    original_deleted_at=now,
                    output_deleted_at=now,
                )
            self._audit.record("job.finished", object_id=job_id, outcome="failure")

    def _progress(self, job_id: str) -> Callable[[float], None]:
        last = 0.0

        def update(value: float) -> None:
            nonlocal last
            if value - last >= 0.02:
                last = value
                self._repository.update_job(job_id, progress=round(min(value, 0.99), 2))

        return update

    def _process(self, job: Job, policy: Policy) -> ProcessingReport:
        if job.kind == "image":
            data = self._storage.read_all(original_name(job.id))
            result = self._pipeline.process_image(data, policy, job.id)
            report = result.report
            self._storage.write(output_name(job.id), io.BytesIO(result.data))
        else:
            with private_workspace() as folder:
                source, target = Path(folder) / "source.mp4", Path(folder) / "target.mp4"
                _copy(self._storage.read(original_name(job.id)), source)
                report = self._pipeline.process_video(
                    source, target, policy, self._progress(job.id), job.id
                )
                with target.open("rb") as stream:
                    self._storage.write(output_name(job.id), stream)
        if not self._settings.store_originals:
            self._storage.delete(original_name(job.id))
            self._repository.update_job(job.id, original_deleted_at=utcnow())
        return report

    def _correct(
        self, job: Job, confirmed: set[int], manual: list[ManualRegion]
    ) -> ProcessingReport:
        policy = Policy.model_validate(job.policy)
        report = ProcessingReport.model_validate(job.report)
        if job.kind == "image":
            data = self._storage.read_all(output_name(job.id))
            result = self._pipeline.correct_image(data, report, policy, confirmed, manual)
            self._storage.write(output_name(job.id), io.BytesIO(result.data))
            return result.report
        with private_workspace() as folder:
            source, target = Path(folder) / "source.mp4", Path(folder) / "target.mp4"
            _copy(self._storage.read(output_name(job.id)), source)
            updated = self._pipeline.correct_video(
                source, target, report, policy, manual, self._progress(job.id)
            )
            with target.open("rb") as stream:
                self._storage.write(output_name(job.id), stream)
            return updated
