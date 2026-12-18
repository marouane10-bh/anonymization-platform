"""Audit report of a job, as delivered to the user. The PDF is built from the same data."""

from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel

from app.database.models import Job, Review
from app.pipeline.orchestrator import ProcessingReport

LIMITATIONS = [
    "Detection is automatic and can miss sensitive elements, including in covered categories.",
    "Context (clothing, places, objects) can still identify a person.",
    "Blur and pixelation keep some information about the original; black boxes keep none.",
]


class ReviewEntry(BaseModel):
    at: datetime
    action: str
    regions: int


class AuditReport(BaseModel):
    processing: ProcessingReport
    uncertain_detections: int
    manual_reviews: int
    review_status: str
    reviews: list[ReviewEntry]
    limitations: list[str] = LIMITATIONS


def build_report(job: Job, reviews: Sequence[Review]) -> AuditReport:
    processing = ProcessingReport.model_validate(job.report)
    return AuditReport(
        processing=processing,
        uncertain_detections=sum(d.needs_review for d in processing.decisions),
        manual_reviews=len(reviews),
        review_status=job.review_status,
        reviews=[ReviewEntry(at=r.created_at, action=r.action, regions=r.regions) for r in reviews],
    )
