"""Request and response models of the API."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import Category, CategoryPolicy
from app.database.models import Job, Role
from app.detection.detection_manager import Coverage
from app.pipeline.orchestrator import ProcessingReport


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorResponse(BaseModel):
    detail: str


class Health(BaseModel):
    status: str


class LoginRequest(_Input):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    username: str
    role: str
    active: bool
    created_at: datetime


class LoginResponse(BaseModel):
    user: UserResponse
    token: str


class NewUser(_Input):
    username: str = Field(pattern=r"^[A-Za-z0-9._-]{3,64}$")
    password: str = Field(min_length=12, max_length=256)
    role: Role = Role.USER


class UserChange(_Input):
    role: Role | None = None
    active: bool | None = None
    password: str | None = Field(None, min_length=12, max_length=256)


class JobSummary(BaseModel):
    id: str
    kind: str
    status: str
    progress: float
    error: str | None
    review_status: str
    validation_status: str | None
    detections: int | None
    created_at: datetime
    finished_at: datetime | None
    output_available: bool
    original_available: bool
    mine: bool

    @classmethod
    def of(cls, job: Job, user_id: str) -> Self:
        report = job.report or {}
        return cls(
            id=job.id,
            kind=job.kind,
            status=job.status,
            progress=job.progress,
            error=job.error,
            review_status=job.review_status,
            validation_status=report.get("validation", {}).get("status"),
            detections=len(report["decisions"]) if report else None,
            created_at=job.created_at,
            finished_at=job.finished_at,
            output_available=job.report is not None and job.output_deleted_at is None,
            original_available=job.original_deleted_at is None and job.report is not None,
            mine=job.owner_id == user_id,
        )


class JobDetail(JobSummary):
    report: ProcessingReport | None


class JobPage(BaseModel):
    items: list[JobSummary]
    total: int


class RegionInput(_Input):
    category: Category
    bbox: tuple[int, int, int, int]
    start: float | None = Field(None, ge=0)
    end: float | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _valid(self) -> Self:
        x0, y0, x1, y1 = self.bbox
        if not (0 <= x0 < x1 and 0 <= y0 < y1):
            raise ValueError("bbox must be [x_min, y_min, x_max, y_max]")
        if self.start is not None and self.end is not None and self.end < self.start:
            raise ValueError("end must follow start")
        return self


class Correction(_Input):
    confirm: set[Annotated[int, Field(ge=0)]] = set()
    regions: list[RegionInput] = Field([], max_length=200)

    @model_validator(mode="after")
    def _not_empty(self) -> Self:
        if not self.confirm and not self.regions:
            raise ValueError("nothing to correct")
        return self


class Verdict(_Input):
    verdict: Literal["approved", "rejected"]
    allow_training: bool = False


class PolicyInput(_Input):
    """The part of the policy that administrators change from the interface."""

    version: str = Field(pattern=r"^[A-Za-z0-9._-]{1,32}$")
    categories: dict[Category, CategoryPolicy]


class PolicyResponse(BaseModel):
    version: str
    sha256: str
    created_at: datetime
    categories: dict[Category, CategoryPolicy]


class AuditEntry(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    at: datetime
    actor_id: str | None
    action: str
    object_id: str | None
    outcome: str


class AuditPage(BaseModel):
    items: list[AuditEntry]
    total: int


class CategoryTotals(BaseModel):
    detected: int = 0
    anonymized: int = 0
    uncertain: int = 0
    mean_confidence: float = 0.0


class Statistics(BaseModel):
    """Totals over the jobs of the current user."""

    images: int
    videos: int
    in_progress: int
    failed: int
    passed: int
    to_review: int
    approved: int
    rejected: int
    mean_duration_ms: int | None
    categories: dict[Category, CategoryTotals]
    coverage: list[Coverage]
