"""HTTP routes."""

import io
import tempfile
from typing import Annotated, Any, BinaryIO

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from app.api.auth import (
    COOKIE,
    AdminUser,
    CurrentUser,
    hash_password,
    log_in,
    log_out,
    session_token,
)
from app.api.schemas import (
    AuditEntry,
    AuditPage,
    CategoryTotals,
    Correction,
    ErrorResponse,
    Health,
    JobDetail,
    JobPage,
    JobSummary,
    LoginRequest,
    LoginResponse,
    NewUser,
    PolicyInput,
    PolicyResponse,
    Statistics,
    UserChange,
    UserResponse,
    Verdict,
)
from app.core.config import Category, Method, Policy, Settings
from app.core.exceptions import InvalidMediaError, MediaTooLargeError
from app.database.models import Job, JobStatus, PolicyVersion, ReviewStatus, Role, User
from app.database.repository import Repository
from app.pipeline.jobs import JobService
from app.pipeline.orchestrator import ManualRegion, Pipeline, ProcessingReport
from app.pipeline.validator import ValidationStatus
from app.reporting.audit_logger import AuditLogger
from app.reporting.json_report import AuditReport, build_report
from app.reporting.pdf_report import render_pdf
from app.security.encryption import EncryptedStorage
from app.security.retention_manager import original_name, output_name
from app.video.frame_extractor import looks_like_mp4

router = APIRouter(prefix="/api/v1")

_MEDIA = {"JPEG": ("image/jpeg", "jpg"), "PNG": ("image/png", "png"), "MP4": ("video/mp4", "mp4")}
_UPLOAD: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            mime: {"schema": {"type": "string", "format": "binary"}} for mime, _ in _MEDIA.values()
        },
    }
}


def _repository(request: Request) -> Repository:
    repository: Repository = request.app.state.repository
    return repository


def _audit(request: Request) -> AuditLogger:
    audit: AuditLogger = request.app.state.audit
    return audit


def _service(request: Request) -> JobService:
    service: JobService = request.app.state.jobs
    return service


def _settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _limit(request: Request, scope: str, client: str, per_minute: int) -> None:
    if not request.app.state.limiter.allow(scope, client, per_minute):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many requests")


@router.get("/health")
def health() -> Health:
    return Health(status="ok")


# Accounts


@router.post("/auth/login", responses={401: {"model": ErrorResponse}})
def login(request: Request, response: Response, body: LoginRequest) -> LoginResponse:
    settings = _settings(request)
    address = request.client.host if request.client else "unknown"
    _limit(request, "login", address, settings.logins_per_minute)
    _limit(request, "login-name", body.username.lower(), settings.logins_per_minute)
    result = log_in(_repository(request), settings, body.username, body.password)
    if result is None:
        _audit(request).record("auth.login", outcome="refused")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong user name or password")
    user, token = result
    _audit(request).record("auth.login", user.id)
    response.set_cookie(
        COOKIE,
        token,
        max_age=int(settings.session_hours * 3600),
        httponly=True,
        samesite="strict",
        secure=settings.cookie_secure or request.url.scheme == "https",
        path="/api",
    )
    return LoginResponse(user=UserResponse.model_validate(user), token=token)


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(request: Request, response: Response, user: CurrentUser) -> None:
    if token := session_token(request):
        log_out(_repository(request), token)
    response.delete_cookie(COOKIE, path="/api")
    _audit(request).record("auth.logout", user.id)


@router.get("/auth/me")
def me(user: CurrentUser) -> UserResponse:
    return UserResponse.model_validate(user)


@router.get("/users")
def list_users(request: Request, _: AdminUser) -> list[UserResponse]:
    return [UserResponse.model_validate(u) for u in _repository(request).users()]


@router.post("/users", status_code=status.HTTP_201_CREATED)
def create_user(request: Request, admin: AdminUser, body: NewUser) -> UserResponse:
    user = _repository(request).add_user(body.username, hash_password(body.password), body.role)
    if user is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This user name is taken")
    _audit(request).record("user.created", admin.id, user.id)
    return UserResponse.model_validate(user)


@router.patch("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def change_user(request: Request, admin: AdminUser, user_id: str, body: UserChange) -> None:
    if user_id == admin.id and (body.active is False or body.role not in (None, Role.ADMIN)):
        raise HTTPException(status.HTTP_409_CONFLICT, "You cannot remove your own access")
    values: dict[str, object] = body.model_dump(exclude_none=True, exclude={"password"})
    if body.password:
        values["password_hash"] = hash_password(body.password)
    if not _repository(request).update_user(user_id, **values):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown user")
    _audit(request).record("user.changed", admin.id, user_id)


@router.get("/audit")
def audit_events(
    request: Request,
    _: AdminUser,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AuditPage:
    rows, total = _repository(request).events(limit, offset)
    return AuditPage(items=[AuditEntry.model_validate(r) for r in rows], total=total)


# Policies


def _policy_response(row: PolicyVersion) -> PolicyResponse:
    policy = Policy.model_validate(row.content)
    return PolicyResponse(
        version=row.version,
        sha256=row.sha256,
        created_at=row.created_at,
        categories=policy.categories,
    )


def _active_policy(request: Request) -> PolicyVersion:
    row = _repository(request).active_policy()
    if row is None:  # created at startup
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No policy")
    return row


@router.get("/policy")
def get_policy(request: Request, _: CurrentUser) -> PolicyResponse:
    return _policy_response(_active_policy(request))


@router.get("/policy/versions")
def policy_versions(request: Request, _: CurrentUser) -> list[PolicyResponse]:
    return [_policy_response(row) for row in _repository(request).policies()]


@router.put("/policy", status_code=status.HTTP_201_CREATED)
def change_policy(request: Request, admin: AdminUser, body: PolicyInput) -> PolicyResponse:
    """Create a new version, used by the next jobs. Earlier versions are kept."""
    current = Policy.model_validate(_active_policy(request).content)
    if set(body.categories) != set(current.categories):
        raise HTTPException(422, "Every category must be present")
    policy = current.model_copy(update={"version": body.version, "categories": body.categories})
    if not _repository(request).add_policy(policy, admin.id):
        raise HTTPException(status.HTTP_409_CONFLICT, "This version already exists")
    _audit(request).record("policy.changed", admin.id, body.version)
    return _policy_response(_active_policy(request))


# Jobs


async def _receive(request: Request, settings: Settings) -> tuple[str, BinaryIO]:
    """Read the raw body, within the limit of the kind of media found in its first bytes.

    Images stay in memory. Videos go to an unnamed temporary file, deleted when closed.
    """
    head = bytearray()
    sink: BinaryIO | None = None
    kind, limit, size = "image", settings.max_file_bytes, 0
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if sink is None:
                head += chunk
                if len(head) < 12:
                    continue
                if looks_like_mp4(bytes(head[:12])):
                    kind, limit = "video", settings.max_video_bytes
                    sink = tempfile.TemporaryFile()  # noqa: SIM115 - closed by the caller
                else:
                    sink = io.BytesIO()
                chunk = bytes(head)
            if size > limit:
                raise MediaTooLargeError(f"The file exceeds the limit of {limit} bytes")
            await run_in_threadpool(sink.write, chunk)
        if sink is None:
            raise InvalidMediaError("The content is not a JPEG, PNG or MP4 file")
        if kind == "image":
            start = bytes(head[:8])
            if not start.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
                raise InvalidMediaError("The content is not a JPEG, PNG or MP4 file")
        sink.seek(0)
        return kind, sink
    except BaseException:
        if sink is not None:
            sink.close()
        raise


@router.post(
    "/jobs",
    status_code=status.HTTP_202_ACCEPTED,
    openapi_extra=_UPLOAD,
    responses={code: {"model": ErrorResponse} for code in (413, 422, 429)},
)
async def create_job(
    request: Request,
    user: CurrentUser,
    face: Annotated[Method | None, Query(description="Replaces the policy method")] = None,
    license_plate: Method | None = None,
    sensitive_text: Method | None = None,
) -> JobSummary:
    """Anonymize the JPEG, PNG or MP4 file sent as the raw request body."""
    settings, repository = _settings(request), _repository(request)
    _limit(request, "upload", user.id, settings.uploads_per_minute)
    if await run_in_threadpool(repository.pending_jobs, user.id) >= (
        settings.max_pending_jobs_per_user
    ):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many jobs in progress")
    row = await run_in_threadpool(_active_policy, request)
    policy = Policy.model_validate(row.content)
    for category, method in (
        (Category.FACE, face),
        (Category.LICENSE_PLATE, license_plate),
        (Category.SENSITIVE_TEXT, sensitive_text),
    ):
        if method is not None:
            policy = policy.with_method(category, method)
    kind, source = await _receive(request, settings)
    with source:
        job = await run_in_threadpool(_service(request).submit, user.id, kind, source, policy)
    await run_in_threadpool(_audit(request).record, "job.created", user.id, job.id)
    return JobSummary.of(job, user.id)


@router.get("/jobs")
def list_jobs(
    request: Request,
    user: CurrentUser,
    to_review: bool = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> JobPage:
    rows, total = _repository(request).jobs(user, to_review, limit, offset)
    return JobPage(items=[JobSummary.of(job, user.id) for job in rows], total=total)


def _find(request: Request, job_id: str, user: User) -> Job:
    job = _repository(request).job_for(job_id, user)
    if job is None:
        # The same answer for a job that does not exist and for someone else's.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown job")
    return job


@router.get("/jobs/{job_id}")
def get_job(request: Request, user: CurrentUser, job_id: str) -> JobDetail:
    job = _find(request, job_id, user)
    report = ProcessingReport.model_validate(job.report) if job.report else None
    return JobDetail(**JobSummary.of(job, user.id).model_dump(), report=report)


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_job(request: Request, user: CurrentUser, job_id: str) -> None:
    job = _find(request, job_id, user)
    if job.owner_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the owner can delete a job")
    if job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
        raise HTTPException(status.HTTP_409_CONFLICT, "The job is in progress")
    _service(request).retention.delete_job(job.id)
    _audit(request).record("job.deleted", user.id, job.id)


def _finished(job: Job) -> ProcessingReport:
    if job.status != JobStatus.DONE or job.report is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "The job has no result yet")
    return ProcessingReport.model_validate(job.report)


def _send(request: Request, name: str, report: ProcessingReport, disposition: str) -> Response:
    storage: EncryptedStorage = request.app.state.storage
    if not storage.exists(name):
        raise HTTPException(status.HTTP_410_GONE, "The file was deleted")
    mime, extension = _MEDIA[report.input_format]
    filename = f"anonymized-{report.processing_id}.{extension}"
    return StreamingResponse(
        storage.read(name),
        media_type=mime,
        headers={
            "Content-Disposition": f'{disposition}; filename="{filename}"',
            "X-Validation-Status": report.validation.status.value,
        },
    )


@router.get("/jobs/{job_id}/file", response_class=Response)
def get_file(request: Request, user: CurrentUser, job_id: str) -> Response:
    """The anonymized file, once it passed the validation or a person approved it."""
    job = _find(request, job_id, user)
    report = _finished(job)
    released = job.review_status == ReviewStatus.APPROVED or (
        job.review_status == ReviewStatus.NOT_REQUIRED
        and report.validation.status is ValidationStatus.PASSED
    )
    if not released:
        _audit(request).record("file.downloaded", user.id, job.id, "refused")
        raise HTTPException(status.HTTP_409_CONFLICT, "A manual review must approve this result")
    _audit(request).record("file.downloaded", user.id, job.id)
    return _send(request, output_name(job.id), report, "attachment")


@router.get("/jobs/{job_id}/preview", response_class=Response)
def get_preview(request: Request, user: CurrentUser, job_id: str) -> Response:
    """The anonymized result before its release, so that a person can review it."""
    job = _find(request, job_id, user)
    report = _finished(job)
    _audit(request).record("file.previewed", user.id, job.id)
    return _send(request, output_name(job.id), report, "inline")


@router.get("/jobs/{job_id}/original", response_class=Response)
def get_original(request: Request, user: CurrentUser, job_id: str) -> Response:
    """The original, only while it is kept, and never to administrators."""
    job = _find(request, job_id, user)
    report = _finished(job)
    _audit(request).record("original.viewed", user.id, job.id)
    return _send(request, original_name(job.id), report, "inline")


def _report(request: Request, job: Job) -> AuditReport:
    _finished(job)
    return build_report(job, _repository(request).reviews(job.id))


@router.get("/jobs/{job_id}/report.json")
def json_report(request: Request, user: CurrentUser, job_id: str) -> AuditReport:
    return _report(request, _find(request, job_id, user))


@router.get("/jobs/{job_id}/report.pdf", response_class=Response)
def pdf_report(request: Request, user: CurrentUser, job_id: str) -> Response:
    report = _report(request, _find(request, job_id, user))
    return Response(
        render_pdf(report),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="report-{job_id}.pdf"'},
    )


def _reviewable(request: Request, user: User, job_id: str) -> tuple[Job, ProcessingReport]:
    job = _find(request, job_id, user)
    report = _finished(job)
    if job.owner_id == user.id and not _settings(request).allow_self_review:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Another person must review this result")
    if job.output_deleted_at is not None:
        raise HTTPException(status.HTTP_410_GONE, "The file was deleted")
    return job, report


@router.post("/jobs/{job_id}/corrections", status_code=status.HTTP_202_ACCEPTED)
def correct_job(request: Request, user: CurrentUser, job_id: str, body: Correction) -> JobSummary:
    """Hide flagged detections or new regions, then validate again."""
    job, report = _reviewable(request, user, job_id)
    if body.confirm and (job.kind != "image" or max(body.confirm) >= len(report.decisions)):
        raise HTTPException(422, "Only the detections of an image can be confirmed")
    manual = []
    for region in body.regions:
        x0, y0, x1, y1 = region.bbox
        if x1 > report.width or y1 > report.height:
            raise HTTPException(422, "A region is outside the picture")
        if job.kind == "image" and (region.start, region.end) != (None, None):
            raise HTTPException(422, "An image has no duration")
        manual.append(ManualRegion(region.category, (x0, y0, x1, y1), region.start, region.end))
    if not _service(request).correct(job, body.confirm, manual):
        raise HTTPException(status.HTTP_409_CONFLICT, "The job is in progress")
    count = len(manual) + len(body.confirm)
    _repository(request).add_review(job.id, user.id, "correction", count)
    _audit(request).record("job.corrected", user.id, job.id)
    return JobSummary.of(_find(request, job_id, user), user.id)


@router.post("/jobs/{job_id}/review")
def review_job(request: Request, user: CurrentUser, job_id: str, body: Verdict) -> JobSummary:
    """Record the verdict of a person on a result."""
    job, _ = _reviewable(request, user, job_id)
    _repository(request).update_job(
        job.id,
        review_status=body.verdict,
        training_authorized=body.allow_training and body.verdict == "approved",
    )
    _repository(request).add_review(job.id, user.id, body.verdict)
    _audit(request).record(f"job.{body.verdict}", user.id, job.id)
    return JobSummary.of(_find(request, job_id, user), user.id)


@router.get("/statistics")
def statistics(request: Request, user: CurrentUser) -> Statistics:
    jobs = [j for j in _repository(request).all_jobs() if j.owner_id == user.id]
    reports = [ProcessingReport.model_validate(j.report) for j in jobs if j.report]
    totals = {category: CategoryTotals() for category in Category}
    for report in reports:
        for category, stats in report.statistics.items():
            total = totals[category]
            count = total.detected + stats.detected
            weighted = (
                total.mean_confidence * total.detected + stats.mean_confidence * stats.detected
            )
            total.mean_confidence = weighted / count if count else 0.0
            total.detected = count
            total.anonymized += stats.anonymized
            total.uncertain += stats.uncertain
    pipeline: Pipeline = request.app.state.pipeline
    policy = Policy.model_validate(_active_policy(request).content)
    reviews = [j.review_status for j in jobs]
    states = [j.status for j in jobs]
    durations = [r.duration_ms for r in reports]
    return Statistics(
        images=sum(j.kind == "image" for j in jobs),
        videos=sum(j.kind == "video" for j in jobs),
        in_progress=states.count(JobStatus.QUEUED) + states.count(JobStatus.RUNNING),
        failed=states.count(JobStatus.FAILED),
        passed=sum(
            j.status == JobStatus.DONE and j.review_status == ReviewStatus.NOT_REQUIRED
            for j in jobs
        ),
        to_review=reviews.count(ReviewStatus.PENDING),
        approved=reviews.count(ReviewStatus.APPROVED),
        rejected=reviews.count(ReviewStatus.REJECTED),
        mean_duration_ms=round(sum(durations) / len(durations)) if durations else None,
        categories=totals,
        coverage=pipeline.coverage(policy),
    )
