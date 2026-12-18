"""Every database access. Methods that return jobs apply the access rules themselves."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from sqlalchemy import create_engine, delete, event, func, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Policy
from app.database.models import (
    AuditEvent,
    Base,
    Job,
    JobStatus,
    PolicyVersion,
    Review,
    ReviewStatus,
    Role,
    User,
    UserSession,
    utcnow,
)


def make_engine(url: str) -> Engine:
    if not url.startswith("sqlite"):
        return create_engine(url, pool_pre_ping=True)
    engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

    @event.listens_for(engine, "connect")
    def _configure(connection: Any, _: Any) -> None:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")

    return engine


class Repository:
    def __init__(self, url: str) -> None:
        self._engine = make_engine(url)
        Base.metadata.create_all(self._engine)
        self._factory = sessionmaker(self._engine, expire_on_commit=False)

    @contextmanager
    def _session(self) -> Iterator[Session]:
        with self._factory.begin() as session:
            yield session

    def close(self) -> None:
        self._engine.dispose()

    # Users and sessions

    def add_user(self, username: str, password_hash: str, role: Role) -> User | None:
        with self._session() as session:
            if session.scalar(select(User).where(User.username == username)):
                return None
            user = User(username=username, password_hash=password_hash, role=role)
            session.add(user)
            return user

    def user_by_name(self, username: str) -> User | None:
        with self._session() as session:
            return session.scalar(select(User).where(User.username == username))

    def users(self) -> list[User]:
        with self._session() as session:
            return list(session.scalars(select(User).order_by(User.created_at)))

    def update_user(self, user_id: str, **values: object) -> bool:
        """Any change closes the sessions of the user, so that it applies immediately."""
        with self._session() as session:
            user = session.get(User, user_id)
            if user is None:
                return False
            for name, value in values.items():
                setattr(user, name, value)
            session.execute(delete(UserSession).where(UserSession.user_id == user_id))
            return True

    def add_session(self, token_hash: str, user_id: str, expires_at: datetime) -> None:
        with self._session() as session:
            session.execute(delete(UserSession).where(UserSession.expires_at <= utcnow()))
            session.add(UserSession(token_hash=token_hash, user_id=user_id, expires_at=expires_at))

    def user_of_session(self, token_hash: str) -> User | None:
        with self._session() as session:
            return session.scalar(
                select(User)
                .join(UserSession, UserSession.user_id == User.id)
                .where(
                    UserSession.token_hash == token_hash,
                    UserSession.expires_at > utcnow(),
                    User.active,
                )
            )

    def end_session(self, token_hash: str) -> None:
        with self._session() as session:
            session.execute(delete(UserSession).where(UserSession.token_hash == token_hash))

    # Policies

    def active_policy(self) -> PolicyVersion | None:
        with self._session() as session:
            return session.scalar(select(PolicyVersion).order_by(PolicyVersion.id.desc()).limit(1))

    def policies(self) -> list[PolicyVersion]:
        with self._session() as session:
            return list(session.scalars(select(PolicyVersion).order_by(PolicyVersion.id.desc())))

    def add_policy(self, policy: Policy, user_id: str | None) -> bool:
        with self._session() as session:
            same = select(PolicyVersion).where(PolicyVersion.version == policy.version)
            if session.scalar(same):
                return False
            session.add(
                PolicyVersion(
                    version=policy.version,
                    content=policy.model_dump(mode="json"),
                    sha256=policy.digest,
                    created_by=user_id,
                )
            )
            return True

    # Jobs

    def add_job(self, owner_id: str, kind: str, policy: Policy) -> Job:
        with self._session() as session:
            job = Job(owner_id=owner_id, kind=kind, policy=policy.model_dump(mode="json"))
            session.add(job)
            return job

    def job(self, job_id: str) -> Job | None:
        """Without access control: for the worker only."""
        with self._session() as session:
            return session.get(Job, job_id)

    def job_for(self, job_id: str, user: User) -> Job | None:
        """The owner sees the job, and so does a reviewer once it needs a review."""
        job = self.job(job_id)
        if job is None:
            return None
        reviewable = user.role == Role.REVIEWER and job.review_status != ReviewStatus.NOT_REQUIRED
        return job if job.owner_id == user.id or reviewable else None

    def jobs(
        self, user: User, to_review: bool = False, limit: int = 50, offset: int = 0
    ) -> tuple[list[Job], int]:
        query = select(Job)
        if to_review:
            query = query.where(Job.review_status == ReviewStatus.PENDING)
            if user.role != Role.REVIEWER:
                query = query.where(Job.owner_id == user.id)
        else:
            query = query.where(Job.owner_id == user.id)
        with self._session() as session:
            total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
            rows = session.scalars(
                query.order_by(Job.created_at.desc()).limit(limit).offset(offset)
            )
            return list(rows), total

    def pending_jobs(self, owner_id: str) -> int:
        with self._session() as session:
            return (
                session.scalar(
                    select(func.count())
                    .select_from(Job)
                    .where(
                        Job.owner_id == owner_id,
                        Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
                    )
                )
                or 0
            )

    def update_job(self, job_id: str, **values: object) -> None:
        with self._session() as session:
            session.execute(update(Job).where(Job.id == job_id).values(**values))

    def claim_for_correction(self, job_id: str) -> bool:
        """Atomic, so that two corrections of the same job cannot run together."""
        with self._session() as session:
            result = session.execute(
                update(Job)
                .where(
                    Job.id == job_id,
                    Job.status == JobStatus.DONE,
                    Job.output_deleted_at.is_(None),
                )
                .values(status=JobStatus.QUEUED, progress=0.0, error=None)
            )
            return bool(result.rowcount)  # type: ignore[attr-defined]

    def delete_job(self, job_id: str) -> None:
        with self._session() as session:
            session.execute(delete(Review).where(Review.job_id == job_id))
            session.execute(delete(Job).where(Job.id == job_id))

    def fail_interrupted_jobs(self) -> int:
        with self._session() as session:
            result = session.execute(
                update(Job)
                .where(Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]))
                .values(
                    status=JobStatus.FAILED,
                    error="Interrupted by a restart of the service",
                    finished_at=utcnow(),
                )
            )
            return int(result.rowcount)  # type: ignore[attr-defined]

    def all_jobs(self) -> list[Job]:
        with self._session() as session:
            return list(session.scalars(select(Job)))

    def finished_before(self, moment: datetime) -> list[Job]:
        with self._session() as session:
            return list(session.scalars(select(Job).where(Job.finished_at <= moment)))

    # Reviews

    def add_review(self, job_id: str, reviewer_id: str, action: str, regions: int = 0) -> None:
        with self._session() as session:
            session.add(
                Review(job_id=job_id, reviewer_id=reviewer_id, action=action, regions=regions)
            )

    def reviews(self, job_id: str) -> list[Review]:
        with self._session() as session:
            return list(
                session.scalars(select(Review).where(Review.job_id == job_id).order_by(Review.id))
            )

    # Audit

    def add_event(
        self, actor_id: str | None, action: str, object_id: str | None, outcome: str
    ) -> None:
        with self._session() as session:
            session.add(
                AuditEvent(actor_id=actor_id, action=action, object_id=object_id, outcome=outcome)
            )

    def events(self, limit: int, offset: int) -> tuple[list[AuditEvent], int]:
        with self._session() as session:
            total = session.scalar(select(func.count()).select_from(AuditEvent)) or 0
            rows = session.scalars(
                select(AuditEvent).order_by(AuditEvent.id.desc()).limit(limit).offset(offset)
            )
            return list(rows), total
