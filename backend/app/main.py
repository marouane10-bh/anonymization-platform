"""FastAPI application factory. Run with: uvicorn --factory app.main:create_app"""

import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import Settings, load_policy
from app.core.exceptions import (
    AnonymizationError,
    InvalidMediaError,
    MediaTooLargeError,
    RequiredDetectorUnavailableError,
)
from app.core.logging import configure_logging
from app.database.repository import Repository
from app.pipeline.jobs import JobService
from app.pipeline.orchestrator import Pipeline
from app.reporting.audit_logger import AuditLogger
from app.security.encryption import EncryptedStorage, generate_key
from app.security.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; "
    "img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; font-src 'self'; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


def storage_key(settings: Settings) -> str:
    """The configured key or, for local use, one generated next to the data."""
    if settings.storage_key is not None:
        return settings.storage_key.get_secret_value()
    path = settings.data_dir / "storage.key"
    if not path.exists():
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as out:
            out.write(generate_key())
    logger.warning("ANON_STORAGE_KEY is not set: the key is stored next to the encrypted files")
    return path.read_text(encoding="ascii").strip()


def open_repository(settings: Settings) -> Repository:
    settings.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    return Repository(settings.database_url or f"sqlite:///{settings.data_dir / 'app.db'}")


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level)
    repository = open_repository(settings)
    if repository.active_policy() is None:
        repository.add_policy(load_policy(settings.policy_path), None)
    storage = EncryptedStorage(settings.data_dir / "files", storage_key(settings))
    audit = AuditLogger(repository)
    pipeline = pipeline or Pipeline.from_settings(settings)
    jobs = JobService(settings, repository, storage, pipeline, audit)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        jobs.start()
        yield
        jobs.stop()
        repository.close()

    app = FastAPI(title="Image & Video Anonymization Platform", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.repository = repository
    app.state.storage = storage
    app.state.audit = audit
    app.state.pipeline = pipeline
    app.state.jobs = jobs
    app.state.limiter = RateLimiter()

    @app.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        headers = response.headers
        headers["X-Content-Type-Options"] = "nosniff"
        headers["Referrer-Policy"] = "no-referrer"
        headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        headers["Cross-Origin-Opener-Policy"] = "same-origin"
        headers["Cross-Origin-Resource-Policy"] = "same-origin"
        headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        if request.url.path.startswith("/assets/"):
            headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            headers["Cache-Control"] = "no-store"
        if request.url.path != "/docs":  # loads its scripts from a CDN
            headers["Content-Security-Policy"] = _CSP
        if settings.cookie_secure:
            headers["Strict-Transport-Security"] = "max-age=31536000"
        return response

    @app.exception_handler(AnonymizationError)
    async def expected_error(_: Request, exc: AnonymizationError) -> JSONResponse:
        match exc:
            case MediaTooLargeError():
                code = 413
            case InvalidMediaError():
                code = 422
            case RequiredDetectorUnavailableError():
                code = 503
            case _:
                return JSONResponse({"detail": "Internal processing error"}, 500)
        return JSONResponse({"detail": str(exc)}, code)

    app.include_router(router)
    _serve_frontend(app, settings)
    return app


def _serve_frontend(app: FastAPI, settings: Settings) -> None:
    index = settings.frontend_dir / "index.html"
    if not index.is_file():
        logger.warning("the web interface is not built: only the API is available")
        return
    app.mount("/assets", StaticFiles(directory=settings.frontend_dir / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def page(path: str) -> Response:
        """Every other address belongs to the single-page application."""
        if path.startswith("api/"):
            return JSONResponse({"detail": "Not Found"}, 404)
        return FileResponse(index)
