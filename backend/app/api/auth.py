"""Accounts, sessions and roles.

Sessions are random tokens stored hashed, so that they can be revoked and so that a copy of
the database gives no access. Browsers hold the token in an HttpOnly cookie; scripts send it
as a bearer token.
"""

import hashlib
import secrets
from datetime import timedelta
from typing import Annotated

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, Request, status

from app.core.config import Settings
from app.database.models import Role, User, utcnow
from app.database.repository import Repository

COOKIE = "anon_session"
CSRF_HEADER = "x-requested-with"
MIN_PASSWORD_LENGTH = 12

_hasher = PasswordHasher()
# Verified when the account does not exist, so that response times do not reveal accounts.
_DUMMY_HASH = _hasher.hash(secrets.token_hex(16))


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def _matches(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def log_in(
    repository: Repository, settings: Settings, username: str, password: str
) -> tuple[User, str] | None:
    user = repository.user_by_name(username)
    valid = _matches(user.password_hash if user else _DUMMY_HASH, password)
    if user is None or not valid or not user.active:
        return None
    token = secrets.token_urlsafe(32)
    repository.add_session(
        _hash_token(token), user.id, utcnow() + timedelta(hours=settings.session_hours)
    )
    return user, token


def log_out(repository: Repository, token: str) -> None:
    repository.end_session(_hash_token(token))


def session_token(request: Request) -> str | None:
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and value:
        return value
    token = request.cookies.get(COOKIE)
    if token and request.method not in ("GET", "HEAD") and CSRF_HEADER not in request.headers:
        # Another site can make a browser send the cookie, but not this header.
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Missing X-Requested-With header")
    return token


def current_user(request: Request) -> User:
    repository: Repository = request.app.state.repository
    token = session_token(request)
    user = repository.user_of_session(_hash_token(token)) if token else None
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    settings: Settings = request.app.state.settings
    if not request.app.state.limiter.allow("api", user.id, settings.requests_per_minute):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many requests")
    return user


CurrentUser = Annotated[User, Depends(current_user)]


def admin_user(user: CurrentUser) -> User:
    if user.role != Role.ADMIN:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Administrators only")
    return user


AdminUser = Annotated[User, Depends(admin_user)]
