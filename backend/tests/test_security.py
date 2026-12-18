import io
import os
import stat
from datetime import timedelta
from pathlib import Path

import pytest

from app.core.config import Policy, Settings
from app.core.exceptions import ConfigurationError
from app.database.models import JobStatus, Role, utcnow
from app.database.repository import Repository
from app.security.encryption import EncryptedStorage, StorageError, generate_key
from app.security.rate_limiter import RateLimiter
from app.security.retention_manager import RetentionManager, original_name, output_name


@pytest.fixture
def storage(tmp_path: Path) -> EncryptedStorage:
    return EncryptedStorage(tmp_path / "files", generate_key())


@pytest.mark.parametrize("size", [0, 1, 1 << 20, (1 << 20) + 1, 3 << 20])
def test_encryption_round_trip(storage: EncryptedStorage, size: int) -> None:
    content = os.urandom(size)
    storage.write("a.output", io.BytesIO(content))
    assert storage.read_all("a.output") == content


def test_files_are_unreadable_and_private(storage: EncryptedStorage, tmp_path: Path) -> None:
    storage.write("a.output", io.BytesIO(b"PRIVATE" * 100))
    path = tmp_path / "files" / "a.output"
    assert b"PRIVATE" not in path.read_bytes()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(StorageError):
        EncryptedStorage(tmp_path / "files", generate_key()).read_all("a.output")


def test_tampering_is_detected(storage: EncryptedStorage, tmp_path: Path) -> None:
    storage.write("a.output", io.BytesIO(os.urandom((2 << 20) + 5)))
    path = tmp_path / "files" / "a.output"
    good = path.read_bytes()
    chunk = (1 << 20) + 16
    for bad in (
        good[:-1],
        good[: 12 + 2 * chunk],  # last chunk removed
        good[:12] + good[12 + chunk : 12 + 2 * chunk] + good[12 : 12 + chunk] + good[-21:],
        good[:50] + bytes([good[50] ^ 1]) + good[51:],
        b"",
    ):
        path.write_bytes(bad)
        with pytest.raises(StorageError):
            storage.read_all("a.output")
    (tmp_path / "files" / "b.output").write_bytes(good)  # another job's file
    with pytest.raises(StorageError):
        storage.read_all("b.output")


@pytest.mark.parametrize("name", ["../x", "a/b", "/etc/passwd", "a..b", ""])
def test_storage_names_cannot_escape(storage: EncryptedStorage, name: str) -> None:
    with pytest.raises(StorageError):
        storage.read_all(name)


@pytest.mark.parametrize("key", ["", "abc", "c2hvcnQ="])
def test_invalid_keys_are_refused(tmp_path: Path, key: str) -> None:
    with pytest.raises(ConfigurationError):
        EncryptedStorage(tmp_path, key)


def test_retention(
    settings: Settings, storage: EncryptedStorage, policy: Policy, tmp_path: Path
) -> None:
    repository = Repository(f"sqlite:///{tmp_path / 'r.db'}")
    user = repository.add_user("owner", "x", Role.USER)
    assert user is not None
    ages = {"recent": 1, "original": 25, "output": 24 * 8, "report": 24 * 366}
    ids = {}
    for name, hours in ages.items():
        job = repository.add_job(user.id, "image", policy)
        repository.update_job(
            job.id, status=JobStatus.DONE, finished_at=utcnow() - timedelta(hours=hours)
        )
        storage.write(original_name(job.id), io.BytesIO(b"o"))
        storage.write(output_name(job.id), io.BytesIO(b"a"))
        ids[name] = job.id
    storage.write("unknown.original", io.BytesIO(b"x"))

    RetentionManager(settings, repository, storage).clean()

    assert set(storage.names()) == {
        original_name(ids["recent"]),
        output_name(ids["recent"]),
        output_name(ids["original"]),
    }
    assert repository.job(ids["report"]) is None
    assert repository.job(ids["output"]) is not None


def test_rate_limiter() -> None:
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    assert [limiter.allow("s", "a", 2) for _ in range(3)] == [True, True, False]
    assert limiter.allow("s", "b", 2)
    assert limiter.allow("t", "a", 2)
    now[0] = 60.0
    assert limiter.allow("s", "a", 2)
