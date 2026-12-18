"""Command-line tools, and the export of authorized feedback."""

import io
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from mlops import export_feedback

from app import cli, manage
from app.api.auth import hash_password
from app.core.config import Policy, Settings
from app.database.models import JobStatus, ReviewStatus, Role
from app.detection.base_detector import Image
from app.main import open_repository, storage_key
from app.pipeline.orchestrator import Pipeline
from app.security.encryption import EncryptedStorage
from app.security.retention_manager import original_name, output_name

from .conftest import manager

BOX = (50, 50, 110, 120)


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> Settings:
    monkeypatch.setenv("ANON_DATA_DIR", str(settings.data_dir))
    return settings


def test_folder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    noise: Image,
    encode: Callable[..., bytes],
    capsys: pytest.CaptureFixture[str],
) -> None:
    source, output = tmp_path / "in", tmp_path / "out"
    (source / "sub").mkdir(parents=True)
    (source / "John Doe.png").write_bytes(encode(noise))
    (source / "sub" / "b.jpg").write_bytes(encode(noise, "JPEG"))
    (source / "notes.txt").write_text("not an image")
    stub = classmethod(lambda cls, s: cls(s, manager([(BOX, 0.95)], []), manager([])))
    monkeypatch.setattr(Pipeline, "from_settings", stub)
    assert cli.main([str(source), str(output), "--face", "black_box"]) == cli.EXIT_ERROR
    printed = "".join(capsys.readouterr())
    assert "2 processed" in printed
    assert "1 not processed" in printed
    assert "NOT CHECKED" in printed
    assert "John" not in printed
    assert len(list(output.rglob("*.json"))) == 2
    with pytest.raises(SystemExit):
        cli.main([str(source), str(source / "out")])


def test_create_user(
    environment: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANON_NEW_PASSWORD", "short")
    assert manage.main(["create-user", "root", "--role", "admin"]) == 1
    monkeypatch.setenv("ANON_NEW_PASSWORD", "a much longer password")
    assert manage.main(["create-user", "root", "--role", "admin"]) == 0
    assert manage.main(["create-user", "root"]) == 1
    assert "longer password" not in "".join(capsys.readouterr())
    repository = open_repository(environment)
    user = repository.user_by_name("root")
    assert user is not None
    assert user.role == Role.ADMIN


def test_only_authorized_and_approved_results_are_exported(
    environment: Settings,
    policy: Policy,
    noise: Image,
    encode: Callable[..., bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(export_feedback, "DATA", tmp_path / "datasets")
    repository = open_repository(environment)
    storage = EncryptedStorage(environment.data_dir / "files", storage_key(environment))
    user = repository.add_user("owner", hash_password("x"), Role.USER)
    assert user is not None
    result = Pipeline(environment, manager([(BOX, 0.95)], []), manager([])).process_image(
        encode(noise), policy
    )
    expected = None
    for status in (ReviewStatus.APPROVED, ReviewStatus.REJECTED, ReviewStatus.PENDING):
        for authorized in (True, False):
            job = repository.add_job(user.id, "image", policy)
            storage.write(original_name(job.id), io.BytesIO(b"ORIGINAL"))
            storage.write(output_name(job.id), io.BytesIO(result.data))
            repository.update_job(
                job.id,
                status=JobStatus.DONE,
                report=result.report.model_dump(mode="json"),
                review_status=status,
                training_authorized=authorized,
            )
            if authorized and status is ReviewStatus.APPROVED:
                expected = job.id
    assert export_feedback.export(environment) == 1
    folder = tmp_path / "datasets" / "feedback"
    (picture,) = (folder / "images").iterdir()
    assert picture.stem == expected
    assert picture.read_bytes() == result.data
    record = json.loads((folder / f"{expected}.json").read_text())
    assert record["elements"][0]["category"] == "face"
