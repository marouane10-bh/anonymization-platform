"""API behavior, with stub detectors and real storage, database and worker."""

import io
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image as PilImage

from app.api.auth import COOKIE, hash_password
from app.core.config import Category, Settings
from app.core.exceptions import ModelUnavailableError
from app.database.models import Role
from app.detection.base_detector import Image
from app.detection.detection_manager import DetectionManager
from app.main import create_app
from app.pipeline.orchestrator import Pipeline

from .conftest import manager

BOX = (50, 50, 110, 120)
PASSWORD = "correct horse battery"


class Api:
    """A logged-in account."""

    def __init__(self, client: TestClient, username: str) -> None:
        self.client = client
        response = client.post(
            "/api/v1/auth/login", json={"username": username, "password": PASSWORD}
        )
        assert response.status_code == 200
        client.cookies.clear()
        self.headers = {"Authorization": f"Bearer {response.json()['token']}"}
        self.id = response.json()["user"]["id"]

    def __call__(self, method: str, path: str, **options: Any) -> Any:
        return self.client.request(method, f"/api/v1{path}", headers=self.headers, **options)

    def wait(self, job_id: str) -> dict[str, Any]:
        for _ in range(400):
            job = self("GET", f"/jobs/{job_id}").json()
            if job["status"] in ("done", "failed"):
                return job
            time.sleep(0.02)
        raise AssertionError("the job did not finish")

    def process(self, content: bytes, query: str = "") -> dict[str, Any]:
        response = self("POST", f"/jobs{query}", content=content)
        assert response.status_code == 202, response.text
        return self.wait(response.json()["id"])


@pytest.fixture
def start(settings: Settings) -> Iterator[Callable[..., TestClient]]:
    opened = []

    def _start(*passes: list, primary: DetectionManager | None = None, **changes: object):
        configured = settings.model_copy(update=changes)
        pipeline = Pipeline(configured, primary or manager(*passes), manager([]))
        app = create_app(configured, pipeline)
        for name, role in [
            ("alice", Role.USER),
            ("bob", Role.USER),
            ("rita", Role.REVIEWER),
            ("admin", Role.ADMIN),
        ]:
            app.state.repository.add_user(name, hash_password(PASSWORD), role)
        client = TestClient(app)
        client.__enter__()
        opened.append(client)
        return client

    yield _start
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture
def picture(noise: Image, encode: Callable[..., bytes]) -> bytes:
    return encode(noise)


def test_passed_job_can_be_downloaded(start, picture: bytes) -> None:
    alice = Api(start([(BOX, 0.95)], []), "alice")
    job = alice.process(picture, "?face=black_box")
    assert job["status"] == "done"
    assert job["review_status"] == "not_required"
    assert job["report"]["decisions"][0]["method"] == "black_box"
    assert not job["original_available"]
    file = alice("GET", f"/jobs/{job['id']}/file")
    assert file.status_code == 200
    pixels = PilImage.open(io.BytesIO(file.content))
    assert pixels.getpixel((80, 80)) == (0, 0, 0)
    assert alice("GET", f"/jobs/{job['id']}/original").status_code == 410


def test_blocked_job_is_released_by_a_recorded_review(start, picture: bytes) -> None:
    alice = Api(start([(BOX, 0.25)], [(BOX, 0.25)], []), "alice")
    job = alice.process(picture)
    path = f"/jobs/{job['id']}"
    assert job["review_status"] == "pending"
    assert alice("GET", f"{path}/file").status_code == 409
    assert alice("GET", f"{path}/preview").status_code == 200

    body = {"confirm": [0], "regions": [{"category": "face", "bbox": [200, 10, 260, 60]}]}
    assert alice("POST", f"{path}/corrections", json=body).status_code == 202
    job = alice.wait(job["id"])
    assert job["review_status"] == "pending", "a corrected result still needs a person"
    assert job["report"]["manual_corrections"] == 2
    assert job["report"]["decisions"][0]["anonymize"]
    assert job["report"]["validation"]["status"] == "passed"

    assert alice("POST", f"{path}/review", json={"verdict": "approved"}).status_code == 200
    assert alice("GET", f"{path}/file").status_code == 200
    report = alice("GET", f"{path}/report.json").json()
    assert [r["action"] for r in report["reviews"]] == ["correction", "approved"]
    assert report["manual_reviews"] == 2
    pdf = alice("GET", f"{path}/report.pdf")
    assert pdf.content.startswith(b"%PDF-")

    assert alice("POST", f"{path}/review", json={"verdict": "rejected"}).status_code == 200
    assert alice("GET", f"{path}/file").status_code == 409


def test_users_cannot_reach_the_jobs_of_others(start, picture: bytes) -> None:
    client = start([(BOX, 0.95)], [], [(BOX, 0.25)])
    alice, bob, rita, admin = (Api(client, n) for n in ("alice", "bob", "rita", "admin"))
    passed, pending = alice.process(picture)["id"], alice.process(picture)["id"]
    reads = ["", "/file", "/preview", "/original", "/report.json", "/report.pdf"]
    for stranger, job_id in [(bob, passed), (bob, pending), (admin, pending), (rita, passed)]:
        for suffix in reads:
            assert stranger("GET", f"/jobs/{job_id}{suffix}").status_code == 404
        assert stranger("DELETE", f"/jobs/{job_id}").status_code == 404
        for action, body in [
            ("review", {"verdict": "approved"}),
            ("corrections", {"confirm": [0]}),
        ]:
            assert stranger("POST", f"/jobs/{job_id}/{action}", json=body).status_code == 404
    assert bob("GET", "/jobs").json()["total"] == 0
    assert bob("GET", "/jobs?to_review=true").json()["total"] == 0
    assert bob("GET", "/statistics").json()["images"] == 0

    assert [j["id"] for j in rita("GET", "/jobs?to_review=true").json()["items"]] == [pending]
    assert rita("GET", f"/jobs/{pending}/preview").status_code == 200
    assert rita("DELETE", f"/jobs/{pending}").status_code == 403


def test_second_person_can_be_enforced(start, picture: bytes) -> None:
    client = start([(BOX, 0.25)], allow_self_review=False)
    alice, rita = Api(client, "alice"), Api(client, "rita")
    path = f"/jobs/{alice.process(picture)['id']}/review"
    assert alice("POST", path, json={"verdict": "approved"}).status_code == 403
    assert rita("POST", path, json={"verdict": "approved"}).status_code == 200


def test_everything_requires_an_account(start) -> None:
    client = start([])
    public = {"/api/v1/health", "/api/v1/auth/login"}
    checked = 0
    for path, operations in client.app.openapi()["paths"].items():
        if path in public:
            continue
        for method in operations:
            url = path.replace("{job_id}", "x").replace("{user_id}", "x")
            assert client.request(method, url).status_code == 401, (method, path)
            checked += 1
    assert checked >= 18


def test_admin_pages_are_for_administrators(start) -> None:
    client = start([])
    policy = Api(client, "admin")("GET", "/policy").json()
    body = {"version": "x", "categories": policy["categories"]}
    for name in ("alice", "rita"):
        account = Api(client, name)
        assert account("GET", "/users").status_code == 403
        assert account("GET", "/audit").status_code == 403
        assert account("PATCH", f"/users/{account.id}", json={"role": "admin"}).status_code == 403
        assert account("PUT", "/policy", json=body).status_code == 403


def test_login_failures_look_the_same(start) -> None:
    client = start([])
    answers = [
        client.post("/api/v1/auth/login", json={"username": name, "password": "wrong"})
        for name in ("alice", "nobody")
    ]
    assert {a.status_code for a in answers} == {401}
    assert answers[0].json() == answers[1].json()


def test_login_attempts_are_limited(start) -> None:
    client = start([], logins_per_minute=3)
    body = {"username": "alice", "password": "wrong"}
    codes = [client.post("/api/v1/auth/login", json=body).status_code for _ in range(4)]
    assert codes == [401, 401, 401, 429]


def test_cookie_session_needs_the_csrf_header(start) -> None:
    client = start([])
    body = {"username": "alice", "password": PASSWORD}
    cookie = client.post("/api/v1/auth/login", json=body).headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=strict" in cookie
    assert client.get("/api/v1/auth/me").status_code == 200
    assert client.post("/api/v1/auth/logout").status_code == 403
    token = client.cookies[COOKIE]
    headers = {"X-Requested-With": "fetch"}
    assert client.post("/api/v1/auth/logout", headers=headers).status_code == 204
    client.cookies.clear()
    bearer = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/v1/auth/me", headers=bearer).status_code == 401


def test_disabled_account_loses_access_immediately(start) -> None:
    client = start([])
    alice, admin = Api(client, "alice"), Api(client, "admin")
    assert admin("PATCH", f"/users/{alice.id}", json={"active": False}).status_code == 204
    assert alice("GET", "/jobs").status_code == 401
    assert admin("PATCH", f"/users/{admin.id}", json={"active": False}).status_code == 409


def test_policy_versions(start, picture: bytes) -> None:
    client = start([(BOX, 0.95)], [])
    admin, alice = Api(client, "admin"), Api(client, "alice")
    policy = admin("GET", "/policy").json()
    categories = policy["categories"]
    categories["face"]["method"] = "pixelation"
    body = {"version": "2.1", "categories": categories}
    assert admin("PUT", "/policy", json=body).status_code == 201
    assert admin("PUT", "/policy", json=body).status_code == 409
    job = alice.process(picture)
    assert job["report"]["policy_version"] == "2.1"
    assert job["report"]["decisions"][0]["method"] == "pixelation"
    versions = [p["version"] for p in alice("GET", "/policy/versions").json()]
    assert versions == ["2.1", policy["version"]]
    categories["face"]["review_threshold"] = 0.99
    assert admin("PUT", "/policy", json={**body, "version": "3"}).status_code == 422


def test_input_errors(start, picture: bytes) -> None:
    alice = Api(start([], max_file_bytes=1000), "alice")
    for content, code in [(b"", 422), (b"nope", 422), (b"GIF89a" + bytes(50), 422), (picture, 413)]:
        assert alice("POST", "/jobs", content=content).status_code == code
    assert alice("POST", "/jobs?face=none", content=picture).status_code == 422
    job = alice.process(b"\x89PNG\r\n\x1a\n" + bytes(50))
    assert job["status"] == "failed"
    assert "corrupted" in job["error"]
    fake_video = alice.process(b"\x00\x00\x00\x18ftypisom" + bytes(50))
    assert fake_video["status"] == "failed"


def test_missing_model_fails_the_job_and_is_shown(start, picture: bytes) -> None:
    def unavailable():
        raise ModelUnavailableError("missing weights")

    alice = Api(start(primary=DetectionManager({Category.FACE: unavailable})), "alice")
    job = alice.process(picture)
    assert job["status"] == "failed"
    assert "face" in job["error"]
    assert not job["output_available"]
    coverage = {c["category"]: c["status"] for c in alice("GET", "/statistics").json()["coverage"]}
    assert coverage == {
        "face": "unavailable",
        "license_plate": "not_implemented",
        "sensitive_text": "not_implemented",
    }


def test_originals_are_kept_only_on_demand(start, picture: bytes) -> None:
    client = start([(BOX, 0.95)], [], store_originals=True)
    alice = Api(client, "alice")
    job = alice.process(picture)
    assert job["original_available"]
    assert alice("GET", f"/jobs/{job['id']}/original").content == picture
    assert alice("DELETE", f"/jobs/{job['id']}").status_code == 204
    assert client.app.state.storage.names() == []
    assert alice("GET", f"/jobs/{job['id']}").status_code == 404


def test_audit_trail_has_no_personal_data(start, picture: bytes, caplog) -> None:
    client = start([(BOX, 0.95)], [])
    alice, admin = Api(client, "alice"), Api(client, "admin")
    job = alice.process(picture)
    alice("GET", f"/jobs/{job['id']}/file")
    events = admin("GET", "/audit").json()["items"]
    assert {"auth.login", "job.created", "job.finished", "file.downloaded"} <= {
        e["action"] for e in events
    }
    assert "alice" not in str(events)
    assert "alice" not in caplog.text


def test_interrupted_jobs_are_reported(settings: Settings, policy) -> None:
    app = create_app(settings, Pipeline(settings, manager([]), manager([])))
    user = app.state.repository.add_user("alice", hash_password(PASSWORD), Role.USER)
    job = app.state.repository.add_job(user.id, "image", policy)
    with TestClient(app) as client:
        found = Api(client, "alice")("GET", f"/jobs/{job.id}").json()
        assert found["status"] == "failed"
        assert "restart" in found["error"]


def test_security_headers(start) -> None:
    headers = start([]).get("/api/v1/health").headers
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
    assert "unsafe" not in headers["content-security-policy"]
    assert headers["cross-origin-embedder-policy"] == "require-corp"
    assert headers["cache-control"] == "no-store"
    assert headers["x-content-type-options"] == "nosniff"
