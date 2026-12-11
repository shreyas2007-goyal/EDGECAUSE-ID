from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import login_client


def test_unauthenticated_api_blocked():
    client = TestClient(app)
    assert client.get("/auth/me").status_code == 401
    assert client.get("/api/datasets").status_code == 401
    assert client.get("/api/experiments").status_code == 401
    assert client.post("/api/experiments", json={}).status_code == 401


def test_csrf_protection_enforced():
    client, csrf = login_client("res_one", "ResOne#Pass123")
    r_no_csrf = client.post("/api/datasets/import")
    assert r_no_csrf.status_code == 403

    r_bad_csrf = client.post("/api/datasets/import", headers={"X-CSRF-Token": "forged-token"})
    assert r_bad_csrf.status_code == 403

    r_ok = client.post("/api/datasets/import", headers={"X-CSRF-Token": csrf})
    assert r_ok.status_code == 200


def test_security_headers_present():
    client = TestClient(app)
    r = client.get("/login")
    assert r.status_code == 200
    assert "Content-Security-Policy" in r.headers
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"


def test_invalid_inputs_sql_injection_and_path_traversal():
    client, csrf = login_client("res_one", "ResOne#Pass123")

    # Invalid sample_id / path traversal attempt
    r = client.post(
        "/api/experiments",
        headers={"X-CSRF-Token": csrf},
        json={"sample_id": "../../etc/passwd", "stage": "SENSOR", "fault_type": "gaussian_noise"},
    )
    assert r.status_code == 422

    # SQL injection attempt in search query parameter (handled safely via parameterized SQLAlchemy)
    r_sqli = client.get("/api/experiments?search=' OR 1=1;--")
    assert r_sqli.status_code == 200

    # Malicious file extension upload rejected
    r_up = client.post(
        "/api/datasets/import",
        headers={"X-CSRF-Token": csrf},
        files={"file": ("evil.pkl", b"not-a-zip", "application/octet-stream")},
    )
    assert r_up.status_code == 400
