from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.core.security import hash_password, validate_password_strength, verify_password
from app.database.database import SessionLocal
from app.database.models import AuditEvent, UserSession
from app.main import app
from tests.conftest import login_client


def test_argon2id_password_hashing():
    pw = "Strong#Edge2026"
    h = hash_password(pw)
    assert h.startswith("$argon2id$")
    assert verify_password(pw, h)
    assert not verify_password("wrong-password", h)
    assert validate_password_strength("weak")


def test_login_validation_and_generic_error():
    client = TestClient(app)
    r1 = client.post("/auth/login", json={"identifier": "nonexistent_user", "password": "BadPassword1!"})
    r2 = client.post("/auth/login", json={"identifier": "res_one", "password": "WrongPassword1!"})
    assert r1.status_code == 401
    assert r2.status_code == 401
    assert r1.json()["detail"] == r2.json()["detail"]  # No user enumeration


def test_temporary_lockout_on_repeated_failures():
    client = TestClient(app)
    for _ in range(5):
        client.post("/auth/login", json={"identifier": "lock_probe", "password": "BadPassword1!"})
    r = client.post("/auth/login", json={"identifier": "lock_probe", "password": "BadPassword1!"})
    assert r.status_code == 429


def test_session_logout_revocation_and_expiration():
    client, csrf = login_client("res_one", "ResOne#Pass123")
    assert client.get("/auth/me").status_code == 200

    # Logout revokes session
    r_out = client.post("/auth/logout", headers={"X-CSRF-Token": csrf})
    assert r_out.status_code == 200
    assert client.get("/auth/me").status_code == 401

    # Expired session rejected
    client2, _ = login_client("res_one", "ResOne#Pass123")
    with SessionLocal() as db:
        latest = db.query(UserSession).order_by(UserSession.id.desc()).first()
        latest.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
        db.commit()
    assert client2.get("/auth/me").status_code == 401


def test_secrets_not_in_audit_log():
    login_client("res_one", "ResOne#Pass123")
    with SessionLocal() as db:
        evts = db.query(AuditEvent).all()
        for e in evts:
            serialized = str(e.details)
            assert "ResOne#Pass123" not in serialized
            assert "password" not in serialized.lower()


def test_multi_user_registration_defaults_to_researcher():
    client = TestClient(app)
    r = client.post(
        "/auth/register",
        json={
            "username": "new_researcher",
            "email": "new_res@test.local",
            "full_name": "New Researcher",
            "password": "NewUser#Pass123",
        },
    )
    assert r.status_code == 201
    assert r.json()["user"]["role"] == "RESEARCHER"
    me = client.get("/auth/me")
    assert me.status_code == 200
    assert me.json()["username"] == "new_researcher"


def test_email_otp_registration_and_phone_storage():
    client = TestClient(app)
    r_req = client.post(
        "/auth/register/request-otp",
        json={
            "username": "gmail_user",
            "email": "gmail.researcher@gmail.com",
            "phone_number": "+919876543210",
            "password": "Gmail#User2026!",
        },
    )
    assert r_req.status_code == 200
    otp = r_req.json()["dev_otp_preview"]
    assert len(otp) == 6

    # Wrong OTP must be rejected
    r_bad = client.post(
        "/auth/register/verify-otp",
        json={
            "username": "gmail_user",
            "email": "gmail.researcher@gmail.com",
            "phone_number": "+919876543210",
            "password": "Gmail#User2026!",
            "otp_code": "000000" if otp != "000000" else "111111",
        },
    )
    assert r_bad.status_code == 400

    # Valid OTP creates RESEARCHER account with verified email + phone
    r_ok = client.post(
        "/auth/register/verify-otp",
        json={
            "username": "gmail_user",
            "email": "gmail.researcher@gmail.com",
            "phone_number": "+919876543210",
            "password": "Gmail#User2026!",
            "otp_code": otp,
        },
    )
    assert r_ok.status_code == 201
    u = r_ok.json()["user"]
    assert u["role"] == "RESEARCHER"
    assert u["email_verified"] is True
    assert u["phone_number"] == "+919876543210"
