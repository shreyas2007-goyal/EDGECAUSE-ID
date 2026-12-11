from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Use isolated test SQLite database
TEST_DB = ROOT / "data" / "test_edgecause.db"
os.environ["EDGECAUSE_DATABASE_URL"] = f"sqlite:///{TEST_DB.as_posix()}"
os.environ["EDGECAUSE_ENV"] = "test"

from app.core.config import get_settings  # noqa: E402
get_settings.cache_clear()

from app.auth.service import create_user_account  # noqa: E402
from app.database.database import Base, SessionLocal, engine  # noqa: E402
from app.database.models import UserRole  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    if TEST_DB.exists():
        TEST_DB.unlink()
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        create_user_account(db, "admin_test", "admin@test.local", "Admin#Pass123", UserRole.ADMIN, "Admin")
        create_user_account(db, "res_one", "res1@test.local", "ResOne#Pass123", UserRole.RESEARCHER, "Researcher 1")
        create_user_account(db, "res_two", "res2@test.local", "ResTwo#Pass123", UserRole.RESEARCHER, "Researcher 2")
        create_user_account(db, "viewer_test", "viewer@test.local", "Viewer#Pass123", UserRole.VIEWER, "Viewer")
        db.commit()
    yield
    engine.dispose()
    if TEST_DB.exists():
        TEST_DB.unlink()


def login_client(username: str, password: str) -> tuple[TestClient, str]:
    client = TestClient(app)
    r = client.post("/auth/login", json={"identifier": username, "password": password})
    assert r.status_code == 200, r.text
    csrf = r.json()["csrf_token"]
    return client, csrf
