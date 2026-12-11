from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth.service import create_user_account, record_audit_event
from app.database.database import SessionLocal
from app.database.migrations.init_db import init_db
from app.database.models import User, UserRole


def seed_user(db, username: str, email: str, password: str, role: UserRole, full_name: str) -> None:
    existing = db.query(User).filter(User.username == username.lower()).first()
    if existing:
        print(f"User '{existing.username}' already exists ({existing.role.value}).")
        return
    u = create_user_account(db, username=username, email=email, password=password, role=role, full_name=full_name)
    record_audit_event(
        db,
        event_type="USER_SEEDED",
        actor_username="seed_script",
        user_id=u.id,
        resource=f"users/{u.id}",
        details={"role": role.value},
    )
    print(f"Seeded {role.value} user '{u.username}'.")


def main() -> None:
    init_db()
    res_pw = os.environ.get("EDGECAUSE_DEMO_RESEARCHER_PW", "Researcher#2026!")
    view_pw = os.environ.get("EDGECAUSE_DEMO_VIEWER_PW", "Viewer#2026!")
    with SessionLocal() as db:
        seed_user(db, "researcher1", "researcher1@edgecause.local", res_pw, UserRole.RESEARCHER, "Lead Researcher")
        seed_user(db, "viewer1", "viewer1@edgecause.local", view_pw, UserRole.VIEWER, "Lab Viewer")
        db.commit()


if __name__ == "__main__":
    main()
