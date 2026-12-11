from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth.service import create_user_account, record_audit_event
from app.database.database import SessionLocal
from app.database.migrations.init_db import init_db
from app.database.models import User, UserRole


def main() -> None:
    init_db()
    username = os.environ.get("EDGECAUSE_ADMIN_USERNAME", "").strip()
    email = os.environ.get("EDGECAUSE_ADMIN_EMAIL", "").strip()
    password = os.environ.get("EDGECAUSE_ADMIN_PASSWORD", "")

    if not username:
        username = input("Admin username: ").strip()
    if not email:
        email = input("Admin email: ").strip()
    if not password:
        password = getpass.getpass("Admin password (min 10 chars, upper/lower/digit/special): ")

    with SessionLocal() as db:
        existing = db.query(User).filter(User.username == username.lower()).first()
        if existing:
            print(f"Admin user '{existing.username}' already exists (id={existing.id}).")
            return
        user = create_user_account(
            db=db,
            username=username,
            email=email,
            password=password,
            role=UserRole.ADMIN,
            full_name="System Administrator",
        )
        record_audit_event(
            db,
            event_type="ADMIN_BOOTSTRAPPED",
            actor_username=user.username,
            user_id=user.id,
            resource=f"users/{user.id}",
            outcome="SUCCESS",
        )
        db.commit()
        print(f"Bootstrapped ADMIN user '{user.username}' (id={user.id}).")


if __name__ == "__main__":
    main()
