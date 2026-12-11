from __future__ import annotations

from sqlalchemy import text

from app.database.database import Base, engine
import app.database.models  # noqa: F401


def init_db() -> None:
    """Create all database tables idempotently and apply lightweight additive column checks."""
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(users)")).fetchall()}
        if "phone_number" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN phone_number VARCHAR(24) NOT NULL DEFAULT ''"))
        if "email_verified" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN email_verified BOOLEAN NOT NULL DEFAULT 0"))
        if "title_role" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN title_role VARCHAR(120) NOT NULL DEFAULT ''"))
        if "organization" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN organization VARCHAR(120) NOT NULL DEFAULT ''"))
        if "bio" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN bio TEXT NOT NULL DEFAULT ''"))
        if "avatar_filename" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN avatar_filename VARCHAR(255) NOT NULL DEFAULT ''"))


if __name__ == "__main__":
    init_db()
    print("Database schema initialized successfully.")
