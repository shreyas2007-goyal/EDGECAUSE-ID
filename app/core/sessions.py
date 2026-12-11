from __future__ import annotations

import hmac
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Request, Response
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import generate_opaque_token, hash_token
from app.database.models import User, UserSession

SESSION_COOKIE_NAME = "edgecause_session"
CSRF_COOKIE_NAME = "edgecause_csrf"
CSRF_HEADER_NAME = "X-CSRF-Token"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def create_user_session(
    db: Session,
    user: User,
    ip_address: str = "127.0.0.1",
    user_agent: str = "",
    ttl_minutes: Optional[int] = None,
) -> tuple[str, str, UserSession]:
    settings = get_settings()
    ttl = ttl_minutes or settings.session_ttl_minutes
    raw_session_token = generate_opaque_token()
    raw_csrf_token = generate_opaque_token()

    now = datetime.now(timezone.utc)
    session_obj = UserSession(
        user_id=user.id,
        token_hash=hash_token(raw_session_token),
        csrf_token_hash=hash_token(raw_csrf_token),
        ip_address=(ip_address or "127.0.0.1")[:64],
        user_agent=(user_agent or "")[:255],
        is_revoked=False,
        created_at=now,
        expires_at=now + timedelta(minutes=ttl),
    )
    db.add(session_obj)
    db.flush()
    return raw_session_token, raw_csrf_token, session_obj


def set_session_cookies(response: Response, raw_session_token: str, raw_csrf_token: str) -> None:
    settings = get_settings()
    max_age = settings.session_ttl_minutes * 60
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_session_token,
        httponly=True,
        secure=settings.https_only,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=raw_csrf_token,
        httponly=False,
        secure=settings.https_only,
        samesite="lax",
        max_age=max_age,
        path="/",
    )


def clear_session_cookies(response: Response) -> None:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    response.delete_cookie(key=CSRF_COOKIE_NAME, path="/")


def get_active_session(db: Session, raw_session_token: Optional[str]) -> Optional[UserSession]:
    if not raw_session_token:
        return None
    token_h = hash_token(raw_session_token)
    sess = (
        db.query(UserSession)
        .filter(UserSession.token_hash == token_h, UserSession.is_revoked.is_(False))
        .first()
    )
    if not sess:
        return None
    if _ensure_utc(sess.expires_at) <= datetime.now(timezone.utc):
        sess.is_revoked = True
        db.commit()
        return None
    if not sess.user or not sess.user.is_active:
        return None
    return sess


def verify_csrf(request: Request, session_obj: UserSession, form_csrf: Optional[str] = None) -> bool:
    provided = request.headers.get(CSRF_HEADER_NAME) or form_csrf
    if not provided:
        return False
    provided_hash = hash_token(provided)
    return hmac.compare_digest(provided_hash, session_obj.csrf_token_hash)


def revoke_session(db: Session, session_obj: UserSession) -> None:
    session_obj.is_revoked = True
    db.flush()


def revoke_all_user_sessions(db: Session, user_id: int) -> int:
    count = (
        db.query(UserSession)
        .filter(UserSession.user_id == user_id, UserSession.is_revoked.is_(False))
        .update({"is_revoked": True})
    )
    db.flush()
    return count
