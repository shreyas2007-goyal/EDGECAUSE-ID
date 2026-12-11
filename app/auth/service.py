from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import HTTPException, status
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import (
    hash_password,
    validate_password_strength,
    verify_password,
)
from app.core.sessions import (
    create_user_session,
    revoke_all_user_sessions,
)
from app.database.models import AuditEvent, LoginAttempt, User, UserRole


def record_audit_event(
    db: Session,
    event_type: str,
    actor_username: str = "anonymous",
    user_id: Optional[int] = None,
    resource: str = "",
    outcome: str = "SUCCESS",
    ip_address: str = "127.0.0.1",
    details: Optional[dict[str, Any]] = None,
) -> AuditEvent:
    safe_details = {
        k: v
        for k, v in (details or {}).items()
        if k.lower() not in {"password", "secret", "token", "csrf_token", "session_token"}
    }
    evt = AuditEvent(
        user_id=user_id,
        actor_username=actor_username[:64],
        event_type=event_type[:64],
        resource=resource[:128],
        outcome=outcome[:32],
        ip_address=(ip_address or "127.0.0.1")[:64],
        details=safe_details,
    )
    db.add(evt)
    db.flush()
    return evt


def is_temporarily_locked(db: Session, identifier: str, ip_address: str) -> bool:
    settings = get_settings()
    window_start = datetime.now(timezone.utc) - timedelta(minutes=settings.lockout_minutes)
    ident_norm = identifier.strip().lower()
    recent_failures = (
        db.query(LoginAttempt)
        .filter(
            LoginAttempt.identifier == ident_norm,
            LoginAttempt.success.is_(False),
            LoginAttempt.attempted_at >= window_start,
        )
        .count()
    )
    return recent_failures >= settings.max_login_attempts


def authenticate_user(
    db: Session,
    identifier: str,
    password: str,
    ip_address: str = "127.0.0.1",
    user_agent: str = "",
    remember_session: bool = False,
) -> tuple[User, str, str]:
    ident_norm = identifier.strip().lower()
    if is_temporarily_locked(db, ident_norm, ip_address):
        record_audit_event(
            db,
            event_type="LOGIN_LOCKED",
            actor_username=ident_norm,
            resource="auth/login",
            outcome="BLOCKED",
            ip_address=ip_address,
            details={"reason": "temporary_rate_limit"},
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Please try again later.",
        )

    user = (
        db.query(User)
        .filter(or_(User.username == ident_norm, User.email == ident_norm))
        .first()
    )
    valid = bool(user and user.is_active and verify_password(password, user.password_hash))

    attempt = LoginAttempt(
        identifier=ident_norm,
        ip_address=(ip_address or "127.0.0.1")[:64],
        success=valid,
    )
    db.add(attempt)

    if not valid or not user:
        record_audit_event(
            db,
            event_type="LOGIN_FAILED",
            actor_username=ident_norm,
            user_id=user.id if user else None,
            resource="auth/login",
            outcome="FAILURE",
            ip_address=ip_address,
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials or account unavailable.",
        )

    # Session rotation: issue fresh session token
    ttl = get_settings().session_ttl_minutes * (3 if remember_session else 1)
    raw_session, raw_csrf, _ = create_user_session(
        db, user, ip_address=ip_address, user_agent=user_agent, ttl_minutes=ttl
    )
    user.last_login_at = datetime.now(timezone.utc)
    record_audit_event(
        db,
        event_type="LOGIN_SUCCESS",
        actor_username=user.username,
        user_id=user.id,
        resource="auth/login",
        outcome="SUCCESS",
        ip_address=ip_address,
    )
    db.commit()
    return user, raw_session, raw_csrf


def create_user_account(
    db: Session,
    username: str,
    email: str,
    password: str,
    role: UserRole = UserRole.RESEARCHER,
    full_name: str = "",
    phone_number: str = "",
    email_verified: bool = False,
) -> User:
    pw_errors = validate_password_strength(password)
    if pw_errors:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=" ".join(pw_errors))

    uname = username.strip().lower()
    mail = email.strip().lower()
    existing = db.query(User).filter(or_(User.username == uname, User.email == mail)).first()
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username or email already exists.")

    user = User(
        username=uname,
        email=mail,
        phone_number=phone_number.strip(),
        email_verified=email_verified,
        full_name=full_name.strip(),
        password_hash=hash_password(password),
        role=role,
        is_active=True,
    )
    db.add(user)
    db.flush()
    return user


def change_user_password(
    db: Session,
    user: User,
    current_password: str,
    new_password: str,
    ip_address: str = "127.0.0.1",
) -> None:
    if not verify_password(current_password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Current password is incorrect.")
    pw_errors = validate_password_strength(new_password)
    if pw_errors:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=" ".join(pw_errors))

    user.password_hash = hash_password(new_password)
    revoke_all_user_sessions(db, user.id)
    record_audit_event(
        db,
        event_type="PASSWORD_CHANGED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"users/{user.id}",
        outcome="SUCCESS",
        ip_address=ip_address,
    )
    db.commit()
