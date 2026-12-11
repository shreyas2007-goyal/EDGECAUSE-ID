from __future__ import annotations

from typing import Callable, Optional

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.core.sessions import (
    SESSION_COOKIE_NAME,
    get_active_session,
    verify_csrf,
)
from app.database.database import get_db
from app.database.models import User, UserRole, UserSession


def get_current_session_optional(
    request: Request,
    db: Session = Depends(get_db),
) -> tuple[Optional[User], Optional[UserSession]]:  # type: ignore[name-defined]
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    sess = get_active_session(db, raw_token)
    if not sess:
        return None, None
    return sess.user, sess


def require_authenticated_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    sess = get_active_session(db, raw_token)
    if not sess:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    request.state.session = sess
    request.state.user = sess.user
    return sess.user


def require_csrf_protected(
    request: Request,
    user: User = Depends(require_authenticated_user),
) -> User:
    sess: UserSession = request.state.session
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        if not verify_csrf(request, sess):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="CSRF validation failed.",
            )
    return user


def require_roles(*allowed_roles: UserRole) -> Callable:
    def _dependency(user: User = Depends(require_authenticated_user)) -> User:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this action.",
            )
        return user

    return _dependency


def require_roles_csrf(*allowed_roles: UserRole) -> Callable:
    def _dependency(user: User = Depends(require_csrf_protected)) -> User:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this action.",
            )
        return user

    return _dependency
