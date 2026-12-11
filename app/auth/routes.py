from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
from pathlib import Path
from sqlalchemy.orm import Session

from app.auth.schemas import (
    ChangePasswordRequest,
    CreateUserRequest,
    LoginRequest,
    ProfileUpdateRequest,
    RegisterRequest,
    ThemePreferenceRequest,
    UpdateUserRequest,
    VerifyOtpRegisterRequest,
)
from app.auth.service import (
    authenticate_user,
    change_user_password,
    create_user_account,
    record_audit_event,
)
from app.core.config import get_settings
from app.core.permissions import (
    require_authenticated_user,
    require_csrf_protected,
    require_roles,
    require_roles_csrf,
)
from app.core.security import safe_resolve_path, validate_password_strength, validate_upload_metadata
from app.core.sessions import (
    clear_session_cookies,
    create_user_session,
    revoke_all_user_sessions,
    revoke_session,
    set_session_cookies,
)
from app.database.database import get_db
from app.database.models import AuditEvent, User, UserRole, UserSession
from app.services.email_service import issue_email_otp, verify_email_otp

router = APIRouter(tags=["Authentication & Administration"])


@router.post("/auth/login")
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    ua = request.headers.get("user-agent", "")
    user, raw_session, raw_csrf = authenticate_user(
        db=db,
        identifier=payload.identifier,
        password=payload.password,
        ip_address=ip,
        user_agent=ua,
        remember_session=payload.remember_session,
    )
    set_session_cookies(response, raw_session, raw_csrf)
    return {
        "authenticated": True,
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role.value,
            "theme": user.theme_preference,
        },
        "csrf_token": raw_csrf,
    }


@router.post("/auth/register/request-otp")
def request_register_otp(
    payload: RegisterRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    pw_errors = validate_password_strength(payload.password)
    if pw_errors:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=" ".join(pw_errors))

    uname = payload.username.strip().lower()
    mail = payload.email.strip().lower()
    existing = db.query(User).filter((User.username == uname) | (User.email == mail)).first()
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username or email already exists.")

    raw_code, sent_via_smtp = issue_email_otp(db, email=mail, phone_number=payload.phone_number, purpose="REGISTER")
    record_audit_event(
        db,
        event_type="OTP_REQUESTED",
        actor_username=uname,
        resource="auth/register/request-otp",
        outcome="SUCCESS",
        ip_address=ip,
        details={"smtp_delivered": sent_via_smtp},
    )
    db.commit()

    resp: dict = {
        "otp_sent": True,
        "smtp_configured": sent_via_smtp,
        "message": (
            f"Verification OTP sent to {mail} via SMTP."
            if sent_via_smtp
            else "SMTP is not configured in .env; using local development OTP preview."
        ),
    }
    if not sent_via_smtp and get_settings().env in {"development", "test"}:
        resp["dev_otp_preview"] = raw_code
    return resp


@router.post("/auth/register/verify-otp", status_code=status.HTTP_201_CREATED)
def verify_register_otp(
    payload: VerifyOtpRegisterRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    ua = request.headers.get("user-agent", "")
    verify_email_otp(db, email=payload.email, otp_code=payload.otp_code, purpose="REGISTER")

    user = create_user_account(
        db=db,
        username=payload.username,
        email=payload.email,
        password=payload.password,
        role=UserRole.RESEARCHER,
        full_name=payload.full_name,
        phone_number=payload.phone_number,
        email_verified=True,
    )
    raw_session, raw_csrf, _ = create_user_session(db, user, ip_address=ip, user_agent=ua)
    record_audit_event(
        db,
        event_type="USER_REGISTERED_OTP",
        actor_username=user.username,
        user_id=user.id,
        resource=f"users/{user.id}",
        outcome="SUCCESS",
        ip_address=ip,
        details={"role": user.role.value, "email_verified": True},
    )
    db.commit()
    set_session_cookies(response, raw_session, raw_csrf)
    return {
        "authenticated": True,
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "phone_number": user.phone_number,
            "email_verified": user.email_verified,
            "full_name": user.full_name,
            "role": user.role.value,
            "theme": user.theme_preference,
        },
        "csrf_token": raw_csrf,
    }


@router.post("/auth/register", status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    ua = request.headers.get("user-agent", "")
    user = create_user_account(
        db=db,
        username=payload.username,
        email=payload.email,
        password=payload.password,
        role=UserRole.RESEARCHER,
        full_name=payload.full_name,
        phone_number=payload.phone_number,
        email_verified=False,
    )
    raw_session, raw_csrf, _ = create_user_session(db, user, ip_address=ip, user_agent=ua)
    record_audit_event(
        db,
        event_type="USER_REGISTERED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"users/{user.id}",
        outcome="SUCCESS",
        ip_address=ip,
        details={"role": user.role.value},
    )
    db.commit()
    set_session_cookies(response, raw_session, raw_csrf)
    return {
        "authenticated": True,
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role.value,
            "theme": user.theme_preference,
        },
        "csrf_token": raw_csrf,
    }


@router.post("/auth/logout")
def logout(
    request: Request,
    response: Response,
    user: User = Depends(require_csrf_protected),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    sess: UserSession = request.state.session
    revoke_session(db, sess)
    record_audit_event(
        db,
        event_type="LOGOUT",
        actor_username=user.username,
        user_id=user.id,
        resource="auth/logout",
        outcome="SUCCESS",
        ip_address=ip,
    )
    db.commit()
    clear_session_cookies(response)
    return {"logged_out": True}


@router.get("/auth/me")
def me(user: User = Depends(require_authenticated_user)):
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role.value,
        "theme": user.theme_preference,
        "is_active": user.is_active,
        "last_login_at": user.last_login_at.isoformat() if user.last_login_at else None,
    }


@router.post("/auth/password/change")
def password_change(
    payload: ChangePasswordRequest,
    request: Request,
    response: Response,
    user: User = Depends(require_csrf_protected),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    change_user_password(db, user, payload.current_password, payload.new_password, ip_address=ip)
    clear_session_cookies(response)
    return {"password_changed": True, "reauthentication_required": True}


@router.post("/auth/theme")
def update_theme(
    payload: ThemePreferenceRequest,
    user: User = Depends(require_csrf_protected),
    db: Session = Depends(get_db),
):
    user.theme_preference = payload.theme
    db.commit()
    return {"theme": user.theme_preference}


@router.post("/auth/profile")
def update_profile(
    payload: ProfileUpdateRequest,
    request: Request,
    user: User = Depends(require_csrf_protected),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    user.full_name = payload.full_name.strip()
    user.phone_number = payload.phone_number.strip()
    user.title_role = payload.title_role.strip()
    user.organization = payload.organization.strip()
    user.bio = payload.bio.strip()
    record_audit_event(
        db,
        event_type="PROFILE_UPDATED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"users/{user.id}/profile",
        ip_address=ip,
    )
    db.commit()
    return {"updated": True}


@router.post("/auth/profile/avatar")
async def upload_avatar(
    request: Request,
    file: UploadFile = File(...),
    user: User = Depends(require_csrf_protected),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    content = await file.read()
    ext = validate_upload_metadata(
        file.filename or "", len(content), allowed_extensions=(".png", ".jpg", ".jpeg", ".webp")
    )
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Avatar image must be under 5 MB.")

    avatar_dir = get_settings().data_dir / "avatars"
    avatar_dir.mkdir(parents=True, exist_ok=True)
    fname = f"user_{user.id}{ext}"
    dest = safe_resolve_path(avatar_dir, fname)
    dest.write_bytes(content)

    user.avatar_filename = fname
    record_audit_event(
        db,
        event_type="AVATAR_UPDATED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"users/{user.id}/avatar",
        ip_address=ip,
    )
    db.commit()
    return {"avatar_url": f"/auth/avatar/{user.id}"}


@router.get("/auth/avatar/{user_id}")
def get_avatar(
    user_id: int,
    current_user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    if current_user.id != user_id and current_user.role != UserRole.ADMIN:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    target = db.query(User).filter(User.id == user_id).first()
    if not target or not target.avatar_filename:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Avatar not found.")
    avatar_dir = get_settings().data_dir / "avatars"
    path = safe_resolve_path(avatar_dir, Path(target.avatar_filename).name)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Avatar file missing.")
    return FileResponse(path)


@router.get("/api/admin/users")
def list_users(
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    users = db.query(User).order_by(User.id.asc()).all()
    return [
        {
            "id": u.id,
            "username": u.username,
            "email": u.email,
            "full_name": u.full_name,
            "role": u.role.value,
            "is_active": u.is_active,
            "created_at": u.created_at.isoformat(),
            "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None,
        }
        for u in users
    ]


@router.post("/api/admin/users", status_code=status.HTTP_201_CREATED)
def admin_create_user(
    payload: CreateUserRequest,
    request: Request,
    admin: User = Depends(require_roles_csrf(UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    new_user = create_user_account(
        db=db,
        username=payload.username,
        email=payload.email,
        password=payload.password,
        role=payload.role,
        full_name=payload.full_name,
    )
    record_audit_event(
        db,
        event_type="USER_CREATED",
        actor_username=admin.username,
        user_id=admin.id,
        resource=f"users/{new_user.id}",
        outcome="SUCCESS",
        ip_address=ip,
        details={"created_username": new_user.username, "role": new_user.role.value},
    )
    db.commit()
    return {
        "id": new_user.id,
        "username": new_user.username,
        "email": new_user.email,
        "role": new_user.role.value,
        "is_active": new_user.is_active,
    }


@router.patch("/api/admin/users/{user_id}")
def admin_update_user(
    user_id: int,
    payload: UpdateUserRequest,
    request: Request,
    admin: User = Depends(require_roles_csrf(UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    if target.id == admin.id and payload.is_active is False:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot disable your own admin account.")

    changes: dict = {}
    if payload.role is not None and payload.role != target.role:
        changes["role"] = f"{target.role.value}->{payload.role.value}"
        target.role = payload.role
    if payload.is_active is not None and payload.is_active != target.is_active:
        changes["is_active"] = payload.is_active
        target.is_active = payload.is_active
        if not payload.is_active:
            revoke_all_user_sessions(db, target.id)
    if payload.full_name is not None:
        target.full_name = payload.full_name.strip()

    record_audit_event(
        db,
        event_type="USER_UPDATED",
        actor_username=admin.username,
        user_id=admin.id,
        resource=f"users/{target.id}",
        outcome="SUCCESS",
        ip_address=ip,
        details=changes,
    )
    db.commit()
    return {
        "id": target.id,
        "username": target.username,
        "role": target.role.value,
        "is_active": target.is_active,
    }


@router.post("/api/admin/users/{user_id}/revoke-sessions")
def admin_revoke_sessions(
    user_id: int,
    request: Request,
    admin: User = Depends(require_roles_csrf(UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    revoked = revoke_all_user_sessions(db, user_id)
    record_audit_event(
        db,
        event_type="SESSIONS_REVOKED",
        actor_username=admin.username,
        user_id=admin.id,
        resource=f"users/{user_id}",
        outcome="SUCCESS",
        ip_address=ip,
        details={"revoked_count": revoked},
    )
    db.commit()
    return {"user_id": user_id, "revoked_count": revoked}


@router.get("/api/admin/audit")
def list_audit_events(
    limit: int = 100,
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    limit = max(1, min(limit, 500))
    events = db.query(AuditEvent).order_by(AuditEvent.id.desc()).limit(limit).all()
    return [
        {
            "id": e.id,
            "actor_username": e.actor_username,
            "event_type": e.event_type,
            "resource": e.resource,
            "outcome": e.outcome,
            "ip_address": e.ip_address,
            "details": e.details,
            "created_at": e.created_at.isoformat(),
        }
        for e in events
    ]
