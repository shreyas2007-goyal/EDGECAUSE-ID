from __future__ import annotations

import hmac
import secrets
import smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import logger
from app.core.security import hash_token
from app.database.models import OtpVerification


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def is_smtp_configured() -> bool:
    s = get_settings()
    return bool(s.smtp_host and s.smtp_user and s.smtp_password)


def send_otp_email(recipient_email: str, otp_code: str) -> bool:
    """
    Sends a 6-digit verification OTP via configured SMTP server (e.g., Gmail SMTP).
    Returns True if delivered via SMTP, False if SMTP is not configured.
    """
    settings = get_settings()
    if not is_smtp_configured():
        return False

    msg = EmailMessage()
    msg["Subject"] = "EDGECAUSE-ID Verification Code"
    msg["From"] = settings.smtp_from or settings.smtp_user
    msg["To"] = recipient_email
    msg.set_content(
        f"Your EDGECAUSE-ID registration verification code is: {otp_code}\n\n"
        "This code expires in 10 minutes. Do not share it with anyone.\n"
        "— EDGECAUSE-ID Research & Engineering Platform"
    )

    try:
        if settings.smtp_port == 465 and not settings.smtp_use_tls:
            with smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=15) as server:
                server.login(settings.smtp_user, settings.smtp_password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as server:
                if settings.smtp_use_tls:
                    server.starttls()
                server.login(settings.smtp_user, settings.smtp_password)
                server.send_message(msg)
        return True
    except Exception as exc:
        logger.error("SMTP OTP delivery failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to send verification email via SMTP. Check SMTP settings.",
        )


def issue_email_otp(db: Session, email: str, phone_number: str = "", purpose: str = "REGISTER") -> tuple[str, bool]:
    email_norm = email.strip().lower()
    # Invalidate previous unused OTPs for this email+purpose
    db.query(OtpVerification).filter(
        OtpVerification.email == email_norm,
        OtpVerification.purpose == purpose,
        OtpVerification.is_used.is_(False),
    ).update({"is_used": True})

    raw_code = f"{secrets.randbelow(1_000_000):06d}"
    rec = OtpVerification(
        email=email_norm,
        phone_number=phone_number.strip(),
        purpose=purpose,
        code_hash=hash_token(f"{email_norm}:{purpose}:{raw_code}"),
        attempts=0,
        is_used=False,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
    )
    db.add(rec)
    db.flush()

    sent_via_smtp = send_otp_email(email_norm, raw_code)
    db.commit()
    return raw_code, sent_via_smtp


def verify_email_otp(db: Session, email: str, otp_code: str, purpose: str = "REGISTER") -> str:
    email_norm = email.strip().lower()
    rec = (
        db.query(OtpVerification)
        .filter(
            OtpVerification.email == email_norm,
            OtpVerification.purpose == purpose,
            OtpVerification.is_used.is_(False),
        )
        .order_by(OtpVerification.id.desc())
        .first()
    )
    if not rec:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No active OTP found. Request a new code.")

    if _ensure_utc(rec.expires_at) <= datetime.now(timezone.utc):
        rec.is_used = True
        db.commit()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="OTP has expired. Request a new code.")

    if rec.attempts >= 5:
        rec.is_used = True
        db.commit()
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many invalid OTP attempts.")

    expected_hash = rec.code_hash
    provided_hash = hash_token(f"{email_norm}:{purpose}:{otp_code.strip()}")
    if not hmac.compare_digest(provided_hash, expected_hash):
        rec.attempts += 1
        db.commit()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid OTP verification code.")

    rec.is_used = True
    db.flush()
    return rec.phone_number
