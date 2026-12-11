from __future__ import annotations

import re
from typing import Optional
from pydantic import BaseModel, Field, field_validator

from app.database.models import UserRole


def _validate_phone(v: str) -> str:
    v = v.strip()
    if not v:
        return ""
    cleaned = re.sub(r"[\s\-()]", "", v)
    if not re.match(r"^\+?\d{10,15}$", cleaned):
        raise ValueError("Phone number must be 10–15 digits (optional leading +).")
    return cleaned


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=2, max_length=255)
    password: str = Field(..., min_length=1, max_length=256)
    remember_session: bool = False


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str = Field(..., min_length=5, max_length=255)
    phone_number: str = Field(default="", max_length=24)
    full_name: str = Field(default="", max_length=120)
    password: str = Field(..., min_length=10, max_length=256)

    @field_validator("email")
    @classmethod
    def validate_email_format(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("Invalid email address format.")
        return v

    @field_validator("phone_number")
    @classmethod
    def validate_phone_format(cls, v: str) -> str:
        return _validate_phone(v)


class VerifyOtpRegisterRequest(RegisterRequest):
    otp_code: str = Field(..., min_length=6, max_length=6, pattern=r"^\d{6}$")


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=256)
    new_password: str = Field(..., min_length=10, max_length=256)


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str = Field(..., min_length=5, max_length=255)
    full_name: str = Field(default="", max_length=120)
    password: str = Field(..., min_length=10, max_length=256)
    role: UserRole = UserRole.RESEARCHER

    @field_validator("email")
    @classmethod
    def validate_email_format(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("Invalid email address format.")
        return v


class UpdateUserRequest(BaseModel):
    role: Optional[UserRole] = None
    is_active: Optional[bool] = None
    full_name: Optional[str] = Field(default=None, max_length=120)


class ThemePreferenceRequest(BaseModel):
    theme: str = Field(..., pattern=r"^(system|light|dark)$")


class ProfileUpdateRequest(BaseModel):
    full_name: str = Field(default="", max_length=120)
    phone_number: str = Field(default="", max_length=24)
    title_role: str = Field(default="", max_length=120)
    organization: str = Field(default="", max_length=120)
    bio: str = Field(default="", max_length=600)

    @field_validator("phone_number")
    @classmethod
    def validate_phone_format(cls, v: str) -> str:
        return _validate_phone(v)
