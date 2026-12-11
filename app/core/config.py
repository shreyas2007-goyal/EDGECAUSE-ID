from __future__ import annotations

import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


def _load_yaml_config() -> dict[str, Any]:
    cfg_path = BASE_DIR / "config" / "settings.yaml"
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EDGECAUSE_",
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    secret_key: str = ""
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'edgecause.db').as_posix()}"
    https_only: bool = False
    session_ttl_minutes: int = 480
    max_login_attempts: int = 5
    lockout_minutes: int = 15
    audit_retention_days: int = 90
    max_upload_bytes: int = 50 * 1024 * 1024

    # Optional SMTP configuration for Email OTP (e.g. smtp.gmail.com:587)
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_use_tls: bool = True

    def model_post_init(self, __context: Any) -> None:
        if not self.secret_key:
            # Ephemeral secret for local/test runs if not provided via env
            object.__setattr__(self, "secret_key", secrets.token_hex(32))

    @property
    def base_dir(self) -> Path:
        return BASE_DIR

    @property
    def data_dir(self) -> Path:
        return BASE_DIR / "data"

    @property
    def checkpoints_dir(self) -> Path:
        return BASE_DIR / "models" / "checkpoints"

    @property
    def artifacts_dir(self) -> Path:
        return BASE_DIR / "artifacts"

    @property
    def yaml_config(self) -> dict[str, Any]:
        return _load_yaml_config()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
