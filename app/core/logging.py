from __future__ import annotations

import logging
import re
from typing import Any

SENSITIVE_KEYS = re.compile(
    r"(password|secret|token|cookie|session_id|csrf|authorization)", re.IGNORECASE
)


class RedactingFilter(logging.Filter):
    """Prevents accidental leakage of credentials or session tokens into logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = SENSITIVE_KEYS.sub(lambda m: f"{m.group(1)}=[REDACTED]", record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: ("[REDACTED]" if SENSITIVE_KEYS.search(str(k)) else v)
                    for k, v in record.args.items()
                }
        return True


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("edgecause")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        handler.addFilter(RedactingFilter())
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = configure_logging()
