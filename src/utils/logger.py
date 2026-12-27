"""Centralized logging configuration with secret redaction."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_SECRET_PATTERNS = (
    re.compile(r"(postgresql(?:\+\w+)?://[^:\s]+:)([^@\s]+)(@)", re.IGNORECASE),
    re.compile(r"((?:GEMINI_API_KEY|SEARCH_API_KEY|API_KEY|SECRET|PASSWORD|TOKEN)\s*[:=]\s*)(\S+)", re.IGNORECASE),
    re.compile(r"(Bearer\s+)([A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE),
)


class SecretMaskingFilter(logging.Filter):
    """Mask credentials, connection passwords, and API keys before emitting logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        masked = message
        for pattern in _SECRET_PATTERNS:
            if pattern.groups == 3:
                masked = pattern.sub(r"\1***REDACTED***\3", masked)
            else:
                masked = pattern.sub(r"\1***REDACTED***", masked)
        if masked != message:
            record.msg = masked
            record.args = ()
        return True


def _resolve_level(level: str | int) -> int:
    if isinstance(level, int):
        return level
    numeric = logging.getLevelName(level.strip().upper())
    if isinstance(numeric, int):
        return numeric
    raise ValueError(f"Invalid log level: {level!r}")


def get_logger(
    name: str = "factora_ai",
    level: str | int = "INFO",
    log_file: Optional[str | Path] = None,
    console: bool = True,
) -> logging.Logger:
    """Configure and return a logger with consistent formatting and secret masking."""
    logger = logging.getLogger(name)
    resolved_level = _resolve_level(level)
    logger.setLevel(resolved_level)
    logger.propagate = False

    # Reset handlers cleanly if re-initialized for the same logger name
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        existing.close()

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)
    mask_filter = SecretMaskingFilter()

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(resolved_level)
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(mask_filter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(mask_filter)
        logger.addHandler(file_handler)

    return logger
