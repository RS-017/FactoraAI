"""Centralized environment and YAML configuration loading with validation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml
from dotenv import load_dotenv

from src.utils.paths import ProjectPaths, get_paths, get_project_root

VALID_APP_ENVS = frozenset({"development", "staging", "production", "test"})
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
VALID_DEVICES = frozenset({"auto", "cpu", "cuda"})


class ConfigValidationError(ValueError):
    """Raised when required configuration or environment variables are missing or invalid."""


def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigValidationError(f"Invalid boolean value: {value!r}")


def _parse_int(value: Optional[str], default: int, name: str) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ConfigValidationError(f"Invalid integer for {name}: {value!r}") from exc


@dataclass(frozen=True)
class AppConfig:
    """Type-safe application configuration loaded from environment variables."""

    app_env: str
    debug: bool
    log_level: str
    random_seed: int
    device: str
    database_url: Optional[str]
    gemini_api_key: Optional[str]
    search_api_key: Optional[str]
    paths: ProjectPaths

    def to_safe_dict(self) -> dict[str, Any]:
        """Return configuration as a dictionary with sensitive values redacted."""
        return {
            "app_env": self.app_env,
            "debug": self.debug,
            "log_level": self.log_level,
            "random_seed": self.random_seed,
            "device": self.device,
            "database_url": "***REDACTED***" if self.database_url else None,
            "gemini_api_key": "***REDACTED***" if self.gemini_api_key else None,
            "search_api_key": "***REDACTED***" if self.search_api_key else None,
            "paths": {
                "root": str(self.paths.root),
                "data_dir": str(self.paths.data_dir),
                "artifact_dir": str(self.paths.artifact_dir),
                "model_dir": str(self.paths.model_dir),
                "log_dir": str(self.paths.log_dir),
                "output_dir": str(self.paths.output_dir),
            },
        }


def load_yaml_config(yaml_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and return its mapping."""
    path = Path(yaml_path)
    if not path.is_absolute():
        path = get_project_root() / path
    if not path.exists():
        raise FileNotFoundError(f"YAML configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigValidationError(f"Expected mapping in YAML file: {path}")
    return data


def load_config(
    env_file: Optional[str | Path] = None,
    override_env: bool = False,
    require_database: bool = False,
    required_vars: Optional[Sequence[str]] = None,
    root: Optional[Path] = None,
) -> AppConfig:
    """Load and validate FactoraAI configuration from ``.env`` and process environment."""
    repo_root = (root if root is not None else get_project_root()).resolve()
    dotenv_path = Path(env_file) if env_file is not None else (repo_root / ".env")
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=override_env)

    app_env = os.getenv("APP_ENV", "development").strip().lower()
    if app_env not in VALID_APP_ENVS:
        raise ConfigValidationError(
            f"APP_ENV must be one of {sorted(VALID_APP_ENVS)}, got {app_env!r}"
        )

    debug = _parse_bool(os.getenv("DEBUG"), default=(app_env == "development"))

    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    if log_level not in VALID_LOG_LEVELS:
        raise ConfigValidationError(
            f"LOG_LEVEL must be one of {sorted(VALID_LOG_LEVELS)}, got {log_level!r}"
        )

    random_seed = _parse_int(os.getenv("RANDOM_SEED"), default=42, name="RANDOM_SEED")
    if random_seed < 0:
        raise ConfigValidationError("RANDOM_SEED must be a non-negative integer.")

    device = os.getenv("DEVICE", "auto").strip().lower()
    if device not in VALID_DEVICES:
        raise ConfigValidationError(
            f"DEVICE must be one of {sorted(VALID_DEVICES)}, got {device!r}"
        )

    database_url = (os.getenv("DATABASE_URL") or "").strip() or None
    gemini_api_key = (os.getenv("GEMINI_API_KEY") or "").strip() or None
    search_api_key = (os.getenv("SEARCH_API_KEY") or "").strip() or None

    missing: list[str] = []
    if require_database and not database_url:
        missing.append("DATABASE_URL")
    if required_vars:
        for var_name in required_vars:
            if not (os.getenv(var_name) or "").strip():
                missing.append(var_name)

    if missing:
        raise ConfigValidationError(
            f"Missing required environment variable(s): {', '.join(sorted(set(missing)))}"
        )

    paths = get_paths(root=repo_root)

    return AppConfig(
        app_env=app_env,
        debug=debug,
        log_level=log_level,
        random_seed=random_seed,
        device=device,
        database_url=database_url,
        gemini_api_key=gemini_api_key,
        search_api_key=search_api_key,
        paths=paths,
    )
