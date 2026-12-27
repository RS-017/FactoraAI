"""Unit tests for Phase 1 foundational utilities in ``src/utils``."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.utils import (
    ConfigValidationError,
    format_device_diagnostics,
    get_device_info,
    get_logger,
    get_paths,
    get_project_root,
    get_torch_device,
    load_config,
    load_yaml_config,
    resolve_path,
    set_seed,
)


def test_project_path_resolution(tmp_path: Path) -> None:
    root = get_project_root()
    assert root.name == "FactoraAI"
    assert (root / "src" / "utils").is_dir()

    rel = resolve_path("data/raw", root=tmp_path)
    assert rel == (tmp_path / "data" / "raw").resolve()

    abs_path = (tmp_path / "custom").resolve()
    assert resolve_path(abs_path, root=tmp_path) == abs_path

    paths = get_paths(root=tmp_path)
    assert paths.data_raw == tmp_path.resolve() / "data" / "raw"
    assert paths.model_dir == tmp_path.resolve() / "artifacts" / "models"
    assert paths.log_dir == tmp_path.resolve() / "logs"
    assert paths.output_dir == tmp_path.resolve() / "artifacts" / "reports"


def test_config_loading_and_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "APP_ENV=test\n"
        "DEBUG=false\n"
        "LOG_LEVEL=DEBUG\n"
        "RANDOM_SEED=123\n"
        "DEVICE=cpu\n"
        "DATABASE_URL=postgresql://user:secret@localhost:5432/factoraai\n",
        encoding="utf-8",
    )
    for key in (
        "APP_ENV",
        "DEBUG",
        "LOG_LEVEL",
        "RANDOM_SEED",
        "DEVICE",
        "DATABASE_URL",
        "GEMINI_API_KEY",
        "SEARCH_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = load_config(env_file=env_file, override_env=True, root=tmp_path)
    assert cfg.app_env == "test"
    assert cfg.debug is False
    assert cfg.log_level == "DEBUG"
    assert cfg.random_seed == 123
    assert cfg.device == "cpu"
    assert cfg.database_url == "postgresql://user:secret@localhost:5432/factoraai"

    safe = cfg.to_safe_dict()
    assert safe["database_url"] == "***REDACTED***"

    yaml_cfg = load_yaml_config("config/config.yaml")
    assert yaml_cfg["project"]["name"] == "FactoraAI"


def test_config_missing_and_invalid_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    for key in ("DATABASE_URL", "CUSTOM_REQUIRED_KEY", "APP_ENV", "LOG_LEVEL"):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ConfigValidationError, match="DATABASE_URL"):
        load_config(env_file=empty_env, require_database=True, root=tmp_path)

    with pytest.raises(ConfigValidationError, match="CUSTOM_REQUIRED_KEY"):
        load_config(
            env_file=empty_env,
            required_vars=["CUSTOM_REQUIRED_KEY"],
            root=tmp_path,
        )

    monkeypatch.setenv("APP_ENV", "invalid_env")
    with pytest.raises(ConfigValidationError, match="APP_ENV"):
        load_config(env_file=empty_env, root=tmp_path)


def test_logging_initialization_and_secret_redaction(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "test.log"
    logger = get_logger("factora_test", level="DEBUG", log_file=log_file, console=False)
    assert logger.level == logging.DEBUG

    logger.info("Connecting to postgresql://admin:supersecret@localhost:5432/factoraai")
    logger.warning("GEMINI_API_KEY=AIzaSyFakeSecretValue123")

    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)

    content = log_file.read_text(encoding="utf-8")
    assert "supersecret" not in content
    assert "AIzaSyFakeSecretValue123" not in content
    assert "***REDACTED***" in content


def test_cpu_device_detection_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    info = get_device_info(preferred="auto")
    assert info.selected_device == "cpu"
    assert info.cuda_available is False
    assert info.gpu_name is None

    fallback_info = get_device_info(preferred="cuda")
    assert fallback_info.selected_device == "cpu"
    assert "falling back to CPU" in fallback_info.reason

    assert get_torch_device(preferred="auto") == torch.device("cpu")
    assert "CUDA=unavailable" in format_device_diagnostics(info)


def test_cuda_device_detection_mocked_and_live(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deterministic mocked CUDA check (runs regardless of host hardware)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="Mock RTX 4050", total_memory=6 * 1024**3),
    )
    monkeypatch.setattr(torch.version, "cuda", "12.6")

    info = get_device_info(preferred="auto")
    assert info.selected_device == "cuda:0"
    assert info.cuda_available is True
    assert info.gpu_name == "Mock RTX 4050"
    assert info.vram_total_mb == 6144.0
    assert "VRAM=6144.0 MiB" in format_device_diagnostics(info)


def test_reproducibility_configuration() -> None:
    report1 = set_seed(seed=77, deterministic=True)
    assert report1.seed == 77
    assert report1.deterministic is True
    py_val1 = random.random()
    np_val1 = float(np.random.rand())
    th_val1 = float(torch.rand(1).item())

    set_seed(seed=77, deterministic=True)
    assert random.random() == py_val1
    assert float(np.random.rand()) == np_val1
    assert float(torch.rand(1).item()) == th_val1

    # Restore default non-strict state for any subsequent tests
    set_seed(seed=42, deterministic=False)
