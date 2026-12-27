"""Centralized project path resolution utilities (Windows-safe)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def get_project_root() -> Path:
    """Return the absolute path to the FactoraAI repository root."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path, root: Optional[Path] = None) -> Path:
    """Resolve a path relative to the repository root unless already absolute."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    base = root if root is not None else get_project_root()
    return (base / candidate).resolve()


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved filesystem paths used across FactoraAI."""

    root: Path
    data_dir: Path
    data_raw: Path
    data_interim: Path
    data_processed: Path
    data_external: Path
    artifact_dir: Path
    model_dir: Path
    checkpoint_dir: Path
    tokenizer_dir: Path
    report_dir: Path
    output_dir: Path
    log_dir: Path
    config_dir: Path

    def ensure_runtime_dirs(self) -> None:
        """Create mutable runtime directories (logs, outputs, artifacts) if missing."""
        for directory in (
            self.artifact_dir,
            self.model_dir,
            self.checkpoint_dir,
            self.tokenizer_dir,
            self.report_dir,
            self.output_dir,
            self.log_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_paths(
    root: Optional[Path] = None,
    data_dir: Optional[str | Path] = None,
    artifact_dir: Optional[str | Path] = None,
    model_dir: Optional[str | Path] = None,
    log_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
) -> ProjectPaths:
    """Build a resolved ``ProjectPaths`` object using optional overrides or env vars."""
    repo_root = (root if root is not None else get_project_root()).resolve()

    resolved_data = resolve_path(data_dir or os.getenv("DATA_DIR") or "data", repo_root)
    resolved_artifacts = resolve_path(
        artifact_dir or os.getenv("ARTIFACT_DIR") or "artifacts", repo_root
    )
    resolved_models = resolve_path(
        model_dir or os.getenv("MODEL_DIR") or (resolved_artifacts / "models"), repo_root
    )
    resolved_logs = resolve_path(log_dir or os.getenv("LOG_DIR") or "logs", repo_root)
    resolved_outputs = resolve_path(
        output_dir or os.getenv("OUTPUT_DIR") or (resolved_artifacts / "reports"),
        repo_root,
    )

    return ProjectPaths(
        root=repo_root,
        data_dir=resolved_data,
        data_raw=resolved_data / "raw",
        data_interim=resolved_data / "interim",
        data_processed=resolved_data / "processed",
        data_external=resolved_data / "external",
        artifact_dir=resolved_artifacts,
        model_dir=resolved_models,
        checkpoint_dir=resolved_artifacts / "checkpoints",
        tokenizer_dir=resolved_artifacts / "tokenizers",
        report_dir=resolved_artifacts / "reports",
        output_dir=resolved_outputs,
        log_dir=resolved_logs,
        config_dir=repo_root / "config",
    )
