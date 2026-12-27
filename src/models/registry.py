"""Central model registry exposing architecture metadata and checkpoint availability."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from src.models.bert import BERTClassifier, BERTConfig
from src.models.bilstm import BiLSTMClassifier, BiLSTMConfig
from src.models.hybrid_bert_bilstm import (
    HybridBERTBiLSTMClassifier,
    HybridBERTBiLSTMConfig,
)
from src.utils.paths import get_paths

SUPPORTED_MODELS = ("bilstm", "bert", "hybrid")


@dataclass(frozen=True)
class ModelRegistryEntry:
    """Status and metadata for a registered FactoraAI architecture."""

    name: str
    architecture: str
    version: str
    implementation_status: str
    training_status: str
    checkpoint_available: bool
    checkpoint_path: Optional[Path]
    preprocessing_config: dict[str, Any]
    device_compatibility: tuple[str, ...]


class ModelRegistry:
    """Registry managing BiLSTM, BERT, and Hybrid BERT-BiLSTM models and checkpoints."""

    def __init__(self, models_root: Optional[Path] = None) -> None:
        self.models_root = models_root or get_paths().model_dir

    def get_entry(self, model_name: str) -> ModelRegistryEntry:
        key = model_name.strip().lower()
        if key not in SUPPORTED_MODELS:
            raise KeyError(
                f"Unknown model {model_name!r}. Supported: {SUPPORTED_MODELS}"
            )

        model_dir = self.models_root / key
        ckpt_path = model_dir / "best_checkpoint.pt"
        meta_path = model_dir / "metadata.json"

        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        ckpt_available = ckpt_path.exists() and ckpt_path.stat().st_size > 0
        training_status = (
            meta.get("training_status", "trained") if ckpt_available else "untrained"
        )

        arch_names = {
            "bilstm": "Standalone BiLSTM",
            "bert": "Standalone BERT (bert-base-uncased)",
            "hybrid": "Jointly Trained Hybrid BERT-BiLSTM",
        }
        default_pp = {
            "bilstm": {"tokenizer": "bilstm_vocab", "max_seq_length": 512},
            "bert": {"tokenizer": "bert-base-uncased", "max_seq_length": 256},
            "hybrid": {"tokenizer": "bert-base-uncased", "max_seq_length": 256},
        }
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)

        return ModelRegistryEntry(
            name=key,
            architecture=arch_names[key],
            version=str(meta.get("model_version", "1.0.0")),
            implementation_status="implemented",
            training_status=training_status,
            checkpoint_available=ckpt_available,
            checkpoint_path=ckpt_path if ckpt_available else None,
            preprocessing_config=meta.get("preprocessing_config", default_pp[key]),
            device_compatibility=devices,
        )

    def list_models(self) -> list[ModelRegistryEntry]:
        return [self.get_entry(name) for name in SUPPORTED_MODELS]

    def build_model(
        self, model_name: str, model_config: Optional[dict[str, Any]] = None
    ) -> torch.nn.Module:
        key = model_name.strip().lower()
        cfg = model_config or {}
        if key == "bilstm":
            return BiLSTMClassifier(BiLSTMConfig(**cfg))
        if key == "bert":
            return BERTClassifier(BERTConfig(**cfg))
        if key == "hybrid":
            return HybridBERTBiLSTMClassifier(HybridBERTBiLSTMConfig(**cfg))
        raise KeyError(f"Unknown model {model_name!r}")
