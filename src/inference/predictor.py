"""Reusable lazy-loading inference interface for BiLSTM, BERT, and Hybrid models."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.data.preprocessing import (
    BiLSTMVocabulary,
    TextCleaningConfig,
    build_canonical_text,
    clean_text,
)
from src.models import (
    BERTClassifier,
    BERTConfig,
    BiLSTMClassifier,
    BiLSTMConfig,
    HybridBERTBiLSTMClassifier,
    HybridBERTBiLSTMConfig,
    ModelRegistry,
)
from src.utils.device import get_torch_device
from src.utils.paths import get_paths


class ModelUnavailableError(RuntimeError):
    """Raised when the requested model has no valid trained checkpoint."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference output."""

    predicted_label: str
    predicted_class_id: int
    probability_fake: float
    probability_real: float
    confidence: float
    is_calibrated: bool
    probability_type: str
    model_name: str
    model_version: str
    inference_duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NewsPredictor:
    """Lazy-loading predictor executing only the requested model."""

    def __init__(
        self,
        models_root: Optional[Path] = None,
        preprocessing_root: Optional[Path] = None,
        device_preference: str = "auto",
    ) -> None:
        paths = get_paths()
        self.models_root = models_root or paths.model_dir
        self.preprocessing_root = preprocessing_root or (paths.artifact_dir / "preprocessing")
        self.device = get_torch_device(device_preference)
        self.registry = ModelRegistry(models_root=self.models_root)
        self._active_model_name: Optional[str] = None
        self._active_model: Optional[torch.nn.Module] = None
        self._active_meta: dict[str, Any] = {}
        self._bilstm_vocab: Optional[BiLSTMVocabulary] = None
        self._bert_tokenizer: Any = None
        self._cleaning_cfg = TextCleaningConfig(strip_publisher_datelines=True)

    def _unload_active(self) -> None:
        if self._active_model is not None:
            del self._active_model
            self._active_model = None
            self._active_model_name = None
            self._active_meta = {}
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def _load_model(self, model_name: str) -> None:
        key = model_name.strip().lower()
        if self._active_model_name == key and self._active_model is not None:
            return

        entry = self.registry.get_entry(key)
        if not entry.checkpoint_available or entry.checkpoint_path is None:
            raise ModelUnavailableError(
                f"Model {key!r} has no valid trained checkpoint at {self.models_root / key}."
            )

        self._unload_active()
        ckpt = torch.load(entry.checkpoint_path, map_location=self.device, weights_only=False)
        model_cfg = ckpt.get("model_config", {})

        if key == "bilstm":
            model: torch.nn.Module = BiLSTMClassifier(BiLSTMConfig(**model_cfg))
        elif key == "bert":
            model = BERTClassifier(BERTConfig(**model_cfg))
        elif key == "hybrid":
            model = HybridBERTBiLSTMClassifier(HybridBERTBiLSTMConfig(**model_cfg))
        else:
            raise KeyError(f"Unsupported model {key!r}")

        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device)
        model.eval()

        meta_path = entry.checkpoint_path.parent / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        self._active_model = model
        self._active_model_name = key
        self._active_meta = meta

    def _get_bilstm_vocab(self) -> BiLSTMVocabulary:
        if self._bilstm_vocab is None:
            vocab_path = self.preprocessing_root / "bilstm_vocab.json"
            self._bilstm_vocab = BiLSTMVocabulary.load(vocab_path)
        return self._bilstm_vocab

    def _get_bert_tokenizer(self) -> Any:
        if self._bert_tokenizer is None:
            tok_dir = self.preprocessing_root / "tokenizer"
            self._bert_tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        return self._bert_tokenizer

    def prepare_canonical_input(self, headline: str, article_text: str) -> str:
        """Apply the exact training cleaning and canonical text construction."""
        cleaned_body, _ = clean_text(article_text, self._cleaning_cfg, is_headline=False)
        cleaned_title, _ = clean_text(headline, self._cleaning_cfg, is_headline=True)
        canonical = build_canonical_text(cleaned_title, cleaned_body)
        if not canonical:
            raise ValueError("Both headline and article_text are empty after cleaning.")
        return canonical

    @torch.no_grad()
    def predict(
        self,
        headline: str,
        article_text: str,
        model_name: str = "bilstm",
    ) -> PredictionResult:
        """Run inference for a single news item using the selected model."""
        key = model_name.strip().lower()
        self._load_model(key)
        assert self._active_model is not None

        canonical = self.prepare_canonical_input(headline, article_text)
        t0 = time.perf_counter()

        if key == "bilstm":
            vocab = self._get_bilstm_vocab()
            max_len = int(self._active_meta.get("model_config", {}).get("max_seq_length", 512))
            ids, seq_len = vocab.encode(canonical, max_seq_length=max_len)
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            lengths = torch.tensor([seq_len], dtype=torch.long, device=self.device)
            logits = self._active_model(input_ids=input_ids, lengths=lengths)
        else:
            tokenizer = self._get_bert_tokenizer()
            max_len = int(self._active_meta.get("model_config", {}).get("max_seq_length", 256))
            enc = tokenizer(
                [canonical],
                truncation=True,
                max_length=max_len,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            logits = self._active_model(input_ids=input_ids, attention_mask=attention_mask)

        calibration = self._active_meta.get("calibration")
        if calibration and "temperature" in calibration:
            temp = float(calibration["temperature"])
            scaled_logits = logits / max(0.05, temp)
            probs = F.softmax(scaled_logits, dim=-1)[0]
            is_calibrated = True
            prob_type = "calibrated_temperature_scaling"
        else:
            probs = F.softmax(logits, dim=-1)[0]
            is_calibrated = False
            prob_type = "uncalibrated_softmax"

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        p_fake = float(probs[0].item())
        p_real = float(probs[1].item())
        pred_id = 0 if p_fake >= p_real else 1
        pred_label = "FAKE" if pred_id == 0 else "REAL"

        return PredictionResult(
            predicted_label=pred_label,
            predicted_class_id=pred_id,
            probability_fake=round(p_fake, 4),
            probability_real=round(p_real, 4),
            confidence=round(max(p_fake, p_real), 4),
            is_calibrated=is_calibrated,
            probability_type=prob_type,
            model_name=key,
            model_version=str(self._active_meta.get("model_version", "1.0.0")),
            inference_duration_ms=duration_ms,
        )
