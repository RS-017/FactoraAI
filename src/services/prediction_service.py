"""Async-safe ML prediction service with bounded GPU concurrency and optional Captum XAI."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import torch

from src.data.preprocessing import tokenize_bilstm
from src.explainability import explain_with_integrated_gradients
from src.inference import ModelUnavailableError, NewsPredictor
from src.models import ModelRegistry


class PredictionService:
    """Wraps ``NewsPredictor`` with an asyncio semaphore and thread offloading."""

    def __init__(
        self,
        predictor: Optional[NewsPredictor] = None,
        max_concurrent_gpu: int = 1,
    ) -> None:
        self.predictor = predictor or NewsPredictor()
        self.registry: ModelRegistry = self.predictor.registry
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent_gpu))

    def _predict_sync(
        self,
        headline: str,
        article_text: str,
        model_name: str,
        include_explanation: bool,
    ) -> dict[str, Any]:
        result = self.predictor.predict(headline, article_text, model_name=model_name)
        payload = result.to_dict()
        explanation_tokens: Optional[list[dict[str, Any]]] = None

        if include_explanation and self.predictor._active_model is not None:
            canonical = self.predictor.prepare_canonical_input(headline, article_text)
            if model_name == "bilstm":
                vocab = self.predictor._get_bilstm_vocab()
                max_len = int(
                    self.predictor._active_meta.get("model_config", {}).get("max_seq_length", 512)
                )
                ids, seq_len = vocab.encode(canonical, max_seq_length=min(max_len, 128))
                tokens = tokenize_bilstm(canonical)[: min(max_len, 128)]
                input_ids = torch.tensor([ids], dtype=torch.long, device=self.predictor.device)
                lengths = torch.tensor([seq_len], dtype=torch.long, device=self.predictor.device)
                explanation_tokens = explain_with_integrated_gradients(
                    self.predictor._active_model,
                    input_ids=input_ids,
                    tokens=tokens,
                    target_class=result.predicted_class_id,
                    lengths=lengths,
                    n_steps=10,
                    top_k=12,
                )
            else:
                tok = self.predictor._get_bert_tokenizer()
                max_len = int(
                    self.predictor._active_meta.get("model_config", {}).get("max_seq_length", 256)
                )
                enc = tok(
                    [canonical],
                    truncation=True,
                    max_length=min(max_len, 128),
                    padding=True,
                    return_attention_mask=True,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.predictor.device)
                attention_mask = enc["attention_mask"].to(self.predictor.device)
                tokens = tok.convert_ids_to_tokens(input_ids[0].tolist())
                explanation_tokens = explain_with_integrated_gradients(
                    self.predictor._active_model,
                    input_ids=input_ids,
                    tokens=tokens,
                    target_class=result.predicted_class_id,
                    attention_mask=attention_mask,
                    n_steps=10,
                    top_k=12,
                )

        return {"prediction": payload, "explanation_tokens": explanation_tokens}

    async def predict(
        self,
        headline: str,
        article_text: str,
        model_name: str,
        include_explanation: bool = False,
    ) -> dict[str, Any]:
        async with self._semaphore:
            return await asyncio.to_thread(
                self._predict_sync, headline, article_text, model_name, include_explanation
            )

    def shutdown(self) -> None:
        self.predictor._unload_active()
