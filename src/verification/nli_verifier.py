"""Natural Language Inference (NLI) verifier comparing evidence (premise) vs claim (hypothesis)."""

from __future__ import annotations

import os
from typing import Any, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils.logger import get_logger
from src.verification.schemas import NLIAssessment, NLILabel

logger = get_logger("factora_ai.verification.nli")

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"


def resolve_nli_label_map(id2label: dict[int | str, str]) -> dict[int, NLILabel]:
    """Normalize model ``id2label`` dynamically without hardcoding numerical IDs."""
    resolved: dict[int, NLILabel] = {}
    for raw_idx, raw_name in id2label.items():
        idx = int(raw_idx)
        name = str(raw_name).strip().lower()
        if "entail" in name:
            resolved[idx] = "entailment"
        elif "contradict" in name:
            resolved[idx] = "contradiction"
        elif "neutral" in name:
            resolved[idx] = "neutral"
        else:
            raise ValueError(f"Unrecognized NLI label {raw_name!r} at index {idx}")
    if set(resolved.values()) != {"entailment", "contradiction", "neutral"}:
        raise ValueError(f"Incomplete NLI label set in id2label: {resolved}")
    return resolved


class NLIVerifier:
    """Lazy-loading NLI verifier executing on CPU by default to preserve GPU VRAM."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        device: Optional[str] = None,
        entailment_threshold: float = 0.60,
        contradiction_threshold: float = 0.60,
    ) -> None:
        self.model_id = (
            model_id
            if model_id is not None
            else (os.getenv("NLI_MODEL") or DEFAULT_NLI_MODEL).strip()
        )
        self.device = torch.device(
            device or (os.getenv("VERIFICATION_DEVICE") or "cpu").strip().lower()
        )
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self._tokenizer: Any = None
        self._model: Any = None
        self._label_map: Optional[dict[int, NLILabel]] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading NLI model %s on %s", self.model_id, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        self._model.to(self.device)
        self._model.eval()
        self._label_map = resolve_nli_label_map(self._model.config.id2label)

    @torch.no_grad()
    def assess(
        self,
        evidence_id: str,
        claim_id: str,
        premise_passage: str,
        hypothesis_claim: str,
    ) -> NLIAssessment:
        """Evaluate whether ``premise_passage`` entails, contradicts, or is neutral to ``hypothesis_claim``."""
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None and self._label_map is not None

        encoded = self._tokenizer(
            premise_passage,
            hypothesis_claim,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        logits = self._model(**encoded).logits[0]
        probs = F.softmax(logits, dim=-1).cpu().tolist()

        scores: dict[str, float] = {}
        for idx, label_name in self._label_map.items():
            scores[label_name] = round(float(probs[idx]), 4)

        relationship: NLILabel = "neutral"
        if scores["entailment"] >= self.entailment_threshold and scores["entailment"] >= scores["contradiction"]:
            relationship = "entailment"
        elif scores["contradiction"] >= self.contradiction_threshold and scores["contradiction"] > scores["entailment"]:
            relationship = "contradiction"

        return NLIAssessment(
            evidence_id=evidence_id,
            claim_id=claim_id,
            relationship=relationship,
            scores=scores,
            model_id=self.model_id,
            passage=premise_passage,
        )
