"""Layer Integrated Gradients token-level attribution using Captum."""

from __future__ import annotations

from typing import Any

import torch
from captum.attr import LayerIntegratedGradients

_SPECIAL_TOKENS = frozenset({"<PAD>", "[PAD]", "[CLS]", "[SEP]"})


def explain_with_integrated_gradients(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    tokens: list[str],
    target_class: int,
    attention_mask: torch.Tensor | None = None,
    lengths: torch.Tensor | None = None,
    n_steps: int = 20,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """Compute token-level Layer Integrated Gradients attributions, excluding special/pad tokens.

    Note: Attributions reflect model token importance, not factual claim verification.
    """
    model.eval()

    if hasattr(model, "embedding"):
        embedding_layer = model.embedding
    elif hasattr(model, "encoder") and hasattr(model.encoder, "embeddings"):
        embedding_layer = model.encoder.embeddings
    else:
        raise ValueError("Model does not expose a supported embedding layer for LayerIntegratedGradients.")

    def _forward_func(ids: torch.Tensor) -> torch.Tensor:
        if attention_mask is not None:
            mask = attention_mask.expand(ids.size(0), -1)
            if lengths is not None:
                return model(input_ids=ids, attention_mask=mask, lengths=lengths.expand(ids.size(0)))
            return model(input_ids=ids, attention_mask=mask)
        if lengths is not None:
            return model(input_ids=ids, lengths=lengths.expand(ids.size(0)))
        return model(input_ids=ids)

    lig = LayerIntegratedGradients(_forward_func, embedding_layer)
    baseline_ids = torch.zeros_like(input_ids)

    attributions = lig.attribute(
        inputs=input_ids,
        baselines=baseline_ids,
        target=target_class,
        n_steps=n_steps,
    )
    token_scores = attributions.sum(dim=-1).squeeze(0).detach().cpu().tolist()

    results: list[dict[str, Any]] = []
    for idx, (tok, score) in enumerate(zip(tokens, token_scores)):
        if tok in _SPECIAL_TOKENS:
            continue
        results.append(
            {
                "position": idx,
                "token": tok,
                "attribution": round(float(score), 6),
                "direction": "supports_target" if score >= 0 else "opposes_target",
            }
        )

    results.sort(key=lambda item: abs(item["attribution"]), reverse=True)
    return results[:top_k]
