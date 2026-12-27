"""Model registry and metadata endpoints."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import get_model_registry
from src.api.schemas import ModelInfoResponse
from src.models import SUPPORTED_MODELS, ModelRegistry

router = APIRouter(prefix="/models", tags=["Models"])

_DISPLAY_NAMES = {
    "bilstm": "Standalone BiLSTM",
    "bert": "Standalone BERT (bert-base-uncased)",
    "hybrid": "Hybrid BERT-BiLSTM",
}
_KNOWN_PARAM_COUNTS = {
    "bilstm": 4_499_970,
    "bert": 109_483_778,
    "hybrid": 110_402_306,
}


def _build_model_info(registry: ModelRegistry, model_id: str) -> ModelInfoResponse:
    entry = registry.get_entry(model_id)
    meta: dict[str, Any] = {}
    if entry.checkpoint_path is not None:
        meta_path = entry.checkpoint_path.parent / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return ModelInfoResponse(
        model_id=entry.name,
        display_name=_DISPLAY_NAMES.get(entry.name, entry.architecture),
        architecture=entry.architecture,
        parameter_count=_KNOWN_PARAM_COUNTS.get(entry.name),
        training_status=entry.training_status,
        available=entry.checkpoint_available,
        model_version=entry.version,
        validation_metrics=meta.get("validation_metrics"),
        test_metrics=meta.get("test_metrics"),
        calibration=meta.get("calibration"),
        device_compatibility=list(entry.device_compatibility),
        preprocessing_config=entry.preprocessing_config,
    )


@router.get("", response_model=list[ModelInfoResponse])
def list_models(registry: ModelRegistry = Depends(get_model_registry)) -> list[ModelInfoResponse]:
    return [_build_model_info(registry, m) for m in SUPPORTED_MODELS]


@router.get("/{model_id}", response_model=ModelInfoResponse)
def get_model(
    model_id: str,
    registry: ModelRegistry = Depends(get_model_registry),
) -> ModelInfoResponse:
    key = model_id.strip().lower()
    if key not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model {model_id!r}. Supported models: {list(SUPPORTED_MODELS)}.",
        )
    return _build_model_info(registry, key)
