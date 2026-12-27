"""ML prediction endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from src.api.dependencies import get_analysis_service
from src.api.schemas import PredictRequest
from src.services import AnalysisService

router = APIRouter(tags=["Prediction"])


@router.post("/predict")
async def predict_news(
    payload: PredictRequest,
    analysis_svc: AnalysisService = Depends(get_analysis_service),
) -> dict[str, Any]:
    return await analysis_svc.run_prediction(
        headline=payload.headline,
        text=payload.text,
        model=payload.model,
        include_explanation=payload.include_explanation,
    )
