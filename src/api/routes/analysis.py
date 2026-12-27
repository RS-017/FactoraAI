"""Combined ML classification + evidence verification endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from src.api.dependencies import get_analysis_service
from src.api.schemas import AnalyzeRequest
from src.services import AnalysisService

router = APIRouter(tags=["Analysis"])


@router.post("/analyze")
async def analyze_news(
    payload: AnalyzeRequest,
    analysis_svc: AnalysisService = Depends(get_analysis_service),
) -> dict[str, Any]:
    return await analysis_svc.run_combined_analysis(
        headline=payload.headline,
        text=payload.text,
        model=payload.model,
        include_verification=payload.include_verification,
        include_explanation=payload.include_explanation,
        max_claims=payload.max_claims,
    )
