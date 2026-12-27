"""Independent evidence verification endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from src.api.dependencies import get_analysis_service
from src.api.schemas import VerifyRequest
from src.services import AnalysisService

router = APIRouter(tags=["Verification"])


@router.post("/verify")
async def verify_news(
    payload: VerifyRequest,
    analysis_svc: AnalysisService = Depends(get_analysis_service),
) -> dict[str, Any]:
    return await analysis_svc.run_verification(
        headline=payload.headline,
        text=payload.text,
        max_claims=payload.max_claims,
    )
