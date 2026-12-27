"""Persisted application statistics endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import require_db_manager
from src.api.schemas import StatisticsResponse
from src.database import AnalysisRepository, DatabaseManager

router = APIRouter(tags=["Statistics"])


@router.get("/statistics", response_model=StatisticsResponse)
def get_statistics(db: DatabaseManager = Depends(require_db_manager)) -> StatisticsResponse:
    with db.session_scope() as session:
        repo = AnalysisRepository(session)
        stats = repo.get_statistics()
    return StatisticsResponse(**stats)
