"""FastAPI dependency injection providers."""

from __future__ import annotations

from fastapi import HTTPException, Request

from src.database import DatabaseManager
from src.models import ModelRegistry
from src.services import AnalysisService, PredictionService, VerificationService


def get_db_manager(request: Request) -> DatabaseManager:
    return request.app.state.db_manager


def get_model_registry(request: Request) -> ModelRegistry:
    return request.app.state.model_registry


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


def get_verification_service(request: Request) -> VerificationService:
    return request.app.state.verification_service


def get_analysis_service(request: Request) -> AnalysisService:
    return request.app.state.analysis_service


def require_db_manager(request: Request) -> DatabaseManager:
    db: DatabaseManager = request.app.state.db_manager
    if not db.is_configured():
        raise HTTPException(status_code=503, detail="PostgreSQL database is not configured.")
    return db
