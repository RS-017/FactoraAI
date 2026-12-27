"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from src.api.dependencies import get_db_manager, get_model_registry, get_verification_service
from src.api.schemas import HealthResponse, ReadyResponse
from src.database import DatabaseManager
from src.models import ModelRegistry
from src.services import VerificationService

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    db: DatabaseManager = Depends(get_db_manager),
    registry: ModelRegistry = Depends(get_model_registry),
    verification_svc: VerificationService = Depends(get_verification_service),
) -> HealthResponse:
    db_health = db.check_health()
    models_status = {
        entry.name: entry.training_status if entry.checkpoint_available else "unavailable"
        for entry in registry.list_models()
    }
    search_prov = verification_svc.pipeline.search_provider
    gemini_svc = verification_svc.pipeline.gemini_service
    return HealthResponse(
        status="ok",
        app_version="1.0.0",
        database=db_health,
        models=models_status,
        search_provider={
            "provider": search_prov.provider_name,
            "configured": search_prov.is_configured(),
        },
        gemini={
            "configured": gemini_svc.is_configured(),
            "model": gemini_svc.model_name or None,
        },
    )


@router.get("/ready", response_model=ReadyResponse)
def readiness_check(
    response: Response,
    db: DatabaseManager = Depends(get_db_manager),
    registry: ModelRegistry = Depends(get_model_registry),
) -> ReadyResponse:
    entries = registry.list_models()
    ml_ready = any(e.checkpoint_available for e in entries)
    db_health = db.check_health()
    db_status = db_health["status"]

    # Application is ready for ML inference if at least one model checkpoint is available.
    # Optional external verification or unconfigured DB does not block readiness unless DB is broken.
    ready = ml_ready
    if not ready:
        response.status_code = 503
        detail = "No trained ML model checkpoints are available."
    elif db_status == "unavailable":
        detail = "ML inference ready; PostgreSQL configured but currently unreachable."
    else:
        detail = "Application ready."

    return ReadyResponse(
        ready=ready,
        ml_ready=ml_ready,
        database_status=db_status,
        detail=detail,
    )
