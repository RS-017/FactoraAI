"""FastAPI application entry point with lifespan, CORS, and /api/v1 routes."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.exceptions import register_exception_handlers
from src.api.routes import (
    analysis,
    health,
    history,
    models,
    prediction,
    statistics,
    verification,
)
from src.database import DatabaseManager
from src.services import AnalysisService, PredictionService, VerificationService
from src.utils.logger import get_logger

load_dotenv(".env", override=False)
logger = get_logger("factora_ai.api.main")


def create_app(database_url: str | None = None) -> FastAPI:
    """Create and configure the FactoraAI FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db_manager = DatabaseManager(database_url=database_url)
        prediction_service = PredictionService(max_concurrent_gpu=1)
        verification_service = VerificationService(max_concurrent_verifications=2)
        analysis_service = AnalysisService(
            prediction_service=prediction_service,
            verification_service=verification_service,
            db_manager=db_manager,
        )

        app.state.db_manager = db_manager
        app.state.model_registry = prediction_service.registry
        app.state.prediction_service = prediction_service
        app.state.verification_service = verification_service
        app.state.analysis_service = analysis_service
        logger.info("FactoraAI FastAPI lifespan initialized (db_configured=%s)", db_manager.is_configured())
        try:
            yield
        finally:
            prediction_service.shutdown()
            db_manager.dispose()
            logger.info("FactoraAI FastAPI lifespan shutdown complete.")

    app = FastAPI(
        title="FactoraAI API",
        description=(
            "Intelligent Fake News Detection (BiLSTM, BERT, Hybrid BERT-BiLSTM) "
            "and Independent Evidence Verification Engine."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:5173")
    origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    prefix = "/api/v1"
    app.include_router(health.router, prefix=prefix)
    app.include_router(models.router, prefix=prefix)
    app.include_router(prediction.router, prefix=prefix)
    app.include_router(verification.router, prefix=prefix)
    app.include_router(analysis.router, prefix=prefix)
    app.include_router(history.router, prefix=prefix)
    app.include_router(statistics.router, prefix=prefix)

    return app


app = create_app()
