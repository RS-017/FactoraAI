"""Pydantic v2 response schemas for FactoraAI REST API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    error: str
    detail: str
    status_code: int


class HealthResponse(BaseModel):
    status: str
    app_version: str
    database: dict[str, str]
    models: dict[str, str]
    search_provider: dict[str, Any]
    gemini: dict[str, Any]


class ReadyResponse(BaseModel):
    ready: bool
    ml_ready: bool
    database_status: str
    detail: str


class ModelInfoResponse(BaseModel):
    model_id: str
    display_name: str
    architecture: str
    parameter_count: Optional[int] = None
    training_status: str
    available: bool
    model_version: str
    validation_metrics: Optional[dict[str, Any]] = None
    test_metrics: Optional[dict[str, Any]] = None
    calibration: Optional[dict[str, Any]] = None
    device_compatibility: list[str]
    preprocessing_config: dict[str, Any]


class HistorySummaryItem(BaseModel):
    analysis_id: str
    headline: str
    analysis_mode: str
    selected_model: Optional[str] = None
    execution_status: str
    predicted_label: Optional[str] = None
    fake_probability: Optional[float] = None
    real_probability: Optional[float] = None
    supported_claims: Optional[int] = None
    contradicted_claims: Optional[int] = None
    insufficient_claims: Optional[int] = None
    created_at: str
    total_duration_ms: Optional[float] = None


class HistoryListResponse(BaseModel):
    items: list[HistorySummaryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class StatisticsResponse(BaseModel):
    total_analyses: int
    ml_prediction_counts: dict[str, int]
    model_usage_counts: dict[str, int]
    verification_verdict_counts: dict[str, int]
    average_processing_duration_ms: float
    recent_activity: list[dict[str, Any]]
    note: str = "Application usage counts only; distinct from experimental model evaluation metrics."
