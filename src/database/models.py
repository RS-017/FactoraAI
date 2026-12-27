"""Relational SQLAlchemy 2.x models aligned with database/schema.sql and Alembic."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JSONVariant = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    """Base class for all FactoraAI ORM models."""


class AnalysisRecord(Base):
    """Top-level news analysis request and execution metadata."""

    __tablename__ = "analyses"
    __table_args__ = (
        CheckConstraint(
            "analysis_mode IN ('ml_only', 'verification_only', 'combined')",
            name="ck_analyses_mode",
        ),
        CheckConstraint(
            "selected_model IS NULL OR selected_model IN ('bilstm', 'bert', 'hybrid')",
            name="ck_analyses_model",
        ),
        CheckConstraint(
            "execution_status IN ('completed', 'partial', 'failed')",
            name="ck_analyses_status",
        ),
        Index("ix_analyses_status_created", "execution_status", "created_at"),
    )

    analysis_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=_uuid_str)
    headline: Mapped[str] = mapped_column(String(1000), nullable=False)
    article_text: Mapped[str] = mapped_column(Text, nullable=False)
    analysis_mode: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    selected_model: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    model_version: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    execution_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    failure_info: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    total_duration_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    ml_prediction: Mapped[Optional["MLPredictionRecord"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan", uselist=False
    )
    claims: Mapped[list["ExtractedClaimRecord"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )
    verification_summary: Mapped[Optional["VerificationSummaryRecord"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan", uselist=False
    )


class MLPredictionRecord(Base):
    """ML classifier output linked to an analysis (0 = FAKE, 1 = REAL)."""

    __tablename__ = "ml_predictions"
    __table_args__ = (
        CheckConstraint("predicted_class_id IN (0, 1)", name="ck_ml_pred_class"),
        CheckConstraint("predicted_label IN ('FAKE', 'REAL')", name="ck_ml_pred_label"),
        CheckConstraint(
            "fake_probability >= 0.0 AND fake_probability <= 1.0", name="ck_ml_fake_prob"
        ),
        CheckConstraint(
            "real_probability >= 0.0 AND real_probability <= 1.0", name="ck_ml_real_prob"
        ),
    )

    prediction_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=_uuid_str)
    analysis_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("analyses.analysis_id", ondelete="CASCADE"), unique=True, index=True
    )
    predicted_class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    fake_probability: Mapped[float] = mapped_column(Float, nullable=False)
    real_probability: Mapped[float] = mapped_column(Float, nullable=False)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    model_name: Mapped[str] = mapped_column(String(32), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    inference_duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    explainability_data: Mapped[Optional[dict]] = mapped_column(JSONVariant, nullable=True)

    analysis: Mapped["AnalysisRecord"] = relationship(back_populates="ml_prediction")


class ExtractedClaimRecord(Base):
    """Factual claim extracted during evidence verification."""

    __tablename__ = "claims"
    __table_args__ = (
        CheckConstraint(
            "claim_verdict IN ('SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT_EVIDENCE')",
            name="ck_claims_verdict",
        ),
    )

    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=_uuid_str)
    claim_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    analysis_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("analyses.analysis_id", ondelete="CASCADE"), index=True
    )
    original_claim_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_claim_text: Mapped[str] = mapped_column(Text, nullable=False)
    claim_verdict: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    has_conflicting_evidence: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    verification_explanation: Mapped[str] = mapped_column(Text, nullable=False)

    analysis: Mapped["AnalysisRecord"] = relationship(back_populates="claims")
    evidence_items: Mapped[list["EvidenceRecord"]] = relationship(
        back_populates="claim", cascade="all, delete-orphan"
    )


class EvidenceRecord(Base):
    """Retrieved external evidence and NLI assessment linked to a claim."""

    __tablename__ = "evidence"

    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=_uuid_str)
    evidence_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    claim_record_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("claims.id", ondelete="CASCADE"), index=True
    )
    source_title: Mapped[str] = mapped_column(String(512), nullable=False)
    publisher: Mapped[str] = mapped_column(String(256), nullable=False)
    original_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    publication_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    retrieval_timestamp: Mapped[str] = mapped_column(String(64), nullable=False)
    retrieved_passage: Mapped[str] = mapped_column(Text, nullable=False)
    retrieval_method: Mapped[str] = mapped_column(String(64), nullable=False)
    relevance_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    nli_relationship: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    nli_scores: Mapped[Optional[dict]] = mapped_column(JSONVariant, nullable=True)
    content_status: Mapped[str] = mapped_column(String(128), nullable=False)

    claim: Mapped["ExtractedClaimRecord"] = relationship(back_populates="evidence_items")


class VerificationSummaryRecord(Base):
    """Article-level verification summary metrics and provider statuses."""

    __tablename__ = "verification_summaries"

    summary_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=_uuid_str)
    analysis_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("analyses.analysis_id", ondelete="CASCADE"), unique=True, index=True
    )
    supported_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    contradicted_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    insufficient_evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    search_status: Mapped[str] = mapped_column(String(64), nullable=False)
    gemini_status: Mapped[str] = mapped_column(String(64), nullable=False)
    verification_limitations: Mapped[list] = mapped_column(JSONVariant, nullable=False, default=list)
    processing_duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    analysis: Mapped["AnalysisRecord"] = relationship(back_populates="verification_summary")


class ModelMetadataRecord(Base):
    """Optional persisted snapshot of FactoraAI ML model registry metadata."""

    __tablename__ = "model_metadata"

    model_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    architecture: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    training_status: Mapped[str] = mapped_column(String(64), nullable=False)
    checkpoint_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    validation_metrics: Mapped[Optional[dict]] = mapped_column(JSONVariant, nullable=True)
    test_metrics: Mapped[Optional[dict]] = mapped_column(JSONVariant, nullable=True)
    calibration_metadata: Mapped[Optional[dict]] = mapped_column(JSONVariant, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
