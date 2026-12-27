"""Initial FactoraAI relational schema matching database/schema.sql.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-27
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "analyses",
        sa.Column("analysis_id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("headline", sa.String(1000), nullable=False),
        sa.Column("article_text", sa.Text(), nullable=False),
        sa.Column("analysis_mode", sa.String(32), nullable=False),
        sa.Column("selected_model", sa.String(32), nullable=True),
        sa.Column("model_version", sa.String(32), nullable=True),
        sa.Column("execution_status", sa.String(32), nullable=False),
        sa.Column("failure_info", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("total_duration_ms", sa.Float(), nullable=True),
        sa.CheckConstraint("analysis_mode IN ('ml_only', 'verification_only', 'combined')", name="ck_analyses_mode"),
        sa.CheckConstraint("selected_model IS NULL OR selected_model IN ('bilstm', 'bert', 'hybrid')", name="ck_analyses_model"),
        sa.CheckConstraint("execution_status IN ('completed', 'partial', 'failed')", name="ck_analyses_status"),
    )
    op.create_index("ix_analyses_analysis_mode", "analyses", ["analysis_mode"])
    op.create_index("ix_analyses_selected_model", "analyses", ["selected_model"])
    op.create_index("ix_analyses_execution_status", "analyses", ["execution_status"])
    op.create_index("ix_analyses_created_at", "analyses", ["created_at"])
    op.create_index("ix_analyses_status_created", "analyses", ["execution_status", "created_at"])

    op.create_table(
        "ml_predictions",
        sa.Column("prediction_id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("analysis_id", sa.Uuid(as_uuid=False), sa.ForeignKey("analyses.analysis_id", ondelete="CASCADE"), unique=True, nullable=False),
        sa.Column("predicted_class_id", sa.Integer(), nullable=False),
        sa.Column("predicted_label", sa.String(16), nullable=False),
        sa.Column("fake_probability", sa.Float(), nullable=False),
        sa.Column("real_probability", sa.Float(), nullable=False),
        sa.Column("is_calibrated", sa.Boolean(), nullable=False),
        sa.Column("model_name", sa.String(32), nullable=False),
        sa.Column("model_version", sa.String(32), nullable=False),
        sa.Column("inference_duration_ms", sa.Float(), nullable=False),
        sa.Column("explainability_data", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=True),
        sa.CheckConstraint("predicted_class_id IN (0, 1)", name="ck_ml_pred_class"),
        sa.CheckConstraint("predicted_label IN ('FAKE', 'REAL')", name="ck_ml_pred_label"),
        sa.CheckConstraint("fake_probability >= 0.0 AND fake_probability <= 1.0", name="ck_ml_fake_prob"),
        sa.CheckConstraint("real_probability >= 0.0 AND real_probability <= 1.0", name="ck_ml_real_prob"),
    )
    op.create_index("ix_ml_predictions_analysis_id", "ml_predictions", ["analysis_id"])
    op.create_index("ix_ml_predictions_predicted_label", "ml_predictions", ["predicted_label"])

    op.create_table(
        "claims",
        sa.Column("id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("claim_id", sa.String(64), nullable=False),
        sa.Column("analysis_id", sa.Uuid(as_uuid=False), sa.ForeignKey("analyses.analysis_id", ondelete="CASCADE"), nullable=False),
        sa.Column("original_claim_text", sa.Text(), nullable=False),
        sa.Column("normalized_claim_text", sa.Text(), nullable=False),
        sa.Column("claim_verdict", sa.String(32), nullable=False),
        sa.Column("has_conflicting_evidence", sa.Boolean(), nullable=False),
        sa.Column("verification_explanation", sa.Text(), nullable=False),
        sa.CheckConstraint("claim_verdict IN ('SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT_EVIDENCE')", name="ck_claims_verdict"),
    )
    op.create_index("ix_claims_claim_id", "claims", ["claim_id"])
    op.create_index("ix_claims_analysis_id", "claims", ["analysis_id"])
    op.create_index("ix_claims_claim_verdict", "claims", ["claim_verdict"])

    op.create_table(
        "evidence",
        sa.Column("id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("evidence_id", sa.String(64), nullable=False),
        sa.Column("claim_record_id", sa.Uuid(as_uuid=False), sa.ForeignKey("claims.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source_title", sa.String(512), nullable=False),
        sa.Column("publisher", sa.String(256), nullable=False),
        sa.Column("original_url", sa.String(2048), nullable=False),
        sa.Column("publication_date", sa.String(64), nullable=True),
        sa.Column("retrieval_timestamp", sa.String(64), nullable=False),
        sa.Column("retrieved_passage", sa.Text(), nullable=False),
        sa.Column("retrieval_method", sa.String(64), nullable=False),
        sa.Column("relevance_score", sa.Float(), nullable=True),
        sa.Column("nli_relationship", sa.String(32), nullable=True),
        sa.Column("nli_scores", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=True),
        sa.Column("content_status", sa.String(128), nullable=False),
    )
    op.create_index("ix_evidence_evidence_id", "evidence", ["evidence_id"])
    op.create_index("ix_evidence_claim_record_id", "evidence", ["claim_record_id"])

    op.create_table(
        "verification_summaries",
        sa.Column("summary_id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("analysis_id", sa.Uuid(as_uuid=False), sa.ForeignKey("analyses.analysis_id", ondelete="CASCADE"), unique=True, nullable=False),
        sa.Column("supported_count", sa.Integer(), nullable=False),
        sa.Column("contradicted_count", sa.Integer(), nullable=False),
        sa.Column("insufficient_evidence_count", sa.Integer(), nullable=False),
        sa.Column("search_status", sa.String(64), nullable=False),
        sa.Column("gemini_status", sa.String(64), nullable=False),
        sa.Column("verification_limitations", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=False),
        sa.Column("processing_duration_ms", sa.Float(), nullable=False),
    )
    op.create_index("ix_verification_summaries_analysis_id", "verification_summaries", ["analysis_id"])

    op.create_table(
        "model_metadata",
        sa.Column("model_id", sa.String(32), primary_key=True),
        sa.Column("architecture", sa.String(128), nullable=False),
        sa.Column("model_version", sa.String(32), nullable=False),
        sa.Column("training_status", sa.String(64), nullable=False),
        sa.Column("checkpoint_available", sa.Boolean(), nullable=False),
        sa.Column("validation_metrics", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=True),
        sa.Column("test_metrics", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=True),
        sa.Column("calibration_metadata", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("model_metadata")
    op.drop_table("verification_summaries")
    op.drop_table("evidence")
    op.drop_table("claims")
    op.drop_table("ml_predictions")
    op.drop_table("analyses")
