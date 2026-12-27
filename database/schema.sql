-- FactoraAI PostgreSQL Database Schema
-- Authoritative versioning is managed by Alembic (alembic/versions/0001_initial_schema.py).
-- Use EITHER this script on a fresh database OR `alembic upgrade head` (not both blindly).
-- After manual initialization, stamp Alembic with:
--   .\.venv\Scripts\python.exe -m alembic stamp 0001_initial_schema

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Top-level analysis requests and execution metadata
CREATE TABLE IF NOT EXISTS analyses (
    analysis_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    headline VARCHAR(1000) NOT NULL,
    article_text TEXT NOT NULL,
    analysis_mode VARCHAR(32) NOT NULL CHECK (analysis_mode IN ('ml_only', 'verification_only', 'combined')),
    selected_model VARCHAR(32) NULL CHECK (selected_model IS NULL OR selected_model IN ('bilstm', 'bert', 'hybrid')),
    model_version VARCHAR(32) NULL,
    execution_status VARCHAR(32) NOT NULL CHECK (execution_status IN ('completed', 'partial', 'failed')),
    failure_info TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ NULL,
    total_duration_ms DOUBLE PRECISION NULL CHECK (total_duration_ms IS NULL OR total_duration_ms >= 0.0)
);

CREATE INDEX IF NOT EXISTS ix_analyses_analysis_mode ON analyses (analysis_mode);
CREATE INDEX IF NOT EXISTS ix_analyses_selected_model ON analyses (selected_model);
CREATE INDEX IF NOT EXISTS ix_analyses_execution_status ON analyses (execution_status);
CREATE INDEX IF NOT EXISTS ix_analyses_created_at ON analyses (created_at);
CREATE INDEX IF NOT EXISTS ix_analyses_status_created ON analyses (execution_status, created_at);

COMMENT ON TABLE analyses IS 'Top-level user-submitted news analysis requests and execution metadata.';
COMMENT ON COLUMN analyses.analysis_id IS 'Primary UUID identifier for an analysis request.';
COMMENT ON COLUMN analyses.execution_status IS 'Outcome status: completed, partial, or failed.';

-- 2. ML classification predictions (0 = FAKE, 1 = REAL)
CREATE TABLE IF NOT EXISTS ml_predictions (
    prediction_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_id UUID NOT NULL UNIQUE REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    predicted_class_id INTEGER NOT NULL CHECK (predicted_class_id IN (0, 1)),
    predicted_label VARCHAR(16) NOT NULL CHECK (predicted_label IN ('FAKE', 'REAL')),
    fake_probability DOUBLE PRECISION NOT NULL CHECK (fake_probability >= 0.0 AND fake_probability <= 1.0),
    real_probability DOUBLE PRECISION NOT NULL CHECK (real_probability >= 0.0 AND real_probability <= 1.0),
    is_calibrated BOOLEAN NOT NULL DEFAULT FALSE,
    model_name VARCHAR(32) NOT NULL CHECK (model_name IN ('bilstm', 'bert', 'hybrid')),
    model_version VARCHAR(32) NOT NULL,
    inference_duration_ms DOUBLE PRECISION NOT NULL CHECK (inference_duration_ms >= 0.0),
    explainability_data JSONB NULL
);

CREATE INDEX IF NOT EXISTS ix_ml_predictions_analysis_id ON ml_predictions (analysis_id);
CREATE INDEX IF NOT EXISTS ix_ml_predictions_predicted_label ON ml_predictions (predicted_label);

COMMENT ON TABLE ml_predictions IS 'ML classifier predictions linked 1-to-1 with an analysis (0 = FAKE, 1 = REAL).';
COMMENT ON COLUMN ml_predictions.explainability_data IS 'Optional token-level attribution payload (Captum Integrated Gradients).';

-- 3. Extracted factual claims for evidence verification
CREATE TABLE IF NOT EXISTS claims (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    claim_id VARCHAR(64) NOT NULL,
    analysis_id UUID NOT NULL REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    original_claim_text TEXT NOT NULL,
    normalized_claim_text TEXT NOT NULL,
    claim_verdict VARCHAR(32) NOT NULL CHECK (claim_verdict IN ('SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT_EVIDENCE')),
    has_conflicting_evidence BOOLEAN NOT NULL DEFAULT FALSE,
    verification_explanation TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_claims_claim_id ON claims (claim_id);
CREATE INDEX IF NOT EXISTS ix_claims_analysis_id ON claims (analysis_id);
CREATE INDEX IF NOT EXISTS ix_claims_claim_verdict ON claims (claim_verdict);

COMMENT ON TABLE claims IS 'Factual claims extracted from an article and their aggregated verification verdicts.';

-- 4. Retrieved external evidence passages and NLI assessments
CREATE TABLE IF NOT EXISTS evidence (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    evidence_id VARCHAR(64) NOT NULL,
    claim_record_id UUID NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    source_title VARCHAR(512) NOT NULL,
    publisher VARCHAR(256) NOT NULL,
    original_url VARCHAR(2048) NOT NULL,
    publication_date VARCHAR(64) NULL,
    retrieval_timestamp VARCHAR(64) NOT NULL,
    retrieved_passage TEXT NOT NULL,
    retrieval_method VARCHAR(64) NOT NULL,
    relevance_score DOUBLE PRECISION NULL CHECK (relevance_score IS NULL OR (relevance_score >= 0.0 AND relevance_score <= 1.0)),
    nli_relationship VARCHAR(32) NULL CHECK (nli_relationship IS NULL OR nli_relationship IN ('entailment', 'contradiction', 'neutral')),
    nli_scores JSONB NULL,
    content_status VARCHAR(128) NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_evidence_evidence_id ON evidence (evidence_id);
CREATE INDEX IF NOT EXISTS ix_evidence_claim_record_id ON evidence (claim_record_id);

COMMENT ON TABLE evidence IS 'Retrieved external source passages and NLI entailment/contradiction scores linked to claims.';

-- 5. Article-level evidence verification summaries
CREATE TABLE IF NOT EXISTS verification_summaries (
    summary_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_id UUID NOT NULL UNIQUE REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    supported_count INTEGER NOT NULL DEFAULT 0 CHECK (supported_count >= 0),
    contradicted_count INTEGER NOT NULL DEFAULT 0 CHECK (contradicted_count >= 0),
    insufficient_evidence_count INTEGER NOT NULL DEFAULT 0 CHECK (insufficient_evidence_count >= 0),
    search_status VARCHAR(64) NOT NULL,
    gemini_status VARCHAR(64) NOT NULL,
    verification_limitations JSONB NOT NULL DEFAULT '[]'::jsonb,
    processing_duration_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (processing_duration_ms >= 0.0)
);

CREATE INDEX IF NOT EXISTS ix_verification_summaries_analysis_id ON verification_summaries (analysis_id);

COMMENT ON TABLE verification_summaries IS 'Aggregated article-level claim counts, provider statuses, and verification limitations.';

-- 6. Model registry metadata snapshot
CREATE TABLE IF NOT EXISTS model_metadata (
    model_id VARCHAR(32) PRIMARY KEY CHECK (model_id IN ('bilstm', 'bert', 'hybrid')),
    architecture VARCHAR(128) NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    training_status VARCHAR(64) NOT NULL,
    checkpoint_available BOOLEAN NOT NULL DEFAULT FALSE,
    validation_metrics JSONB NULL,
    test_metrics JSONB NULL,
    calibration_metadata JSONB NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMENT ON TABLE model_metadata IS 'Optional persisted snapshot of FactoraAI ML model registry metadata.';

COMMIT;
