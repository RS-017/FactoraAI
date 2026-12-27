"""Analysis history pagination, filtering, detail, and deletion endpoints."""

from __future__ import annotations

import math
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.dependencies import require_db_manager
from src.api.schemas import HistoryListResponse, HistorySummaryItem
from src.database import AnalysisRepository, DatabaseManager

router = APIRouter(prefix="/history", tags=["History"])


def _validate_uuid(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid analysis_id UUID: {value!r}") from exc


@router.get("", response_model=HistoryListResponse)
def list_history(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    model: Optional[str] = Query(default=None),
    label: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None, max_length=200),
    db: DatabaseManager = Depends(require_db_manager),
) -> HistoryListResponse:
    with db.session_scope() as session:
        repo = AnalysisRepository(session)
        records, total = repo.list_analyses(
            page=page,
            page_size=page_size,
            model=model,
            label=label,
            status=status,
            headline_query=q,
        )
        items = [
            HistorySummaryItem(
                analysis_id=r.analysis_id,
                headline=r.headline,
                analysis_mode=r.analysis_mode,
                selected_model=r.selected_model,
                execution_status=r.execution_status,
                predicted_label=r.ml_prediction.predicted_label if r.ml_prediction else None,
                fake_probability=r.ml_prediction.fake_probability if r.ml_prediction else None,
                real_probability=r.ml_prediction.real_probability if r.ml_prediction else None,
                supported_claims=r.verification_summary.supported_count if r.verification_summary else None,
                contradicted_claims=r.verification_summary.contradicted_count if r.verification_summary else None,
                insufficient_claims=r.verification_summary.insufficient_evidence_count if r.verification_summary else None,
                created_at=r.created_at.isoformat() if r.created_at else "",
                total_duration_ms=r.total_duration_ms,
            )
            for r in records
        ]
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    return HistoryListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/{analysis_id}")
def get_history_detail(
    analysis_id: str,
    db: DatabaseManager = Depends(require_db_manager),
) -> dict[str, Any]:
    aid = _validate_uuid(analysis_id)
    with db.session_scope() as session:
        repo = AnalysisRepository(session)
        rec = repo.get_analysis_detail(aid)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Analysis {aid} not found.")

        return {
            "analysis_id": rec.analysis_id,
            "headline": rec.headline,
            "article_text": rec.article_text,
            "analysis_mode": rec.analysis_mode,
            "selected_model": rec.selected_model,
            "model_version": rec.model_version,
            "execution_status": rec.execution_status,
            "failure_info": rec.failure_info,
            "created_at": rec.created_at.isoformat() if rec.created_at else None,
            "completed_at": rec.completed_at.isoformat() if rec.completed_at else None,
            "total_duration_ms": rec.total_duration_ms,
            "ml_prediction": (
                {
                    "prediction_id": rec.ml_prediction.prediction_id,
                    "predicted_class_id": rec.ml_prediction.predicted_class_id,
                    "predicted_label": rec.ml_prediction.predicted_label,
                    "fake_probability": rec.ml_prediction.fake_probability,
                    "real_probability": rec.ml_prediction.real_probability,
                    "is_calibrated": rec.ml_prediction.is_calibrated,
                    "model_name": rec.ml_prediction.model_name,
                    "model_version": rec.ml_prediction.model_version,
                    "inference_duration_ms": rec.ml_prediction.inference_duration_ms,
                    "explainability_data": rec.ml_prediction.explainability_data,
                }
                if rec.ml_prediction
                else None
            ),
            "verification_summary": (
                {
                    "supported_count": rec.verification_summary.supported_count,
                    "contradicted_count": rec.verification_summary.contradicted_count,
                    "insufficient_evidence_count": rec.verification_summary.insufficient_evidence_count,
                    "search_status": rec.verification_summary.search_status,
                    "gemini_status": rec.verification_summary.gemini_status,
                    "verification_limitations": rec.verification_summary.verification_limitations,
                }
                if rec.verification_summary
                else None
            ),
            "claims": [
                {
                    "claim_id": c.claim_id,
                    "original_claim_text": c.original_claim_text,
                    "claim_verdict": c.claim_verdict,
                    "has_conflicting_evidence": c.has_conflicting_evidence,
                    "verification_explanation": c.verification_explanation,
                    "evidence": [
                        {
                            "evidence_id": ev.evidence_id,
                            "source_title": ev.source_title,
                            "publisher": ev.publisher,
                            "original_url": ev.original_url,
                            "publication_date": ev.publication_date,
                            "retrieved_passage": ev.retrieved_passage,
                            "retrieval_method": ev.retrieval_method,
                            "nli_relationship": ev.nli_relationship,
                            "nli_scores": ev.nli_scores,
                            "content_status": ev.content_status,
                        }
                        for ev in c.evidence_items
                    ],
                }
                for c in rec.claims
            ],
        }


@router.delete("/{analysis_id}")
def delete_history_item(
    analysis_id: str,
    db: DatabaseManager = Depends(require_db_manager),
) -> dict[str, Any]:
    aid = _validate_uuid(analysis_id)
    with db.session_scope() as session:
        repo = AnalysisRepository(session)
        deleted = repo.delete_analysis(aid)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Analysis {aid} not found.")
    return {"deleted": True, "analysis_id": aid}
