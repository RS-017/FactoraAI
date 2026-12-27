"""Repository layer for persisting and querying analyses, predictions, claims, and statistics."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, selectinload

from src.database.models import (
    AnalysisRecord,
    EvidenceRecord,
    ExtractedClaimRecord,
    MLPredictionRecord,
    VerificationSummaryRecord,
)


class AnalysisRepository:
    """Parameterized CRUD, history filtering, and statistics queries."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save_analysis(
        self,
        *,
        analysis_id: Optional[str] = None,
        headline: str,
        article_text: str,
        analysis_mode: str,
        selected_model: Optional[str],
        model_version: Optional[str],
        execution_status: str,
        failure_info: Optional[str],
        total_duration_ms: float,
        ml_prediction: Optional[dict[str, Any]] = None,
        explanation_tokens: Optional[list[dict[str, Any]]] = None,
        verification_data: Optional[dict[str, Any]] = None,
        verification_duration_ms: float = 0.0,
    ) -> AnalysisRecord:
        aid = analysis_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        record = AnalysisRecord(
            analysis_id=aid,
            headline=headline,
            article_text=article_text,
            analysis_mode=analysis_mode,
            selected_model=selected_model,
            model_version=model_version,
            execution_status=execution_status,
            failure_info=failure_info,
            created_at=now,
            completed_at=now,
            total_duration_ms=total_duration_ms,
        )
        self.session.add(record)

        if ml_prediction is not None:
            self.session.add(
                MLPredictionRecord(
                    analysis_id=aid,
                    predicted_class_id=int(ml_prediction["predicted_class_id"]),
                    predicted_label=str(ml_prediction["predicted_label"]),
                    fake_probability=float(ml_prediction["probability_fake"]),
                    real_probability=float(ml_prediction["probability_real"]),
                    is_calibrated=bool(ml_prediction["is_calibrated"]),
                    model_name=str(ml_prediction["model_name"]),
                    model_version=str(ml_prediction["model_version"]),
                    inference_duration_ms=float(ml_prediction["inference_duration_ms"]),
                    explainability_data={"tokens": explanation_tokens} if explanation_tokens else None,
                )
            )

        if verification_data is not None:
            summary = verification_data.get("summary") or {}
            self.session.add(
                VerificationSummaryRecord(
                    analysis_id=aid,
                    supported_count=int(summary.get("supported_count", 0)),
                    contradicted_count=int(summary.get("contradicted_count", 0)),
                    insufficient_evidence_count=int(summary.get("insufficient_evidence_count", 0)),
                    search_status=str(summary.get("search_status", "unknown")),
                    gemini_status=str(summary.get("gemini_status", "unknown")),
                    verification_limitations=list(summary.get("limitations") or []),
                    processing_duration_ms=verification_duration_ms,
                )
            )

            ev_by_id = {ev["evidence_id"]: ev for ev in (verification_data.get("evidence") or [])}
            for cv in verification_data.get("claim_verdicts") or []:
                claim_obj = cv.get("claim") or {}
                claim_text = str(claim_obj.get("text") or "")
                claim_rec = ExtractedClaimRecord(
                    claim_id=str(claim_obj.get("claim_id") or ""),
                    analysis_id=aid,
                    original_claim_text=claim_text,
                    normalized_claim_text=" ".join(claim_text.lower().split()),
                    claim_verdict=str(cv.get("verdict") or "INSUFFICIENT_EVIDENCE"),
                    has_conflicting_evidence=bool(cv.get("has_conflicting_evidence", False)),
                    verification_explanation=str(cv.get("explanation") or ""),
                )
                self.session.add(claim_rec)
                self.session.flush()

                all_nli = (
                    list(cv.get("supporting_evidence") or [])
                    + list(cv.get("contradicting_evidence") or [])
                    + list(cv.get("neutral_evidence") or [])
                )
                for nli in all_nli:
                    ev_id = str(nli.get("evidence_id") or "")
                    ev_meta = ev_by_id.get(ev_id, {})
                    self.session.add(
                        EvidenceRecord(
                            evidence_id=ev_id,
                            claim_record_id=claim_rec.id,
                            source_title=str(ev_meta.get("source_title") or ""),
                            publisher=str(ev_meta.get("publisher") or ""),
                            original_url=str(ev_meta.get("original_url") or ""),
                            publication_date=ev_meta.get("publication_date"),
                            retrieval_timestamp=str(ev_meta.get("retrieval_timestamp") or ""),
                            retrieved_passage=str(nli.get("passage") or ev_meta.get("passage") or ""),
                            retrieval_method=str(ev_meta.get("retrieval_method") or "unknown"),
                            relevance_score=None,
                            nli_relationship=nli.get("relationship"),
                            nli_scores=nli.get("scores"),
                            content_status=str(ev_meta.get("content_status") or "unknown"),
                        )
                    )

        self.session.flush()
        return record

    def list_analyses(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        model: Optional[str] = None,
        label: Optional[str] = None,
        status: Optional[str] = None,
        headline_query: Optional[str] = None,
    ) -> tuple[list[AnalysisRecord], int]:
        stmt = select(AnalysisRecord).options(
            selectinload(AnalysisRecord.ml_prediction),
            selectinload(AnalysisRecord.verification_summary),
        )
        count_stmt = select(func.count(AnalysisRecord.analysis_id))

        if model:
            stmt = stmt.where(AnalysisRecord.selected_model == model)
            count_stmt = count_stmt.where(AnalysisRecord.selected_model == model)
        if status:
            stmt = stmt.where(AnalysisRecord.execution_status == status)
            count_stmt = count_stmt.where(AnalysisRecord.execution_status == status)
        if headline_query:
            pattern = f"%{headline_query.strip()}%"
            stmt = stmt.where(AnalysisRecord.headline.ilike(pattern))
            count_stmt = count_stmt.where(AnalysisRecord.headline.ilike(pattern))
        if label:
            stmt = stmt.join(AnalysisRecord.ml_prediction).where(
                MLPredictionRecord.predicted_label == label.upper()
            )
            count_stmt = count_stmt.join(AnalysisRecord.ml_prediction).where(
                MLPredictionRecord.predicted_label == label.upper()
            )

        total = int(self.session.execute(count_stmt).scalar_one())
        offset = (page - 1) * page_size
        items = list(
            self.session.execute(
                stmt.order_by(desc(AnalysisRecord.created_at)).offset(offset).limit(page_size)
            ).scalars().all()
        )
        return items, total

    def get_analysis_detail(self, analysis_id: str) -> Optional[AnalysisRecord]:
        stmt = (
            select(AnalysisRecord)
            .where(AnalysisRecord.analysis_id == analysis_id)
            .options(
                selectinload(AnalysisRecord.ml_prediction),
                selectinload(AnalysisRecord.verification_summary),
                selectinload(AnalysisRecord.claims).selectinload(ExtractedClaimRecord.evidence_items),
            )
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def delete_analysis(self, analysis_id: str) -> bool:
        record = self.session.get(AnalysisRecord, analysis_id)
        if record is None:
            return False
        self.session.delete(record)
        self.session.flush()
        return True

    def get_statistics(self) -> dict[str, Any]:
        total_analyses = int(
            self.session.execute(select(func.count(AnalysisRecord.analysis_id))).scalar_one()
        )
        avg_duration = self.session.execute(
            select(func.avg(AnalysisRecord.total_duration_ms))
        ).scalar_one()

        pred_rows = self.session.execute(
            select(MLPredictionRecord.predicted_label, func.count(MLPredictionRecord.prediction_id))
            .group_by(MLPredictionRecord.predicted_label)
        ).all()
        prediction_counts = {str(lbl): int(cnt) for lbl, cnt in pred_rows}

        model_rows = self.session.execute(
            select(AnalysisRecord.selected_model, func.count(AnalysisRecord.analysis_id))
            .where(AnalysisRecord.selected_model.is_not(None))
            .group_by(AnalysisRecord.selected_model)
        ).all()
        model_usage_counts = {str(m): int(cnt) for m, cnt in model_rows}

        verdict_rows = self.session.execute(
            select(ExtractedClaimRecord.claim_verdict, func.count(ExtractedClaimRecord.id))
            .group_by(ExtractedClaimRecord.claim_verdict)
        ).all()
        verification_verdict_counts = {str(v): int(cnt) for v, cnt in verdict_rows}

        recent_rows = self.session.execute(
            select(AnalysisRecord)
            .order_by(desc(AnalysisRecord.created_at))
            .limit(5)
        ).scalars().all()
        recent_activity = [
            {
                "analysis_id": r.analysis_id,
                "headline": r.headline[:120],
                "analysis_mode": r.analysis_mode,
                "execution_status": r.execution_status,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in recent_rows
        ]

        return {
            "total_analyses": total_analyses,
            "ml_prediction_counts": prediction_counts,
            "model_usage_counts": model_usage_counts,
            "verification_verdict_counts": verification_verdict_counts,
            "average_processing_duration_ms": round(float(avg_duration), 2) if avg_duration else 0.0,
            "recent_activity": recent_activity,
        }
