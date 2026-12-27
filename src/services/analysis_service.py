"""Combined news analysis orchestration and database persistence."""

from __future__ import annotations

import time
import uuid
from typing import Any, Optional

from src.database import AnalysisRepository, DatabaseManager
from src.inference import ModelUnavailableError
from src.services.prediction_service import PredictionService
from src.services.verification_service import VerificationService
from src.utils.logger import get_logger

logger = get_logger("factora_ai.services.analysis")


class AnalysisService:
    """Coordinates ML classification, evidence verification, and PostgreSQL persistence."""

    def __init__(
        self,
        prediction_service: PredictionService,
        verification_service: VerificationService,
        db_manager: DatabaseManager,
    ) -> None:
        self.prediction_service = prediction_service
        self.verification_service = verification_service
        self.db_manager = db_manager

    def _persist_result(self, **kwargs: Any) -> tuple[str, str]:
        aid = str(uuid.uuid4())
        if not self.db_manager.is_configured():
            return aid, "not_configured"
        try:
            with self.db_manager.session_scope() as session:
                repo = AnalysisRepository(session)
                repo.save_analysis(analysis_id=aid, **kwargs)
            return aid, "persisted"
        except Exception as exc:
            logger.warning("Failed to persist analysis %s: %s", aid, type(exc).__name__)
            return aid, f"persistence_unavailable ({type(exc).__name__})"

    async def run_prediction(
        self,
        *,
        headline: str,
        text: str,
        model: str,
        include_explanation: bool,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = await self.prediction_service.predict(
            headline=headline,
            article_text=text,
            model_name=model,
            include_explanation=include_explanation,
        )
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pred = out["prediction"]
        tokens = out["explanation_tokens"]

        aid, persist_status = self._persist_result(
            headline=headline,
            article_text=text,
            analysis_mode="ml_only",
            selected_model=model,
            model_version=pred["model_version"],
            execution_status="completed",
            failure_info=None,
            total_duration_ms=duration_ms,
            ml_prediction=pred,
            explanation_tokens=tokens,
        )
        return {
            "analysis_id": aid,
            "persistence_status": persist_status,
            "prediction": pred,
            "explanation_tokens": tokens,
            "limitations": [
                "ML classification reflects stylistic/dataset patterns, not verified factual truth."
            ],
        }

    async def run_verification(
        self,
        *,
        headline: str,
        text: str,
        max_claims: int,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ver = await self.verification_service.verify(
            headline=headline, article_text=text, max_claims=max_claims
        )
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        aid, persist_status = self._persist_result(
            headline=headline,
            article_text=text,
            analysis_mode="verification_only",
            selected_model=None,
            model_version=None,
            execution_status="completed",
            failure_info=None,
            total_duration_ms=duration_ms,
            verification_data=ver,
            verification_duration_ms=duration_ms,
        )
        return {
            "analysis_id": aid,
            "persistence_status": persist_status,
            "verification": ver,
            "processing_duration_ms": duration_ms,
        }

    async def run_combined_analysis(
        self,
        *,
        headline: str,
        text: str,
        model: str,
        include_verification: bool,
        include_explanation: bool,
        max_claims: int,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ml_pred: Optional[dict[str, Any]] = None
        tokens: Optional[list[dict[str, Any]]] = None
        ver_data: Optional[dict[str, Any]] = None
        warnings: list[str] = []
        failures: list[str] = []

        try:
            ml_out = await self.prediction_service.predict(
                headline=headline,
                article_text=text,
                model_name=model,
                include_explanation=include_explanation,
            )
            ml_pred = ml_out["prediction"]
            tokens = ml_out["explanation_tokens"]
        except ModelUnavailableError as exc:
            failures.append(f"ml: {exc}")
            warnings.append(str(exc))

        ver_duration_ms = 0.0
        if include_verification:
            vt0 = time.perf_counter()
            try:
                ver_data = await self.verification_service.verify(
                    headline=headline, article_text=text, max_claims=max_claims
                )
                ver_duration_ms = round((time.perf_counter() - vt0) * 1000.0, 2)
                if ver_data["summary"]["search_status"] != "ok":
                    warnings.append(
                        f"Verification search status: {ver_data['summary']['search_status']}"
                    )
            except Exception as exc:
                failures.append(f"verification: {type(exc).__name__}")
                warnings.append(f"Evidence verification failed ({type(exc).__name__}); ML result preserved.")

        if ml_pred is not None and (not include_verification or ver_data is not None):
            exec_status = "completed"
        elif ml_pred is not None or ver_data is not None:
            exec_status = "partial"
        else:
            exec_status = "failed"

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        aid, persist_status = self._persist_result(
            headline=headline,
            article_text=text,
            analysis_mode="combined" if include_verification else "ml_only",
            selected_model=model,
            model_version=ml_pred["model_version"] if ml_pred else None,
            execution_status=exec_status,
            failure_info="; ".join(failures) if failures else None,
            total_duration_ms=total_ms,
            ml_prediction=ml_pred,
            explanation_tokens=tokens,
            verification_data=ver_data,
            verification_duration_ms=ver_duration_ms,
        )

        return {
            "analysis_id": aid,
            "execution_status": exec_status,
            "persistence_status": persist_status,
            "ml_prediction": ml_pred,
            "explanation_tokens": tokens,
            "verification": ver_data,
            "processing_duration_ms": total_ms,
            "warnings": warnings,
            "limitations": [
                "ML classification reflects stylistic/dataset patterns; evidence verification assesses claims against retrieved external sources. Neither alone proves factual truth."
            ],
        }
