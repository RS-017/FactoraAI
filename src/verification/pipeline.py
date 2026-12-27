"""End-to-end Evidence Verification Pipeline and Combined ML + Verification Analyzer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from src.inference import ModelUnavailableError, NewsPredictor
from src.utils.logger import get_logger
from src.verification.claim_extractor import ClaimExtractor
from src.verification.evidence_processor import deduplicate_and_flag_syndication
from src.verification.evidence_ranker import EvidenceRanker
from src.verification.evidence_retriever import EvidenceRetriever
from src.verification.gemini_service import GeminiVerificationService
from src.verification.nli_verifier import NLIVerifier
from src.verification.query_generator import QueryGenerator
from src.verification.schemas import (
    ClaimVerdict,
    CombinedAnalysisResult,
    NLIAssessment,
    RetrievedEvidence,
    SearchResultItem,
    VerificationResponse,
    VerificationSummary,
)
from src.verification.search import SearchProvider, SearchStatus, build_search_provider
from src.verification.verdict_aggregator import VerdictAggregator

logger = get_logger("factora_ai.verification.pipeline")


@dataclass(frozen=True)
class VerificationConfig:
    """Runtime limits for evidence verification."""

    max_claims: int = 5
    max_queries_per_claim: int = 3
    max_results_per_query: int = 5
    max_evidence_per_claim: int = 5
    request_timeout_seconds: float = 15.0

    @classmethod
    def from_env(cls) -> "VerificationConfig":
        return cls(
            max_claims=int(os.getenv("MAX_CLAIMS") or 5),
            max_queries_per_claim=int(os.getenv("MAX_SEARCH_QUERIES_PER_CLAIM") or 3),
            max_results_per_query=int(os.getenv("MAX_SEARCH_RESULTS_PER_QUERY") or 5),
            max_evidence_per_claim=int(os.getenv("MAX_EVIDENCE_PER_CLAIM") or 5),
            request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS") or 15.0),
        )


class EvidenceVerificationPipeline:
    """Modular, independent evidence-verification pipeline."""

    def __init__(
        self,
        config: Optional[VerificationConfig] = None,
        claim_extractor: Optional[ClaimExtractor] = None,
        query_generator: Optional[QueryGenerator] = None,
        search_provider: Optional[SearchProvider] = None,
        retriever: Optional[EvidenceRetriever] = None,
        ranker: Optional[EvidenceRanker] = None,
        nli_verifier: Optional[NLIVerifier] = None,
        aggregator: Optional[VerdictAggregator] = None,
        gemini_service: Optional[GeminiVerificationService] = None,
    ) -> None:
        self.config = config or VerificationConfig.from_env()
        self.claim_extractor = claim_extractor or ClaimExtractor(max_claims=self.config.max_claims)
        self.query_generator = query_generator or QueryGenerator(
            max_queries_per_claim=self.config.max_queries_per_claim
        )
        self.search_provider = search_provider or build_search_provider(
            timeout_seconds=self.config.request_timeout_seconds
        )
        self.retriever = retriever or EvidenceRetriever(
            timeout_seconds=self.config.request_timeout_seconds
        )
        self.ranker = ranker or EvidenceRanker(
            max_evidence_per_claim=self.config.max_evidence_per_claim
        )
        self.nli_verifier = nli_verifier or NLIVerifier()
        self.aggregator = aggregator or VerdictAggregator()
        self.gemini_service = gemini_service or GeminiVerificationService()

    def verify(self, headline: str, article_text: str) -> VerificationResponse:
        claims = self.claim_extractor.extract(headline, article_text)
        queries = self.query_generator.generate_batch(claims)

        search_items_by_claim: dict[str, list[SearchResultItem]] = {c.claim_id: [] for c in claims}
        statuses: list[str] = []

        if not self.search_provider.is_configured():
            search_status = SearchStatus.NOT_CONFIGURED.value
        else:
            for q in queries:
                resp = self.search_provider.search(q, max_results=self.config.max_results_per_query)
                statuses.append(resp.status.value)
                if resp.results:
                    search_items_by_claim[q.claim_id].extend(resp.results)
            if any(s == SearchStatus.OK.value for s in statuses):
                search_status = SearchStatus.OK.value
            elif statuses:
                search_status = statuses[0]
            else:
                search_status = SearchStatus.EMPTY_RESULTS.value

        all_evidence: list[RetrievedEvidence] = []
        for claim in claims:
            raw_ev: list[RetrievedEvidence] = []
            for hit in search_items_by_claim.get(claim.claim_id, []):
                raw_ev.extend(self.retriever.retrieve(hit))
            deduped = deduplicate_and_flag_syndication(raw_ev)
            all_evidence.extend(deduped)

        evidence_by_id = {ev.evidence_id: ev for ev in all_evidence}
        ev_by_claim: dict[str, list[RetrievedEvidence]] = {c.claim_id: [] for c in claims}
        for ev in all_evidence:
            ev_by_claim.setdefault(ev.claim_id, []).append(ev)

        claim_verdicts: list[ClaimVerdict] = []
        for claim in claims:
            ranked = self.ranker.rank_for_claim(claim, ev_by_claim.get(claim.claim_id, []))
            assessments: list[NLIAssessment] = []
            for r in ranked:
                assessments.append(
                    self.nli_verifier.assess(
                        evidence_id=r.evidence.evidence_id,
                        claim_id=claim.claim_id,
                        premise_passage=r.evidence.passage,
                        hypothesis_claim=claim.text,
                    )
                )
            claim_verdicts.append(
                self.aggregator.aggregate(claim, assessments, evidence_by_id)
            )

        explanation, cited_ids, gemini_status = self.gemini_service.summarize(
            claim_verdicts, evidence_by_id, search_status
        )

        sup_c = sum(1 for v in claim_verdicts if v.verdict == "SUPPORTED")
        con_c = sum(1 for v in claim_verdicts if v.verdict == "CONTRADICTED")
        ins_c = sum(1 for v in claim_verdicts if v.verdict == "INSUFFICIENT_EVIDENCE")
        any_conflict = any(v.has_conflicting_evidence for v in claim_verdicts)

        limitations = [
            "Automated NLI assesses textual entailment, not independent factual proof.",
        ]
        if search_status == SearchStatus.NOT_CONFIGURED.value:
            limitations.append("External search provider is not configured (SEARCH_API_KEY missing).")
        if gemini_status in {"not_configured", "fallback_used"}:
            limitations.append("Gemini API not configured or unavailable; rule-based fallback used.")

        summary = VerificationSummary(
            extracted_claims_count=len(claims),
            supported_count=sup_c,
            contradicted_count=con_c,
            insufficient_evidence_count=ins_c,
            has_conflicting_evidence=any_conflict,
            search_status=search_status,
            gemini_status=gemini_status,
            explanation=explanation,
            cited_evidence_ids=cited_ids,
            limitations=tuple(limitations),
        )
        return VerificationResponse(
            claims=tuple(claims),
            queries=tuple(queries),
            evidence=tuple(all_evidence),
            claim_verdicts=tuple(claim_verdicts),
            summary=summary,
        )


class CombinedNewsAnalyzer:
    """Combines optional ML classification with independent evidence verification."""

    def __init__(
        self,
        predictor: Optional[NewsPredictor] = None,
        verification_pipeline: Optional[EvidenceVerificationPipeline] = None,
    ) -> None:
        self.predictor = predictor or NewsPredictor()
        self.verification_pipeline = verification_pipeline or EvidenceVerificationPipeline()

    def analyze(
        self,
        headline: str,
        article_text: str,
        model_name: Optional[str] = "bilstm",
        run_verification: bool = True,
    ) -> CombinedAnalysisResult:
        ml_payload = None
        ml_status = "skipped"
        if model_name:
            try:
                ml_payload = self.predictor.predict(headline, article_text, model_name=model_name).to_dict()
                ml_status = "ok"
            except ModelUnavailableError as exc:
                ml_status = f"unavailable: {exc}"

        ver_payload = None
        ver_status = "skipped"
        if run_verification:
            ver_payload = self.verification_pipeline.verify(headline, article_text).to_dict()
            ver_status = ver_payload["summary"]["search_status"]

        return CombinedAnalysisResult(
            ml_prediction=ml_payload,
            ml_status=ml_status,
            verification=ver_payload,
            verification_status=ver_status,
        )
