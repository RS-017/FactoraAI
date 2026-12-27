"""FactoraAI Evidence Verification Engine."""

from src.verification.claim_extractor import ClaimExtractor, extract_claims_rule_based
from src.verification.evidence_processor import (
    canonicalize_url,
    clean_html_to_text,
    deduplicate_and_flag_syndication,
    sanitize_untrusted_text,
    segment_passages,
)
from src.verification.evidence_ranker import EvidenceRanker, RankingWeights
from src.verification.evidence_retriever import (
    EvidenceRetriever,
    UnsafeDestinationError,
    validate_public_url,
)
from src.verification.gemini_service import GeminiVerificationService
from src.verification.nli_verifier import NLIVerifier, resolve_nli_label_map
from src.verification.pipeline import (
    CombinedNewsAnalyzer,
    EvidenceVerificationPipeline,
    VerificationConfig,
)
from src.verification.query_generator import QueryGenerator
from src.verification.schemas import (
    ClaimVerdict,
    CombinedAnalysisResult,
    ExtractedClaim,
    NLIAssessment,
    RankedEvidence,
    RetrievedEvidence,
    SearchQuery,
    SearchResultItem,
    VerificationResponse,
    VerificationSummary,
)
from src.verification.search import (
    BraveSearchProvider,
    SearchProvider,
    SearchResponse,
    SearchStatus,
    TavilySearchProvider,
    build_search_provider,
)
from src.verification.verdict_aggregator import VerdictAggregator

__all__ = [
    "BraveSearchProvider",
    "ClaimExtractor",
    "ClaimVerdict",
    "CombinedAnalysisResult",
    "CombinedNewsAnalyzer",
    "EvidenceRanker",
    "EvidenceRetriever",
    "EvidenceVerificationPipeline",
    "ExtractedClaim",
    "GeminiVerificationService",
    "NLIAssessment",
    "NLIVerifier",
    "QueryGenerator",
    "RankedEvidence",
    "RankingWeights",
    "RetrievedEvidence",
    "SearchProvider",
    "SearchQuery",
    "SearchResponse",
    "SearchResultItem",
    "SearchStatus",
    "TavilySearchProvider",
    "UnsafeDestinationError",
    "VerdictAggregator",
    "VerificationConfig",
    "VerificationResponse",
    "VerificationSummary",
    "build_search_provider",
    "canonicalize_url",
    "clean_html_to_text",
    "deduplicate_and_flag_syndication",
    "extract_claims_rule_based",
    "resolve_nli_label_map",
    "sanitize_untrusted_text",
    "segment_passages",
    "validate_public_url",
]
