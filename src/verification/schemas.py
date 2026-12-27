"""Structured data models for the FactoraAI Evidence Verification Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

VerdictLabel = Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]
NLILabel = Literal["entailment", "contradiction", "neutral"]


@dataclass(frozen=True)
class ExtractedClaim:
    """An independently verifiable factual claim extracted from submitted text."""

    claim_id: str
    text: str
    entities: tuple[str, ...] = ()
    dates: tuple[str, ...] = ()
    quantities: tuple[str, ...] = ()
    locations: tuple[str, ...] = ()
    extraction_method: str = "rule_based_fallback"


@dataclass(frozen=True)
class SearchQuery:
    """A focused search query linked to a specific claim."""

    query_id: str
    claim_id: str
    query: str
    intent: str = "neutral_corroboration"


@dataclass(frozen=True)
class SearchResultItem:
    """A single search hit returned by an external search provider."""

    claim_id: str
    query_id: str
    title: str
    url: str
    domain: str
    snippet: str
    published_date: Optional[str] = None
    provider: str = "unknown"


@dataclass(frozen=True)
class RetrievedEvidence:
    """Evidence passage retrieved (or snippet-fallback) from a search result."""

    evidence_id: str
    claim_id: str
    source_title: str
    publisher: str
    original_url: str
    canonical_url: str
    publication_date: Optional[str]
    retrieval_timestamp: str
    passage: str
    retrieval_method: str
    content_status: str
    is_syndicated_copy: bool = False
    syndication_group_id: Optional[str] = None


@dataclass(frozen=True)
class RankedEvidence:
    """Retrieved evidence scored for relevance to its associated claim."""

    evidence: RetrievedEvidence
    lexical_score: float
    semantic_score: float
    recency_score: float
    independence_score: float
    combined_score: float


@dataclass(frozen=True)
class NLIAssessment:
    """Natural Language Inference assessment comparing evidence (premise) vs claim (hypothesis)."""

    evidence_id: str
    claim_id: str
    relationship: NLILabel
    scores: dict[str, float]
    model_id: str
    passage: str
    limitations: str = (
        "NLI measures textual entailment/contradiction, not independent factual proof."
    )


@dataclass(frozen=True)
class ClaimVerdict:
    """Aggregated claim-level verdict preserving supporting and contradicting evidence."""

    claim: ExtractedClaim
    verdict: VerdictLabel
    has_conflicting_evidence: bool
    independent_support_count: int
    independent_contradict_count: int
    supporting_evidence: tuple[NLIAssessment, ...] = ()
    contradicting_evidence: tuple[NLIAssessment, ...] = ()
    neutral_evidence: tuple[NLIAssessment, ...] = ()
    explanation: str = ""
    cited_evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerificationSummary:
    """Overall article verification summary without arbitrary truth percentages."""

    extracted_claims_count: int
    supported_count: int
    contradicted_count: int
    insufficient_evidence_count: int
    has_conflicting_evidence: bool
    search_status: str
    gemini_status: str
    explanation: str
    cited_evidence_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerificationResponse:
    """Complete output of the independent evidence-verification pipeline."""

    claims: tuple[ExtractedClaim, ...]
    queries: tuple[SearchQuery, ...]
    evidence: tuple[RetrievedEvidence, ...]
    claim_verdicts: tuple[ClaimVerdict, ...]
    summary: VerificationSummary

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CombinedAnalysisResult:
    """Combined analysis separating ML classification from evidence verification."""

    ml_prediction: Optional[dict[str, Any]]
    ml_status: str
    verification: Optional[dict[str, Any]]
    verification_status: str
    distinction_notice: str = (
        "ML classification reflects stylistic/dataset patterns; evidence verification "
        "assesses individual claims against retrieved external sources. Neither alone "
        "constitutes absolute proof of factual truth."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
