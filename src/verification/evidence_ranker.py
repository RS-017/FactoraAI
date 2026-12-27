"""Configurable relevance ranking for retrieved evidence passages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.verification.schemas import ExtractedClaim, RankedEvidence, RetrievedEvidence

_WORD_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class RankingWeights:
    """Configurable weights for evidence relevance ranking (sum need not be 1.0)."""

    lexical: float = 0.35
    semantic: float = 0.45
    recency: float = 0.10
    independence: float = 0.10


class EvidenceRanker:
    """Ranks retrieved evidence using lexical overlap, TF-IDF cosine similarity, recency, and independence."""

    def __init__(
        self,
        weights: RankingWeights | None = None,
        max_evidence_per_claim: int = 5,
    ) -> None:
        self.weights = weights or RankingWeights()
        self.max_evidence_per_claim = max(1, max_evidence_per_claim)

    @staticmethod
    def _lexical_overlap(claim_text: str, passage: str) -> float:
        c_tokens = {t.lower() for t in _WORD_RE.findall(claim_text) if len(t) > 2}
        p_tokens = {t.lower() for t in _WORD_RE.findall(passage) if len(t) > 2}
        if not c_tokens or not p_tokens:
            return 0.0
        return len(c_tokens & p_tokens) / len(c_tokens)

    @staticmethod
    def _recency_score(pub_date: str | None) -> float:
        if not pub_date:
            return 0.3
        match = re.search(r"(20\d{2})", pub_date)
        if not match:
            return 0.4
        year = int(match.group(1))
        if year >= 2025:
            return 1.0
        if year >= 2022:
            return 0.75
        return 0.5

    def rank_for_claim(
        self,
        claim: ExtractedClaim,
        evidence_list: Sequence[RetrievedEvidence],
    ) -> list[RankedEvidence]:
        if not evidence_list:
            return []

        corpus = [claim.text] + [ev.passage for ev in evidence_list]
        try:
            vec = TfidfVectorizer(stop_words="english").fit_transform(corpus)
            sem_scores = cosine_similarity(vec[0:1], vec[1:]).flatten().tolist()
        except ValueError:
            sem_scores = [0.0] * len(evidence_list)

        w = self.weights
        ranked: list[RankedEvidence] = []
        for ev, sem in zip(evidence_list, sem_scores):
            lex = self._lexical_overlap(claim.text, ev.passage)
            rec = self._recency_score(ev.publication_date)
            indep = 0.2 if ev.is_syndicated_copy else 1.0
            combined = (
                w.lexical * lex
                + w.semantic * float(sem)
                + w.recency * rec
                + w.independence * indep
            )
            ranked.append(
                RankedEvidence(
                    evidence=ev,
                    lexical_score=round(lex, 4),
                    semantic_score=round(float(sem), 4),
                    recency_score=round(rec, 4),
                    independence_score=round(indep, 4),
                    combined_score=round(combined, 4),
                )
            )

        ranked.sort(key=lambda r: r.combined_score, reverse=True)
        return ranked[: self.max_evidence_per_claim]
