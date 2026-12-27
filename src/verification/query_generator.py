"""Unbiased search query generation for extracted factual claims."""

from __future__ import annotations

import hashlib
import re

from src.verification.schemas import ExtractedClaim, SearchQuery

_WS_RE = re.compile(r"\s+")
_STOPWORDS = frozenset(
    {"the", "a", "an", "is", "are", "was", "were", "that", "this", "in", "on", "at", "to", "for", "of", "and"}
)


def _norm_query(q: str) -> str:
    return _WS_RE.sub(" ", q.strip().lower())


def _query_id(claim_id: str, query: str) -> str:
    h = hashlib.sha256(f"{claim_id}:{_norm_query(query)}".encode("utf-8")).hexdigest()[:10]
    return f"qry_{h}"


class QueryGenerator:
    """Generates neutral, entity-anchored search queries for each claim."""

    def __init__(self, max_queries_per_claim: int = 3) -> None:
        self.max_queries_per_claim = max(1, max_queries_per_claim)

    def generate_for_claim(self, claim: ExtractedClaim) -> list[SearchQuery]:
        candidates: list[tuple[str, str]] = []

        # 1. Core factual query from claim text (trimmed of filler)
        words = [w for w in claim.text.split() if w.lower().strip(",.;:") not in _STOPWORDS]
        core = " ".join(words[:14]).strip()
        if core:
            candidates.append((core, "neutral_corroboration"))

        # 2. Entity + date + quantity + location anchored query
        anchors = list(claim.entities[:4]) + list(claim.dates[:2]) + list(claim.quantities[:2]) + list(claim.locations[:2])
        anchor_str = " ".join(dict.fromkeys(a for a in anchors if a)).strip()
        if anchor_str:
            candidates.append((anchor_str, "entity_date_verification"))
            # 3. Neutral verification / official record query (avoids assuming claim is false)
            candidates.append((f"{anchor_str} fact check official report", "contradiction_and_factcheck"))

        seen: set[str] = set()
        queries: list[SearchQuery] = []
        for q_text, intent in candidates:
            norm = _norm_query(q_text)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            queries.append(
                SearchQuery(
                    query_id=_query_id(claim.claim_id, q_text),
                    claim_id=claim.claim_id,
                    query=q_text,
                    intent=intent,
                )
            )
            if len(queries) >= self.max_queries_per_claim:
                break

        return queries

    def generate_batch(self, claims: list[ExtractedClaim]) -> list[SearchQuery]:
        all_queries: list[SearchQuery] = []
        for claim in claims:
            all_queries.extend(self.generate_for_claim(claim))
        return all_queries
