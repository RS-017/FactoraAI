"""Claim extraction with Gemini structured output and deterministic rule-based fallback."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Optional

from src.utils.logger import get_logger
from src.verification.schemas import ExtractedClaim

logger = get_logger("factora_ai.verification.claim_extractor")

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])"
    r"(?<!\bJan\.)(?<!\bFeb\.)(?<!\bMar\.)(?<!\bApr\.)(?<!\bAug\.)(?<!\bSep\.)(?<!\bSept\.)(?<!\bOct\.)(?<!\bNov\.)(?<!\bDec\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)"
    r"\s+(?=[A-Z0-9\"'])"
)
_OPINION_HEDGE_RE = re.compile(
    r"\b(?:i think|i believe|in my opinion|should|must|might|could|may|probably|"
    r"hopefully|allegedly|rumored|predicts?|will likely|seems? to)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:,\s*\d{4})?)\b"
)
_QUANTITY_RE = re.compile(
    r"(?:\$\d+(?:[.,]\d+)?(?:\s*(?:million|billion|trillion|M|B|K))?|\b\d+(?:[.,]\d+)?%|\b\d{1,3}(?:,\d{3})+\b)"
)
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|[A-Z]{2,})\b")
_WHITESPACE_RE = re.compile(r"\s+")


def _norm_claim_key(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def _stable_claim_id(text: str) -> str:
    digest = hashlib.sha256(_norm_claim_key(text).encode("utf-8")).hexdigest()[:12]
    return f"clm_{digest}"


def extract_claims_rule_based(
    headline: str,
    article_text: str,
    max_claims: int = 5,
) -> list[ExtractedClaim]:
    """Deterministic fallback extracting factual-looking sentences and metadata."""
    candidates: list[str] = []
    if headline and headline.strip():
        candidates.append(headline.strip())
    if article_text and article_text.strip():
        for para in article_text.strip().splitlines():
            para = para.strip()
            if not para:
                continue
            candidates.extend(_SENTENCE_SPLIT_RE.split(para))

    seen: set[str] = set()
    claims: list[ExtractedClaim] = []
    for raw in candidates:
        sent = _WHITESPACE_RE.sub(" ", raw).strip()
        if len(sent.split()) < 5:
            continue
        if sent.endswith("?"):
            continue
        if _OPINION_HEDGE_RE.search(sent):
            continue

        key = _norm_claim_key(sent)
        if key in seen:
            continue
        seen.add(key)

        dates = tuple(dict.fromkeys(_DATE_RE.findall(sent)))
        quantities = tuple(dict.fromkeys(_QUANTITY_RE.findall(sent)))
        entities = tuple(
            dict.fromkeys(
                e for e in _ENTITY_RE.findall(sent) if e not in {"The", "A", "An", "In", "On", "At"}
            )
        )

        # Require at least one factual anchor (entity, date, or quantity)
        if not (entities or dates or quantities):
            continue

        claims.append(
            ExtractedClaim(
                claim_id=_stable_claim_id(sent),
                text=sent,
                entities=entities[:8],
                dates=dates[:5],
                quantities=quantities[:5],
                locations=(),
                extraction_method="rule_based_fallback",
            )
        )
        if len(claims) >= max_claims:
            break

    return claims


class ClaimExtractor:
    """Extracts verifiable factual claims using Gemini when configured, else rule-based fallback."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        max_claims: int = 5,
    ) -> None:
        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else (os.getenv("GEMINI_API_KEY") or "").strip()
        )
        self.gemini_model = (
            gemini_model if gemini_model is not None else (os.getenv("GEMINI_MODEL") or "").strip()
        )
        self.max_claims = max_claims

    def extract(self, headline: str, article_text: str) -> list[ExtractedClaim]:
        if self.gemini_api_key and self.gemini_model:
            try:
                gemini_claims = self._extract_with_gemini(headline, article_text)
                if gemini_claims:
                    return gemini_claims[: self.max_claims]
            except Exception as exc:
                logger.warning("Gemini claim extraction failed (%s); using rule-based fallback.", exc)

        return extract_claims_rule_based(headline, article_text, max_claims=self.max_claims)

    def _extract_with_gemini(self, headline: str, article_text: str) -> list[ExtractedClaim]:
        from google import genai

        client = genai.Client(api_key=self.gemini_api_key)
        prompt = (
            "Extract up to "
            f"{self.max_claims} independently verifiable factual claims from the article below. "
            "Do NOT invent claims not present in the text. Exclude opinions, predictions, and speculation. "
            "Return valid JSON as a list of objects with keys: "
            "text, entities (list), dates (list), quantities (list), locations (list).\n\n"
            f"Headline: {headline}\nArticle:\n{article_text[:6000]}"
        )
        resp = client.models.generate_content(model=self.gemini_model, contents=prompt)
        raw_text = (resp.text or "").strip()
        # Extract JSON array from response
        start = raw_text.find("[")
        end = raw_text.rfind("]")
        if start == -1 or end == -1:
            return []
        items: list[dict[str, Any]] = json.loads(raw_text[start : end + 1])

        seen: set[str] = set()
        out: list[ExtractedClaim] = []
        for item in items:
            ctext = _WHITESPACE_RE.sub(" ", str(item.get("text", "")).strip())
            if not ctext:
                continue
            key = _norm_claim_key(ctext)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                ExtractedClaim(
                    claim_id=_stable_claim_id(ctext),
                    text=ctext,
                    entities=tuple(str(x) for x in item.get("entities", [])[:8]),
                    dates=tuple(str(x) for x in item.get("dates", [])[:5]),
                    quantities=tuple(str(x) for x in item.get("quantities", [])[:5]),
                    locations=tuple(str(x) for x in item.get("locations", [])[:5]),
                    extraction_method=f"gemini:{self.gemini_model}",
                )
            )
        return out
