"""Evidence-grounded Gemini explanation service with strict citation validation."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from src.utils.logger import get_logger
from src.verification.schemas import ClaimVerdict, RetrievedEvidence

logger = get_logger("factora_ai.verification.gemini")


class GeminiVerificationService:
    """Generates evidence-grounded explanations via Gemini, rejecting hallucinated evidence IDs."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else (os.getenv("GEMINI_API_KEY") or "").strip()
        )
        self.model_name = (
            model_name if model_name is not None else (os.getenv("GEMINI_MODEL") or "").strip()
        )

    def is_configured(self) -> bool:
        return bool(self.api_key and self.model_name)

    def _fallback_explanation(
        self,
        claim_verdicts: list[ClaimVerdict],
        search_status: str,
    ) -> tuple[str, tuple[str, ...], str]:
        if not claim_verdicts:
            return (
                "No verifiable factual claims were extracted from the submitted text.",
                (),
                "fallback_no_claims",
            )
        sup = sum(1 for v in claim_verdicts if v.verdict == "SUPPORTED")
        con = sum(1 for v in claim_verdicts if v.verdict == "CONTRADICTED")
        ins = sum(1 for v in claim_verdicts if v.verdict == "INSUFFICIENT_EVIDENCE")
        cited = tuple(
            dict.fromkeys(eid for v in claim_verdicts for eid in v.cited_evidence_ids)
        )
        summary = (
            f"Structured verification summary (non-LLM fallback; search={search_status}): "
            f"{len(claim_verdicts)} claim(s) evaluated — {sup} supported, {con} contradicted, "
            f"{ins} insufficient evidence."
        )
        status = "not_configured" if not self.is_configured() else "fallback_used"
        return summary, cited, status

    def summarize(
        self,
        claim_verdicts: list[ClaimVerdict],
        evidence_by_id: dict[str, RetrievedEvidence],
        search_status: str,
    ) -> tuple[str, tuple[str, ...], str]:
        """Return ``(explanation, validated_evidence_ids, gemini_status)``."""
        if not self.is_configured() or not claim_verdicts:
            return self._fallback_explanation(claim_verdicts, search_status)

        valid_ids = set(evidence_by_id.keys())
        payload = [
            {
                "claim_id": cv.claim.claim_id,
                "claim": cv.claim.text,
                "verdict": cv.verdict,
                "cited_evidence": [
                    {
                        "evidence_id": eid,
                        "publisher": evidence_by_id[eid].publisher,
                        "passage": evidence_by_id[eid].passage[:400],
                    }
                    for eid in cv.cited_evidence_ids
                    if eid in evidence_by_id
                ],
            }
            for cv in claim_verdicts
        ]

        try:
            from google import genai

            client = genai.Client(api_key=self.api_key)
            prompt = (
                "Summarize the claim verification findings below using ONLY the provided "
                "evidence_id values and passages. Never invent URLs, publishers, dates, or "
                "evidence IDs. Return JSON: {\"summary\": \"...\", \"cited_evidence_ids\": [...]}.\n\n"
                + json.dumps(payload, indent=2)
            )
            resp = client.models.generate_content(model=self.model_name, contents=prompt)
            raw = (resp.text or "").strip()
            start, end = raw.find("{"), raw.rfind("}")
            if start == -1 or end == -1:
                return self._fallback_explanation(claim_verdicts, search_status)

            parsed: dict[str, Any] = json.loads(raw[start : end + 1])
            summary = str(parsed.get("summary") or "").strip()
            raw_ids = [str(x) for x in (parsed.get("cited_evidence_ids") or [])]
            validated_ids = tuple(eid for eid in raw_ids if eid in valid_ids)
            if len(validated_ids) != len(raw_ids):
                logger.warning("Rejected invalid/hallucinated Gemini evidence IDs: %s", set(raw_ids) - valid_ids)
            if not summary:
                return self._fallback_explanation(claim_verdicts, search_status)
            return summary, validated_ids, f"ok:{self.model_name}"
        except Exception as exc:
            logger.warning("Gemini summary failed (%s); using structured fallback.", exc)
            return self._fallback_explanation(claim_verdicts, search_status)
