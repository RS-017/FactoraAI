"""Claim-level verdict aggregation respecting source independence and mixed evidence."""

from __future__ import annotations

from typing import Sequence

from src.verification.schemas import (
    ClaimVerdict,
    ExtractedClaim,
    NLIAssessment,
    RetrievedEvidence,
    VerdictLabel,
)


class VerdictAggregator:
    """Aggregates NLI assessments into SUPPORTED, CONTRADICTED, or INSUFFICIENT_EVIDENCE."""

    def aggregate(
        self,
        claim: ExtractedClaim,
        assessments: Sequence[NLIAssessment],
        evidence_by_id: dict[str, RetrievedEvidence],
    ) -> ClaimVerdict:
        supporting: list[NLIAssessment] = []
        contradicting: list[NLIAssessment] = []
        neutral: list[NLIAssessment] = []

        support_sources: set[str] = set()
        contradict_sources: set[str] = set()

        for item in assessments:
            ev = evidence_by_id.get(item.evidence_id)
            source_key = (
                ev.syndication_group_id or ev.publisher
                if ev is not None
                else item.evidence_id
            )
            # Only count non-syndicated (or first representative of syndication group)
            is_independent = (ev is None) or (not ev.is_syndicated_copy)

            if item.relationship == "entailment":
                supporting.append(item)
                if is_independent:
                    support_sources.add(source_key)
            elif item.relationship == "contradiction":
                contradicting.append(item)
                if is_independent:
                    contradict_sources.add(source_key)
            else:
                neutral.append(item)

        ind_sup = len(support_sources)
        ind_con = len(contradict_sources)
        has_conflict = ind_sup > 0 and ind_con > 0

        if not assessments or (ind_sup == 0 and ind_con == 0):
            verdict: VerdictLabel = "INSUFFICIENT_EVIDENCE"
            explanation = "No retrieved independent evidence decisively supports or contradicts this claim."
        elif has_conflict:
            verdict = "INSUFFICIENT_EVIDENCE"
            explanation = (
                f"Mixed/conflicting evidence found ({ind_sup} independent supporting, "
                f"{ind_con} independent contradicting source group(s))."
            )
        elif ind_sup > 0:
            verdict = "SUPPORTED"
            explanation = f"Supported by {ind_sup} independent evidence source group(s)."
        else:
            verdict = "CONTRADICTED"
            explanation = f"Contradicted by {ind_con} independent evidence source group(s)."

        cited_ids = tuple(dict.fromkeys(a.evidence_id for a in (supporting + contradicting)))
        return ClaimVerdict(
            claim=claim,
            verdict=verdict,
            has_conflicting_evidence=has_conflict,
            independent_support_count=ind_sup,
            independent_contradict_count=ind_con,
            supporting_evidence=tuple(supporting),
            contradicting_evidence=tuple(contradicting),
            neutral_evidence=tuple(neutral),
            explanation=explanation,
            cited_evidence_ids=cited_ids,
        )
