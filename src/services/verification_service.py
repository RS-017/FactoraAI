"""Async-safe evidence verification service wrapping ``EvidenceVerificationPipeline``."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from src.verification import EvidenceVerificationPipeline, VerificationConfig


class VerificationService:
    """Thread-offloaded wrapper around ``EvidenceVerificationPipeline``."""

    def __init__(
        self,
        pipeline: Optional[EvidenceVerificationPipeline] = None,
        max_concurrent_verifications: int = 2,
    ) -> None:
        self.pipeline = pipeline or EvidenceVerificationPipeline()
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent_verifications))

    def _verify_sync(
        self, headline: str, article_text: str, max_claims: int
    ) -> dict[str, Any]:
        prev_max = self.pipeline.claim_extractor.max_claims
        self.pipeline.claim_extractor.max_claims = max_claims
        try:
            return self.pipeline.verify(headline, article_text).to_dict()
        finally:
            self.pipeline.claim_extractor.max_claims = prev_max

    async def verify(
        self, headline: str, article_text: str, max_claims: int = 5
    ) -> dict[str, Any]:
        async with self._semaphore:
            return await asyncio.to_thread(
                self._verify_sync, headline, article_text, max_claims
            )
