"""SSRF-safe webpage evidence retriever with snippet fallback and prompt-injection filtering."""

from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
from datetime import datetime, timezone
from typing import Callable, Optional
from urllib.parse import urljoin, urlparse

import httpx

from src.verification.evidence_processor import (
    canonicalize_url,
    clean_html_to_text,
    sanitize_untrusted_text,
    segment_passages,
)
from src.verification.schemas import RetrievedEvidence, SearchResultItem

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_ALLOWED_CONTENT_TYPES = ("text/html", "text/plain", "application/xhtml+xml")
_MAX_BYTES = 2 * 1024 * 1024  # 2 MB cap
_MAX_REDIRECTS = 3


class UnsafeDestinationError(ValueError):
    """Raised when a URL resolves to a disallowed scheme or private/loopback/link-local IP."""


def _is_ip_blocked(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(
    url: str,
    resolver: Optional[Callable[[str], list[str]]] = None,
) -> str:
    """Validate URL scheme, hostname, and resolved IP addresses against SSRF."""
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise UnsafeDestinationError(f"Disallowed URL scheme: {parsed.scheme!r}")
    if not parsed.hostname:
        raise UnsafeDestinationError("URL is missing a hostname.")

    host = parsed.hostname.strip().lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise UnsafeDestinationError(f"Blocked local hostname: {host!r}")

    # Direct IP literal check
    try:
        if _is_ip_blocked(host):
            raise UnsafeDestinationError(f"Blocked non-public IP literal: {host}")
        return url
    except ValueError:
        pass

    resolve_fn = resolver or (
        lambda h: [info[4][0] for info in socket.getaddrinfo(h, None, proto=socket.IPPROTO_TCP)]
    )
    try:
        ips = resolve_fn(host)
    except OSError as exc:
        raise UnsafeDestinationError(f"DNS resolution failed for {host!r}: {exc}") from exc

    if not ips:
        raise UnsafeDestinationError(f"No IP addresses resolved for {host!r}")
    for ip_addr in ips:
        if _is_ip_blocked(ip_addr):
            raise UnsafeDestinationError(
                f"Blocked destination {host!r} resolving to non-public IP {ip_addr}"
            )
    return url


def _stable_evidence_id(claim_id: str, canonical_url: str, passage: str) -> str:
    h = hashlib.sha256(f"{claim_id}:{canonical_url}:{passage[:200]}".encode("utf-8")).hexdigest()[:12]
    return f"ev_{h}"


class EvidenceRetriever:
    """Retrieves webpage content safely, falling back explicitly to search snippets."""

    def __init__(
        self,
        timeout_seconds: float = 15.0,
        max_bytes: int = _MAX_BYTES,
        resolver: Optional[Callable[[str], list[str]]] = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.resolver = resolver

    def _fetch_with_redirect_validation(self, url: str) -> tuple[str, str, str]:
        """Fetch URL manually validating every redirect hop against SSRF."""
        current_url = url
        with httpx.Client(timeout=self.timeout_seconds, follow_redirects=False) as client:
            for _ in range(_MAX_REDIRECTS + 1):
                validate_public_url(current_url, resolver=self.resolver)
                resp = client.get(
                    current_url,
                    headers={"User-Agent": "FactoraAI-ResearchVerifier/1.0"},
                )
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if not loc:
                        raise ValueError("Redirect response missing Location header.")
                    current_url = urljoin(current_url, loc)
                    continue

                if resp.status_code >= 400:
                    raise ValueError(f"HTTP {resp.status_code} fetching {current_url}")

                ctype = (resp.headers.get("content-type") or "").lower()
                if not any(allowed in ctype for allowed in _ALLOWED_CONTENT_TYPES):
                    raise ValueError(f"Unsupported content-type {ctype!r}")

                content = resp.content[: self.max_bytes]
                text = content.decode(resp.encoding or "utf-8", errors="replace")
                return current_url, ctype, text

        raise ValueError("Exceeded maximum redirect hops.")

    def retrieve(self, item: SearchResultItem) -> list[RetrievedEvidence]:
        """Retrieve passages for a single ``SearchResultItem`` with explicit fallback."""
        now_iso = datetime.now(timezone.utc).isoformat()
        canon_url = canonicalize_url(item.url)

        try:
            final_url, ctype, raw_body = self._fetch_with_redirect_validation(item.url)
            canon_final = canonicalize_url(final_url)
            cleaned = clean_html_to_text(raw_body) if "html" in ctype else sanitize_untrusted_text(raw_body)
            passages = segment_passages(cleaned, max_passages=3)
            if passages:
                return [
                    RetrievedEvidence(
                        evidence_id=_stable_evidence_id(item.claim_id, canon_final, p),
                        claim_id=item.claim_id,
                        source_title=item.title,
                        publisher=item.domain,
                        original_url=final_url,
                        canonical_url=canon_final,
                        publication_date=item.published_date,
                        retrieval_timestamp=now_iso,
                        passage=p,
                        retrieval_method="http_full_page",
                        content_status="full_text_retrieved",
                    )
                    for p in passages
                ]
        except Exception as exc:
            # Explicit fallback to search snippet if available (never claim full retrieval)
            snippet = sanitize_untrusted_text(item.snippet or "")
            if snippet:
                return [
                    RetrievedEvidence(
                        evidence_id=_stable_evidence_id(item.claim_id, canon_url, snippet),
                        claim_id=item.claim_id,
                        source_title=item.title,
                        publisher=item.domain,
                        original_url=item.url,
                        canonical_url=canon_url,
                        publication_date=item.published_date,
                        retrieval_timestamp=now_iso,
                        passage=snippet,
                        retrieval_method="search_snippet_only",
                        content_status=f"snippet_only_fallback ({type(exc).__name__})",
                    )
                ]
            return []

        snippet = sanitize_untrusted_text(item.snippet or "")
        if not snippet:
            return []
        return [
            RetrievedEvidence(
                evidence_id=_stable_evidence_id(item.claim_id, canon_url, snippet),
                claim_id=item.claim_id,
                source_title=item.title,
                publisher=item.domain,
                original_url=item.url,
                canonical_url=canon_url,
                publication_date=item.published_date,
                retrieval_timestamp=now_iso,
                passage=snippet,
                retrieval_method="search_snippet_only",
                content_status="snippet_only_empty_page",
            )
        ]
