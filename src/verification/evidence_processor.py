"""Evidence HTML cleaning, prompt-injection sanitization, deduplication, and syndication checks."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup

from src.verification.schemas import RetrievedEvidence

_WS_RE = re.compile(r"\s+")
_TRACKING_PARAMS = frozenset(
    {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "ref"}
)
_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions[^.\n]*[.\n]?", re.IGNORECASE),
    re.compile(r"system\s+prompt\s*:[^\n]*", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+in\s+developer\s+mode[^.\n]*[.\n]?", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(?:system|assistant|instruction)\s*>", re.IGNORECASE),
)


def canonicalize_url(url: str) -> str:
    """Normalize URL by stripping fragments, tracking query parameters, and trailing slashes."""
    parsed = urlparse(url.strip())
    filtered_q = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=False) if k.lower() not in _TRACKING_PARAMS
    ]
    clean_path = parsed.path.rstrip("/") or "/"
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower().lstrip("www."),
            clean_path,
            "",
            urlencode(filtered_q),
            "",
        )
    )


def sanitize_untrusted_text(text: str) -> str:
    """Strip embedded prompt-injection directives and normalize whitespace."""
    cleaned = text or ""
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def clean_html_to_text(raw_html: str) -> str:
    """Remove scripts, styles, nav/footer boilerplate, and sanitize untrusted HTML text."""
    soup = BeautifulSoup(raw_html or "", "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()
    raw_text = soup.get_text(separator=" ")
    return sanitize_untrusted_text(raw_text)


def segment_passages(text: str, max_words: int = 120, max_passages: int = 5) -> list[str]:
    """Split cleaned text into bounded passages suitable for ranking and NLI."""
    words = (text or "").split()
    if not words:
        return []
    passages: list[str] = []
    for start in range(0, len(words), max_words):
        chunk = " ".join(words[start : start + max_words]).strip()
        if len(chunk.split()) >= 6:
            passages.append(chunk)
        if len(passages) >= max_passages:
            break
    return passages


def deduplicate_and_flag_syndication(
    items: list[RetrievedEvidence],
) -> list[RetrievedEvidence]:
    """Deduplicate identical (claim_id, canonical_url, passage) and flag syndicated copies."""
    seen_exact: set[tuple[str, str, str]] = set()
    content_first_publisher: dict[tuple[str, str], tuple[str, str]] = {}
    output: list[RetrievedEvidence] = []

    for ev in items:
        norm_passage = _WS_RE.sub(" ", ev.passage.strip().lower())
        p_hash = hashlib.sha256(norm_passage.encode("utf-8")).hexdigest()[:16]
        exact_key = (ev.claim_id, ev.canonical_url, p_hash)
        if exact_key in seen_exact:
            continue
        seen_exact.add(exact_key)

        synd_key = (ev.claim_id, p_hash)
        if synd_key in content_first_publisher:
            first_pub, grp_id = content_first_publisher[synd_key]
            # Same normalized passage on a different domain/URL -> syndicated copy
            if ev.publisher != first_pub or ev.canonical_url != "":
                output.append(
                    replace(ev, is_syndicated_copy=True, syndication_group_id=grp_id)
                )
                continue

        grp_id = f"syn_{p_hash[:8]}"
        content_first_publisher[synd_key] = (ev.publisher, grp_id)
        output.append(replace(ev, is_syndicated_copy=False, syndication_group_id=grp_id))

    return output
