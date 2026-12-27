"""Configurable external search provider implementations (Tavily & Brave)."""

from __future__ import annotations

import os
from typing import Optional
from urllib.parse import urlparse

import httpx

from src.verification.schemas import SearchQuery, SearchResultItem
from src.verification.search.base import SearchProvider, SearchResponse, SearchStatus


def _extract_domain(url: str) -> str:
    return (urlparse(url).netloc or "").lower().lstrip("www.")


class TavilySearchProvider(SearchProvider):
    """Tavily Search API integration reading ``SEARCH_API_KEY`` from environment."""

    provider_name = "tavily"
    ENDPOINT = "https://api.tavily.com/search"

    def __init__(self, api_key: Optional[str] = None, timeout_seconds: float = 15.0) -> None:
        self.api_key = api_key if api_key is not None else (os.getenv("SEARCH_API_KEY") or "").strip()
        self.timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def search(self, query: SearchQuery, max_results: int = 5) -> SearchResponse:
        if not self.is_configured():
            return SearchResponse(
                status=SearchStatus.NOT_CONFIGURED,
                provider=self.provider_name,
                error_message="SEARCH_API_KEY is not configured.",
            )
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(
                    self.ENDPOINT,
                    json={
                        "api_key": self.api_key,
                        "query": query.query,
                        "max_results": max_results,
                        "search_depth": "basic",
                    },
                )
        except httpx.TimeoutException:
            return SearchResponse(
                status=SearchStatus.TIMEOUT,
                provider=self.provider_name,
                error_message="Tavily search request timed out.",
            )
        except httpx.HTTPError as exc:
            return SearchResponse(
                status=SearchStatus.PROVIDER_ERROR,
                provider=self.provider_name,
                error_message=f"HTTP error: {exc}",
            )

        if resp.status_code in (401, 403):
            return SearchResponse(
                status=SearchStatus.AUTH_ERROR,
                provider=self.provider_name,
                error_message=f"Authentication failed (HTTP {resp.status_code}).",
            )
        if resp.status_code == 429:
            return SearchResponse(
                status=SearchStatus.RATE_LIMITED,
                provider=self.provider_name,
                error_message="Tavily rate limit exceeded (HTTP 429).",
            )
        if resp.status_code >= 400:
            return SearchResponse(
                status=SearchStatus.PROVIDER_ERROR,
                provider=self.provider_name,
                error_message=f"Tavily API error (HTTP {resp.status_code}).",
            )

        try:
            data = resp.json()
        except ValueError:
            return SearchResponse(
                status=SearchStatus.PROVIDER_ERROR,
                provider=self.provider_name,
                error_message="Invalid JSON response from Tavily.",
            )

        raw_results = data.get("results") or []
        if not raw_results:
            return SearchResponse(status=SearchStatus.EMPTY_RESULTS, provider=self.provider_name)

        items = tuple(
            SearchResultItem(
                claim_id=query.claim_id,
                query_id=query.query_id,
                title=str(r.get("title") or "").strip(),
                url=str(r.get("url") or "").strip(),
                domain=_extract_domain(str(r.get("url") or "")),
                snippet=str(r.get("content") or "").strip(),
                published_date=r.get("published_date"),
                provider=self.provider_name,
            )
            for r in raw_results[:max_results]
            if r.get("url")
        )
        if not items:
            return SearchResponse(status=SearchStatus.EMPTY_RESULTS, provider=self.provider_name)
        return SearchResponse(status=SearchStatus.OK, provider=self.provider_name, results=items)


class BraveSearchProvider(SearchProvider):
    """Brave Web Search API integration reading ``SEARCH_API_KEY`` from environment."""

    provider_name = "brave"
    ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: Optional[str] = None, timeout_seconds: float = 15.0) -> None:
        self.api_key = api_key if api_key is not None else (os.getenv("SEARCH_API_KEY") or "").strip()
        self.timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def search(self, query: SearchQuery, max_results: int = 5) -> SearchResponse:
        if not self.is_configured():
            return SearchResponse(
                status=SearchStatus.NOT_CONFIGURED,
                provider=self.provider_name,
                error_message="SEARCH_API_KEY is not configured.",
            )
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.get(
                    self.ENDPOINT,
                    params={"q": query.query, "count": max_results},
                    headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"},
                )
        except httpx.TimeoutException:
            return SearchResponse(
                status=SearchStatus.TIMEOUT,
                provider=self.provider_name,
                error_message="Brave search request timed out.",
            )
        except httpx.HTTPError as exc:
            return SearchResponse(
                status=SearchStatus.PROVIDER_ERROR,
                provider=self.provider_name,
                error_message=f"HTTP error: {exc}",
            )

        if resp.status_code in (401, 403):
            return SearchResponse(
                status=SearchStatus.AUTH_ERROR,
                provider=self.provider_name,
                error_message=f"Authentication failed (HTTP {resp.status_code}).",
            )
        if resp.status_code == 429:
            return SearchResponse(
                status=SearchStatus.RATE_LIMITED,
                provider=self.provider_name,
                error_message="Brave rate limit exceeded (HTTP 429).",
            )
        if resp.status_code >= 400:
            return SearchResponse(
                status=SearchStatus.PROVIDER_ERROR,
                provider=self.provider_name,
                error_message=f"Brave API error (HTTP {resp.status_code}).",
            )

        try:
            data = resp.json()
        except ValueError:
            return SearchResponse(
                status=SearchStatus.PROVIDER_ERROR,
                provider=self.provider_name,
                error_message="Invalid JSON response from Brave.",
            )

        raw_results = (data.get("web") or {}).get("results") or []
        if not raw_results:
            return SearchResponse(status=SearchStatus.EMPTY_RESULTS, provider=self.provider_name)

        items = tuple(
            SearchResultItem(
                claim_id=query.claim_id,
                query_id=query.query_id,
                title=str(r.get("title") or "").strip(),
                url=str(r.get("url") or "").strip(),
                domain=_extract_domain(str(r.get("url") or "")),
                snippet=str(r.get("description") or "").strip(),
                published_date=r.get("age"),
                provider=self.provider_name,
            )
            for r in raw_results[:max_results]
            if r.get("url")
        )
        if not items:
            return SearchResponse(status=SearchStatus.EMPTY_RESULTS, provider=self.provider_name)
        return SearchResponse(status=SearchStatus.OK, provider=self.provider_name, results=items)


def build_search_provider(
    provider_name: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_seconds: float = 15.0,
) -> SearchProvider:
    """Instantiate the configured external search provider."""
    selected = (
        provider_name
        if provider_name is not None
        else (os.getenv("SEARCH_PROVIDER") or "tavily")
    ).strip().lower()
    if selected == "brave":
        return BraveSearchProvider(api_key=api_key, timeout_seconds=timeout_seconds)
    return TavilySearchProvider(api_key=api_key, timeout_seconds=timeout_seconds)
