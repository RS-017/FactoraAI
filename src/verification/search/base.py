"""Provider-independent external search interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from src.verification.schemas import SearchQuery, SearchResultItem


class SearchStatus(str, Enum):
    """Explicit status codes for external search execution."""

    OK = "ok"
    NOT_CONFIGURED = "not_configured"
    AUTH_ERROR = "auth_error"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    PROVIDER_ERROR = "provider_error"
    EMPTY_RESULTS = "empty_results"


@dataclass(frozen=True)
class SearchResponse:
    """Outcome of executing a search query against an external provider."""

    status: SearchStatus
    provider: str
    results: tuple[SearchResultItem, ...] = ()
    error_message: str = ""


class SearchProvider(ABC):
    """Abstract base class for external search integrations."""

    provider_name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required API credentials are present."""

    @abstractmethod
    def search(self, query: SearchQuery, max_results: int = 5) -> SearchResponse:
        """Execute ``query`` and return a ``SearchResponse`` without fabricating results."""
