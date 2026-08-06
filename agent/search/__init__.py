"""
Curie clinical literature search client.

A single injected :class:`~agent.search.client.SearchClient` owns tier routing,
budgeting, rate limiting, credibility ranking, and the audit trail. Callers
construct it once and call one method::

    client = SearchClient(config, logger, db)
    result = await client.search(intent, session_ctx)      # async
    result = client.search_sync(intent, session_ctx)       # sync facade

The sync facade exists because SEARCH_CLIENT_FINDINGS.md §8 records that
everything under ``agent/`` is synchronous and that LangChain tools in this
repository must be sync and return ``str``. See
:meth:`~agent.search.client.SearchClient.search_sync` for the bridge.

Nothing in this package reads configuration or constructs a client at import
time (REQ-01).
"""
from __future__ import annotations

from .contracts import (
    Evidence,
    IssuedQuery,
    SearchGap,
    SearchIntent,
    SearchResult,
    SessionContext,
)
from .errors import (
    AdapterError,
    BudgetExceededError,
    CircuitOpenError,
    InvalidIntentError,
    QuotaExhaustedError,
    RateLimitedError,
    RawPatientTextError,
    SchemaDriftError,
    SearchClientError,
    TransportError,
)

__all__ = [
    "Evidence",
    "IssuedQuery",
    "SearchGap",
    "SearchIntent",
    "SearchResult",
    "SessionContext",
    "SearchClientError",
    "InvalidIntentError",
    "RawPatientTextError",
    "BudgetExceededError",
    "AdapterError",
    "TransportError",
    "RateLimitedError",
    "QuotaExhaustedError",
    "CircuitOpenError",
    "SchemaDriftError",
]


def __getattr__(name: str):  # pragma: no cover - thin lazy re-export
    """Expose the client lazily so importing contracts stays cheap."""
    if name in ("SearchClient", "build_default_client"):
        from . import client as _client

        return getattr(_client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
