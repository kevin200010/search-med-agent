"""
Exception hierarchy for the clinical search client.

The existing codebase has three unrelated exceptions inheriting straight from
builtins (``NCBIError``, ``DrugDataError``, ``CalculatorError`` — see
SEARCH_CLIENT_FINDINGS.md §8). That is fine for a tool that converts every
failure to a string, but this component has to distinguish "this source is
degraded, carry on" from "this call is invalid, stop", so it gets a real
hierarchy with a single root.

The split that matters:

* :class:`SearchClientError` — the caller did something wrong, or the component
  refuses to proceed. These propagate. :class:`RawPatientTextError` is the
  important one: it means unvalidated patient language nearly reached an
  external API.
* :class:`AdapterError` — one source failed. These are caught inside
  :class:`~agent.search.client.SearchClient`, converted to a degradation
  reason, and never fail the whole call (REQ-12.3).
"""
from __future__ import annotations

from typing import Optional


class SearchClientError(Exception):
    """Root of every error raised by the search client."""


# --------------------------------------------------------------------------- #
# Caller / validation errors — these propagate to the caller
# --------------------------------------------------------------------------- #
class InvalidIntentError(SearchClientError):
    """A SearchIntent failed validation and must not be executed.

    Deliberately *not* a subclass of ``ValueError``. Pydantic v2 catches
    ``ValueError``/``AssertionError`` raised inside a validator and re-wraps it
    as a ``ValidationError``, which would erase the specific type at exactly
    the moment it matters most — a caller (and the test suite) must be able to
    catch :class:`RawPatientTextError` precisely. Any other exception type
    propagates out of a Pydantic validator untouched, which is what we want.
    """


class RawPatientTextError(InvalidIntentError):
    """Raw patient narrative was found in a structured clinical term.

    The single highest-value guardrail in this component (REQ-08). Raised
    before any adapter is touched, and logged at CRITICAL, because reaching an
    external API with "bad headaches for three weeks" turns a MeSH search into
    a noise generator.
    """

    def __init__(self, field: str, value: str, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(
            f"raw patient text in {field}={value!r}: {reason}. "
            "Pass structured clinical terms (e.g. 'Migraine Disorders'), not "
            "patient language."
        )


class BudgetExceededError(SearchClientError):
    """A per-session limit was hit that should stop the call outright.

    Only raised for the session search counter (REQ-11). Round, query and
    latency budgets degrade rather than raise — a consult is never blocked on
    retrieval (REQ-02).
    """


# --------------------------------------------------------------------------- #
# Adapter errors — caught by the client, converted to degradation reasons
# --------------------------------------------------------------------------- #
class AdapterError(SearchClientError):
    """Base for a single source failing. Never fails the whole search."""

    def __init__(self, source: str, message: str) -> None:
        self.source = source
        super().__init__(f"[{source}] {message}")


class TransportError(AdapterError):
    """The HTTP call failed, timed out, or returned an unusable status."""

    def __init__(
        self, source: str, message: str, status: Optional[int] = None
    ) -> None:
        self.status = status
        super().__init__(source, message)


class RateLimitedError(TransportError):
    """The source answered 429, or the local limiter refused to issue a token."""


class QuotaExhaustedError(AdapterError):
    """The configured daily quota for this source is spent (REQ-02)."""


class CircuitOpenError(AdapterError):
    """The breaker for this source is open; the call was not attempted (REQ-12.7)."""


class SchemaDriftError(AdapterError):
    """A response did not match the shape this adapter knows how to parse.

    Carries the raw payload so it can be quarantined for inspection (REQ-12.5)
    rather than silently dropped.
    """

    def __init__(self, source: str, message: str, payload: str = "") -> None:
        self.payload = payload
        super().__init__(source, message)


class AuthError(AdapterError):
    """Credentials are missing, rejected, or expired and could not be refreshed."""


__all__ = [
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
    "AuthError",
]
