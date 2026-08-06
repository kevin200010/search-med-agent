"""
The uniform adapter interface and the guarded request path (REQ-01, REQ-12).

Every source implements :class:`SourceAdapter`. Adding one means writing a
subclass and registering it — :class:`~agent.search.client.SearchClient` is
never edited, because it resolves adapters through
:class:`AdapterRegistry` by tier (REQ-01).

Two things are deliberately implemented *here* rather than in each adapter, so
they cannot be forgotten by whoever adds the fifth source:

* **Admission control.** :meth:`SourceAdapter._admit` is the only path from a
  parsed record to an :class:`~agent.search.contracts.Evidence`. It applies the
  REQ-01 rejection rule — retracted, or missing ``license_code`` — at the
  boundary where records enter, counts each drop, and logs it. This is the
  first of the two retraction filters REQ-12.6 asks for; the second runs in the
  client before results are returned.
* **The guarded request.** :meth:`SourceAdapter._request` composes circuit
  breaker, rate limiter, per-attempt timeout, retry with jittered backoff, and
  the :class:`~agent.search.contracts.IssuedQuery` audit record. An adapter
  that calls the transport directly would bypass all five, so adapters are
  written against ``_request`` only.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from ..breaker import CircuitBreaker
from ..config import RetryConfig, SourceLimits
from ..contracts import Evidence, IssuedQuery, evidence_drop_reason
from ..errors import (
    AdapterError,
    CircuitOpenError,
    QuotaExhaustedError,
    RateLimitedError,
    SchemaDriftError,
    TransportError,
)
from ..observability import get_logger, kv
from ..ratelimit import RateLimiter, backoff_delay
from ..transport import HttpResponse, Transport, canonical_query

_log = get_logger("adapter")


@dataclass
class EvidenceCandidate:
    """A parsed record, before admission control.

    Adapters produce these; only :meth:`SourceAdapter._admit` turns one into
    :class:`Evidence`. ``publication_type`` is the *raw* source string (e.g.
    ``"Randomized Controlled Trial"``); normalisation onto scoring keys happens
    in :mod:`agent.search.scoring`, so an adapter never has to know the weight
    table.
    """

    content: str
    source_id: str
    publication_type: Optional[str] = None
    publication_date: Optional[date] = None
    revision_date: Optional[date] = None
    source_version: Optional[str] = None
    url: Optional[str] = None
    license_code: str = ""
    is_retracted: bool = False
    audience: str = "physician_only"
    # Position in the source's own relevance ordering, 0-based. Feeds the
    # relevance component of the composite score (REQ-04).
    rank: int = 0
    # Direct similarity, when the source provides one (local vector corpus).
    similarity: Optional[float] = None


@dataclass
class AdapterResult:
    """What one adapter contributes to a round."""

    source_name: str
    tier: int
    evidence: list[Evidence] = field(default_factory=list)
    queries: list[IssuedQuery] = field(default_factory=list)
    dropped_retracted: int = 0
    dropped_unlicensed: int = 0
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


class SourceAdapter(ABC):
    """One evidence source."""

    #: Canonical adapter name. Identifies this source in audit rows, logs and
    #: degradation reasons.
    name: str = ""
    #: Key used for rate limiting, quota, breaker state and ``SourceLimits``
    #: lookup. Defaults to :attr:`name`, but several adapters may share one:
    #: PubMed, Cochrane and the landmark journals are three logical sources
    #: behind a single E-utilities host and a single API key, and limiting them
    #: independently would issue three times the permitted rate against one
    #: key. Set this to the *API* identity, not the adapter identity.
    limiter_key: str = ""
    #: Tier this adapter answers for (REQ-03).
    tier: int = 1
    #: License code stamped on every record this source yields, unless the
    #: record carries its own. Empty means the adapter must supply one
    #: per-record or every record is dropped.
    default_license_code: str = ""

    def __init__(
        self,
        limits: SourceLimits,
        transport: Transport,
        limiter: RateLimiter,
        breaker: CircuitBreaker,
        retry: RetryConfig,
    ) -> None:
        if not self.name:
            raise ValueError(f"{type(self).__name__} must define a name")
        if not self.limiter_key:
            self.limiter_key = self.name
        self.limits = limits
        self.transport = transport
        self.limiter = limiter
        self.breaker = breaker
        self.retry = retry

    # ------------------------------------------------------------------ #
    # Subclass surface
    # ------------------------------------------------------------------ #
    @abstractmethod
    async def fetch(
        self,
        intent: "object",
        limit: int,
        deadline: Optional[float],
        round_index: int,
        result: AdapterResult,
    ) -> list[EvidenceCandidate]:
        """Issue queries and return parsed candidates.

        Implementations append their :class:`IssuedQuery` records to
        ``result.queries`` via :meth:`_request`, which does it for them.
        """

    async def health(self) -> bool:
        """Cheap readiness probe. Default: the breaker is not open."""
        return self.breaker.state != "open"

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    async def search(
        self,
        intent: "object",
        limit: int,
        deadline: Optional[float] = None,
        round_index: int = 0,
    ) -> AdapterResult:
        """Run this source for one round. Never raises for source failure."""
        result = AdapterResult(source_name=self.name, tier=self.tier)
        try:
            candidates = await self.fetch(
                intent, limit, deadline, round_index, result
            )
        except (
            CircuitOpenError,
            QuotaExhaustedError,
            RateLimitedError,
            SchemaDriftError,
            TransportError,
            AdapterError,
        ) as exc:
            # A source failing is a degradation, never a failed call (REQ-12.3).
            result.error = str(exc)
            _log.error("adapter failed %s", kv(source=self.name, error=str(exc)))
            return result
        except Exception as exc:  # noqa: BLE001 - one source must not fail the call
            result.error = f"{type(exc).__name__}: {exc}"
            _log.error(
                "adapter raised unexpectedly %s",
                kv(source=self.name, error=result.error),
            )
            return result

        result.evidence = self._admit(candidates, result)
        return result

    # ------------------------------------------------------------------ #
    # Admission control (REQ-01, REQ-12.6)
    # ------------------------------------------------------------------ #
    def _admit(
        self, candidates: list[EvidenceCandidate], result: AdapterResult
    ) -> list[Evidence]:
        """Convert candidates to Evidence, dropping the inadmissible."""
        admitted: list[Evidence] = []
        for candidate in candidates:
            license_code = candidate.license_code or self.default_license_code
            reason = evidence_drop_reason(candidate.is_retracted, license_code)
            if reason:
                if candidate.is_retracted:
                    result.dropped_retracted += 1
                else:
                    result.dropped_unlicensed += 1
                _log.warning(
                    "evidence dropped at adapter boundary %s",
                    kv(
                        source=self.name,
                        source_id=candidate.source_id,
                        reason=reason,
                    ),
                )
                continue

            components: dict[str, float] = {}
            if candidate.similarity is not None:
                components["similarity"] = float(candidate.similarity)

            admitted.append(
                Evidence(
                    content=candidate.content,
                    source_id=candidate.source_id,
                    source_name=self.name,
                    source_tier=self.tier,  # type: ignore[arg-type]
                    publication_type=candidate.publication_type,
                    source_version=candidate.source_version,
                    revision_date=candidate.revision_date,
                    publication_date=candidate.publication_date,
                    license_code=license_code,
                    audience=candidate.audience,  # type: ignore[arg-type]
                    is_retracted=False,
                    credibility_score=0.0,
                    score_components=components,
                    url=candidate.url,
                )
            )
        return admitted

    # ------------------------------------------------------------------ #
    # The guarded request (REQ-02, REQ-12.1, REQ-12.7, REQ-09a)
    # ------------------------------------------------------------------ #
    async def _request(
        self,
        url: str,
        params: Optional[dict],
        result: AdapterResult,
        round_index: int = 0,
        deadline: Optional[float] = None,
        headers: Optional[dict] = None,
    ) -> HttpResponse:
        """Breaker → limiter → timed GET → retry, recording an audit row."""
        query_string = canonical_query(url, params)
        issued = IssuedQuery(
            source_name=self.name,
            query_string=query_string,
            round_index=round_index,
            tier=self.tier,
        )
        result.queries.append(issued)

        started = time.monotonic()
        last_error: Optional[Exception] = None

        for attempt in range(self.retry.max_retries + 1):
            issued.retry_count = attempt

            try:
                self.breaker.allow()
            except CircuitOpenError as exc:
                issued.error = str(exc)
                issued.latency_ms = int((time.monotonic() - started) * 1000)
                raise

            try:
                await self.limiter.acquire(self.limiter_key, deadline=deadline)
            except (RateLimitedError, QuotaExhaustedError) as exc:
                issued.rate_limited = isinstance(exc, RateLimitedError)
                issued.error = str(exc)
                issued.latency_ms = int((time.monotonic() - started) * 1000)
                raise

            # Never let one attempt outlive the whole-call budget.
            timeout_ms = self.limits.timeout_ms
            if deadline is not None:
                remaining_ms = int((deadline - time.monotonic()) * 1000)
                if remaining_ms <= 0:
                    issued.error = "latency budget exhausted before request"
                    issued.latency_ms = int((time.monotonic() - started) * 1000)
                    raise TransportError(self.name, issued.error)
                timeout_ms = min(timeout_ms, remaining_ms)

            try:
                response = await self.transport.get(
                    url, params=params, timeout_ms=timeout_ms, headers=headers
                )
            except TransportError as exc:
                last_error = exc
                self.breaker.record_failure()
                issued.error = str(exc)
                if not self._should_retry(attempt, None, deadline):
                    issued.latency_ms = int((time.monotonic() - started) * 1000)
                    raise
                await self._sleep_backoff(attempt)
                continue

            issued.http_status = response.status
            if response.status == 429:
                issued.rate_limited = True
                _log.warning(
                    "source returned 429 %s",
                    kv(source=self.name, attempt=attempt, url=url),
                )

            if response.ok:
                self.breaker.record_success()
                issued.latency_ms = int((time.monotonic() - started) * 1000)
                issued.error = None
                return response

            last_error = TransportError(
                self.name, f"HTTP {response.status}", status=response.status
            )
            issued.error = f"HTTP {response.status}"
            self.breaker.record_failure()

            if not self._should_retry(attempt, response.status, deadline):
                issued.latency_ms = int((time.monotonic() - started) * 1000)
                raise last_error
            await self._sleep_backoff(attempt)

        issued.latency_ms = int((time.monotonic() - started) * 1000)
        raise last_error or TransportError(self.name, "request failed")

    def _should_retry(
        self, attempt: int, status: Optional[int], deadline: Optional[float]
    ) -> bool:
        if attempt >= self.retry.max_retries:
            return False
        if status is not None and status not in self.retry.retry_statuses:
            # A 400 fails identically every time; retrying only spends budget.
            return False
        if deadline is not None and time.monotonic() >= deadline:
            return False
        return True

    async def _sleep_backoff(self, attempt: int) -> None:
        import asyncio  # noqa: PLC0415

        delay = backoff_delay(
            attempt,
            self.retry.base_delay_ms,
            self.retry.max_delay_ms,
            self.retry.jitter_ratio,
        )
        await asyncio.sleep(delay)


# --------------------------------------------------------------------------- #
# Registry (REQ-01)
# --------------------------------------------------------------------------- #
class AdapterRegistry:
    """Adapters by name and by tier.

    The client resolves sources through this object, so registering a new
    adapter is the whole integration — no ``SearchClient`` edit, mirroring the
    ``ALL_TOOLS`` assembly pattern the existing repo already uses in
    ``agent/tools/__init__.py``.
    """

    def __init__(self) -> None:
        self._by_name: dict[str, SourceAdapter] = {}

    def register(self, adapter: SourceAdapter) -> "AdapterRegistry":
        if adapter.name in self._by_name:
            raise ValueError(f"adapter {adapter.name!r} is already registered")
        self._by_name[adapter.name] = adapter
        return self

    def by_tier(self, tier: int) -> list[SourceAdapter]:
        return [a for a in self._by_name.values() if a.tier == tier]

    def by_name(self, name: str) -> Optional[SourceAdapter]:
        return self._by_name.get(name)

    def all(self) -> list[SourceAdapter]:
        return list(self._by_name.values())

    def tiers_available(self) -> set:
        return {a.tier for a in self._by_name.values()}

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __len__(self) -> int:
        return len(self._by_name)


__all__ = [
    "EvidenceCandidate",
    "AdapterResult",
    "SourceAdapter",
    "AdapterRegistry",
]
