"""
:class:`SearchClient` — the one object callers touch (REQ-01).

Construct once, inject, call::

    client = SearchClient(config, logger, db)
    result = await client.search(intent, session_ctx)
    result = client.search_sync(intent, session_ctx)   # sync facade

All tier routing, budgeting, rate limiting, ranking and logging live inside.
No caller ever touches an adapter, and no adapter is named in this module —
sources are resolved through :class:`~agent.search.adapters.base.AdapterRegistry`
by tier, so adding one never edits this file.

**The sync facade.** SEARCH_CLIENT_FINDINGS.md §8 records that everything under
``agent/`` is synchronous, that tools must be sync and return ``str``, and that
the one existing async boundary is a worker-thread bridge at ``server.py:110-136``.
:meth:`SearchClient.search_sync` uses the same shape, and for the same reason:
the caller should not have to own an event loop. It detects whether one is
already running and either drives ``asyncio.run`` directly or hands the
coroutine to a worker thread with its own loop. This is the bridge point the
requirement asks to have documented.

**Order of operations in one call**

1. three gates — structural, dedup, session counter (REQ-08, REQ-11)
2. deterministic tier selection (REQ-03)
3. round one: one tier, adapters concurrent, plus the Tier 4 drug lookup which
   bypasses tier logic entirely (REQ-03, REQ-05, REQ-10)
4. score locally, rank, truncate (REQ-04, REQ-07)
5. ``should_escalate()`` — a named predicate or nothing (REQ-05)
6. at most one more round, one tier down, driven by a named gap (REQ-06)
7. retraction filter, second pass (REQ-12.6)
8. audit rows written **synchronously before returning** (REQ-09a)
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections import OrderedDict
from datetime import date
from typing import Any, Optional

from .adapters.base import AdapterRegistry, AdapterResult
from .audit import AuditStore, NullAuditStore
from .breaker import BreakerRegistry
from .config import SearchConfig
from .contracts import (
    Evidence,
    QueryPlan,
    SearchGap,
    SearchIntent,
    SearchResult,
    SessionContext,
)
from .errors import BudgetExceededError
from .observability import get_logger, kv
from .ratelimit import BucketStore, MemoryBucketStore, RateLimiter, expected_worst_case_ms
from .router import (
    TIER_DRUG_LOOKUP,
    apply_gap,
    gap_for_predicate,
    log_escalation,
    next_tier,
    select_initial_tier,
    should_escalate,
    wants_drug_lookup,
)
from .scoring import CredibilityScorer, rank_and_truncate
from .tracing import NullTracer, Tracer, summarize_evidence_for_trace

# REQ-08: retrieval fires after a hypothesis exists, never on the raw complaint.
# Layers 1 (intake) and 2 (routing) have no representation in the `layer`
# literal at all, so the type system is the first half of this gate; the set
# below is the second half, and exists so that widening the literal later
# cannot silently open the door.
ALLOWED_SEARCH_LAYERS = frozenset({"general_diagnostic", "assessment", "plan"})

# Bound on remembered sessions, so a long-lived process cannot grow without
# limit. Eviction is oldest-first; an evicted session loses its dedup cache and
# its counter, which fails toward doing more work rather than refusing valid work.
MAX_TRACKED_SESSIONS = 2000


class _SessionState:
    """Per-session dedup cache and search counter (REQ-08, REQ-11)."""

    __slots__ = ("searches", "results_by_key")

    def __init__(self) -> None:
        self.searches = 0
        self.results_by_key: dict[str, SearchResult] = {}


class SearchClient:
    """The clinical evidence search client."""

    def __init__(
        self,
        config: SearchConfig,
        logger: Optional[logging.Logger] = None,
        db: Optional[AuditStore] = None,
        *,
        registry: Optional[AdapterRegistry] = None,
        bucket_store: Optional[BucketStore] = None,
        tracer: Optional[Tracer] = None,
        clock: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.log = logger or get_logger("client")
        self.audit = db or NullAuditStore()
        self.registry = registry or AdapterRegistry()
        self.tracer = tracer or NullTracer()
        self._now = clock or time.monotonic

        if isinstance(self.audit, NullAuditStore):
            # Running a clinical decision-support path with no medico-legal
            # record is exactly the failure a silent default would hide.
            self.log.warning(
                "SearchClient constructed with NullAuditStore %s",
                kv(detail="no audit trail will be written; test-only"),
            )

        self.buckets = bucket_store or MemoryBucketStore()
        self.limiter = RateLimiter(self.buckets, config.source_limits)
        self.breakers = BreakerRegistry(config.breaker)
        self.scorer = CredibilityScorer(config.scoring)

        self._sessions: "OrderedDict[str, _SessionState]" = OrderedDict()
        self._sessions_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Session bookkeeping
    # ------------------------------------------------------------------ #
    def _session(self, session_id: str) -> _SessionState:
        with self._sessions_lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = _SessionState()
                self._sessions[session_id] = state
                while len(self._sessions) > MAX_TRACKED_SESSIONS:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session_id)
            return state

    # ------------------------------------------------------------------ #
    # Public surface
    # ------------------------------------------------------------------ #
    async def search(
        self, intent: SearchIntent, session_ctx: SessionContext
    ) -> SearchResult:
        """Retrieve clinical evidence for one structured intent.

        Never raises for retrieval trouble — a degraded result is always
        preferable to a blocked consult (REQ-02). The one exception is
        :class:`BudgetExceededError` from the per-session search counter
        (REQ-11), which is a routing defect upstream and must stay visible.
        """
        started_wall = time.monotonic()
        search_call_id = uuid.uuid4().hex
        state = self._session(session_ctx.session_id)

        # ---- Gate 1: structural (REQ-08, REQ-11) ---------------------- #
        if intent.layer not in ALLOWED_SEARCH_LAYERS:
            raise BudgetExceededError(
                f"layer {intent.layer!r} may not perform retrieval; search is "
                "wired at the diagnostic→assessment boundary and before plan "
                "drafting only"
            )

        # ---- Gate 2: deduplication (REQ-08, REQ-11) ------------------- #
        key = intent.normalized_key()
        cached = state.results_by_key.get(key)
        if cached is not None:
            self.log.info(
                "search cache hit; identical intent already searched this session %s",
                kv(
                    session_id=session_ctx.session_id,
                    intent=intent.summary(),
                    evidence=len(cached.evidence),
                ),
            )
            return cached.model_copy(update={"cache_hit": True})

        # ---- Gate 3: per-session counter (REQ-11) --------------------- #
        if state.searches >= self.config.budget.max_searches_per_session:
            self.log.warning(
                "session search budget exhausted; refusing %s",
                kv(
                    session_id=session_ctx.session_id,
                    max_searches=self.config.budget.max_searches_per_session,
                    intent=intent.summary(),
                ),
            )
            raise BudgetExceededError(
                f"session {session_ctx.session_id} has already run "
                f"{state.searches} searches (max "
                f"{self.config.budget.max_searches_per_session}). A consult "
                "needing this many distinct evidence searches has a routing "
                "problem upstream."
            )
        state.searches += 1

        result = SearchResult(search_call_id=search_call_id)
        deadline = self._now() + (self.config.budget.max_total_latency_ms / 1000.0)

        self.log.info(
            "search initiated %s",
            kv(
                session_id=session_ctx.session_id,
                call_id=search_call_id,
                intent=intent.summary(),
                layer=intent.layer,
            ),
        )

        async with self.tracer.span(
            "search",
            session_id=session_ctx.session_id,
            vertical=intent.vertical,
            layer=intent.layer,
            inputs=self._trace_inputs(intent),
        ) as span:
            evidence = await self._run_rounds(
                intent, result, deadline, session_ctx
            )

            # REQ-12.6, filter two of two: retraction is checked again at
            # retrieval, not only at ingest. The Evidence model makes a
            # retracted item unconstructible, so this is a belt-and-braces
            # assertion over the merged set — cheap, and the one place a future
            # adapter bypassing `_admit` would be caught.
            before = len(evidence)
            evidence = [e for e in evidence if not e.is_retracted]
            if len(evidence) != before:
                result.mark_degraded("retracted evidence removed at retrieval")
                self.log.error(
                    "retracted evidence reached retrieval filter %s",
                    kv(call_id=search_call_id, dropped=before - len(evidence)),
                )

            result.evidence = rank_and_truncate(evidence, intent.max_results)
            result.total_latency_ms = int((time.monotonic() - started_wall) * 1000)

            span.set_output(
                evidence=summarize_evidence_for_trace(result.evidence),
                degraded=result.degraded,
                rounds=result.rounds_executed,
            )

        # ---- Audit, synchronously, before returning (REQ-09a) --------- #
        await self._write_audit(search_call_id, session_ctx, intent, result)

        state.results_by_key[key] = result
        self.log.info(
            "search completed %s",
            kv(
                call_id=search_call_id,
                results=len(result.evidence),
                latency_ms=result.total_latency_ms,
                degraded=result.degraded,
                rounds=result.rounds_executed,
                tiers=result.tiers_searched,
            ),
        )
        return result

    def search_sync(
        self, intent: SearchIntent, session_ctx: SessionContext
    ) -> SearchResult:
        """Synchronous facade over :meth:`search`.

        The bridge point. Two cases:

        * **No running loop** — the CLI, a script, a LangChain tool called from
          sync code. ``asyncio.run`` drives the coroutine directly.
        * **A loop is already running** — a FastAPI handler, or a LangChain
          tool invoked from inside the agent's async path. The coroutine is
          handed to a worker thread with its own loop and joined, mirroring
          ``server.py``'s existing thread bridge. Blocking the calling thread
          is intentional: the caller asked for a synchronous result.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.search(intent, session_ctx))

        box: dict[str, Any] = {}

        def _runner() -> None:
            try:
                box["result"] = asyncio.run(self.search(intent, session_ctx))
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                box["error"] = exc

        thread = threading.Thread(
            target=_runner, name="curie-search-sync", daemon=True
        )
        thread.start()
        thread.join()
        if "error" in box:
            raise box["error"]
        return box["result"]

    async def health(self) -> dict:
        """Readiness probe (REQ-01)."""
        adapters: dict[str, bool] = {}
        for adapter in self.registry.all():
            try:
                adapters[adapter.name] = await adapter.health()
            except Exception:  # noqa: BLE001 - health must never raise
                adapters[adapter.name] = False
        audit_ok = await self.audit.health()
        return {
            "ok": audit_ok and any(adapters.values()) if adapters else audit_ok,
            "adapters": adapters,
            "breakers": self.breakers.snapshot(),
            "audit": audit_ok,
            "tiers_available": sorted(self.registry.tiers_available()),
            "rate_limit_backend": self.config.rate_limit_backend,
            "worker_count": self.config.worker_count,
        }

    async def mark_used_in_output(
        self, search_call_id: str, source_ids: list[str]
    ) -> int:
        """Record which retrieved evidence actually informed the assessment.

        A third public method, which REQ-01 does not budget for. REQ-09a
        requires a ``used_in_output`` column and it cannot be set during
        :meth:`search` — the assessment layer decides what it used *after*
        retrieval returns. The two requirements are in direct tension; this
        resolves it in favour of the audit trail, and the deviation is recorded
        in the final report.
        """
        return await self.audit.mark_used_in_output(search_call_id, source_ids)

    # ------------------------------------------------------------------ #
    # Rounds
    # ------------------------------------------------------------------ #
    async def _run_rounds(
        self,
        intent: SearchIntent,
        result: SearchResult,
        deadline: float,
        session_ctx: SessionContext,
    ) -> list[Evidence]:
        available = self.registry.tiers_available() - {TIER_DRUG_LOOKUP}
        if not available:
            result.mark_degraded("no search adapters registered")
            self.log.error("no adapters registered for any searchable tier")
            return []

        tier = select_initial_tier(intent, self.config, available)
        plan = QueryPlan(intent=intent, tier=tier, round_index=0)

        # REQ-07: over-fetch by relevance, score locally, then truncate.
        fetch_limit = max(
            intent.max_results,
            int(intent.max_results * self.config.overfetch_multiplier),
        )

        collected: list[Evidence] = []
        queries_issued = 0
        drug_task: Optional[asyncio.Future] = None

        # Tier 4 bypasses tier logic entirely: a deterministic label lookup,
        # not a search, run for any intent naming an intervention (REQ-03).
        # Kicked off alongside round one rather than after it, so it costs
        # concurrency rather than latency.
        if wants_drug_lookup(intent) and TIER_DRUG_LOOKUP in self.registry.tiers_available():
            drug_task = asyncio.ensure_future(
                self._run_tier(
                    TIER_DRUG_LOOKUP, plan, fetch_limit, deadline, result
                )
            )

        for round_index in range(self.config.budget.max_rounds):
            if round_index > 0:
                self.log.warning(
                    "entering round %s",
                    kv(round=round_index + 1, tier=tier),
                )

            round_evidence, round_queries = await self._run_tier(
                tier, plan, fetch_limit, deadline, result
            )
            collected.extend(round_evidence)
            queries_issued += round_queries
            result.rounds_executed = round_index + 1
            if tier not in result.tiers_searched:
                result.tiers_searched.append(tier)

            scored = self.scorer.score_all(collected, intent.vertical)
            ranked = rank_and_truncate(scored, intent.max_results)

            # ---- can another round even run? ------------------------- #
            if result.rounds_executed >= self.config.budget.max_rounds:
                break
            if queries_issued >= self.config.budget.max_total_queries:
                result.mark_degraded("query budget exhausted")
                break

            predicate = should_escalate(
                ranked, intent, self.config, result.tiers_searched
            )
            if predicate is None:
                break

            target = next_tier(tier, available)
            if target is None:
                result.mark_degraded(
                    f"{predicate}: no lower tier available to escalate to"
                )
                break

            # REQ-10: round two runs only if the remaining budget exceeds the
            # slowest expected adapter. Otherwise skip it and mark degraded —
            # starting a round we cannot finish spends latency for nothing.
            remaining_ms = int((deadline - self._now()) * 1000)
            slowest = max(
                (
                    expected_worst_case_ms(
                        self.config.limits_for(a.limiter_key)
                    )
                    for a in self.registry.by_tier(target)
                ),
                default=0,
            )
            if remaining_ms <= slowest:
                result.mark_degraded(
                    f"{predicate}: insufficient latency budget for another round "
                    f"({remaining_ms}ms left, {slowest}ms needed)"
                )
                self.log.warning(
                    "skipping escalation round, budget too tight %s",
                    kv(predicate=predicate, remaining_ms=remaining_ms,
                       needed_ms=slowest),
                )
                break

            log_escalation(predicate, tier, target)
            gap: SearchGap = gap_for_predicate(predicate, intent)
            plan = apply_gap(plan, gap, target)
            tier = target

        if drug_task is not None:
            try:
                drug_evidence, _ = await drug_task
                collected.extend(drug_evidence)
                if TIER_DRUG_LOOKUP not in result.tiers_searched:
                    result.tiers_searched.append(TIER_DRUG_LOOKUP)
            except Exception as exc:  # noqa: BLE001 - never fails the call
                result.mark_degraded(f"tier 4 drug lookup failed: {exc}")

        return self.scorer.score_all(collected, intent.vertical)

    async def _run_tier(
        self,
        tier: int,
        plan: QueryPlan,
        limit: int,
        deadline: float,
        result: SearchResult,
    ) -> tuple[list[Evidence], int]:
        """Run every adapter for one tier concurrently (REQ-10).

        A source that times out contributes a degradation reason; it does not
        fail the call. When the global budget runs out mid-round, outstanding
        tasks are cancelled and whatever completed is returned (REQ-12.8).
        """
        adapters = self.registry.by_tier(tier)
        if not adapters:
            result.mark_degraded(f"tier {tier}: no adapters registered")
            return [], 0

        tasks = [
            asyncio.ensure_future(
                adapter.search(plan, limit, deadline, plan.round_index)
            )
            for adapter in adapters
        ]
        remaining_s = max(0.0, deadline - self._now())

        done, pending = await asyncio.wait(tasks, timeout=remaining_s)

        for task in pending:
            task.cancel()
        if pending:
            result.mark_degraded(
                f"tier {tier}: {len(pending)} source(s) cancelled, latency budget "
                "exhausted mid-round"
            )
            self.log.warning(
                "cancelled outstanding adapters at budget exhaustion %s",
                kv(tier=tier, cancelled=len(pending)),
            )
            # Let cancellation actually land before moving on.
            await asyncio.gather(*pending, return_exceptions=True)

        evidence: list[Evidence] = []
        query_count = 0
        for task in tasks:
            if not task.done() or task.cancelled():
                continue
            exc = task.exception()
            if exc is not None:
                result.mark_degraded(f"tier {tier}: {type(exc).__name__}: {exc}")
                query_count += 1
                continue
            adapter_result: AdapterResult = task.result()
            # The budget counts *logical* searches — one per source per round —
            # not HTTP round trips. E-utilities needs two calls (esearch then
            # efetch) to answer one search, so counting round trips would spend
            # a 6-query budget on a single four-source round and make a second
            # round structurally impossible. The audit trail still records every
            # HTTP call individually, because replay needs the real request.
            query_count += 1
            result.queries_issued.extend(adapter_result.queries)
            if adapter_result.error:
                result.mark_degraded(
                    f"{adapter_result.source_name}: {adapter_result.error}"
                )
            evidence.extend(adapter_result.evidence)

        if not evidence and not result.degradation_reasons:
            # An empty result is a legitimate outcome, not an error (REQ-12.4).
            # It is logged so the assessment layer's "no supporting evidence
            # retrieved" can be traced to a real, reasoned empty search.
            self.log.info(
                "tier returned no evidence %s",
                kv(tier=tier, round=plan.round_index),
            )
        return evidence, query_count

    # ------------------------------------------------------------------ #
    def _trace_inputs(self, intent: SearchIntent) -> dict:
        redactor = getattr(self.tracer, "redactor", None)
        if redactor is None:
            return {}
        return redactor.redact_intent(intent)

    async def _write_audit(
        self,
        search_call_id: str,
        session_ctx: SessionContext,
        intent: SearchIntent,
        result: SearchResult,
    ) -> None:
        try:
            await self.audit.record_call(
                search_call_id=search_call_id,
                session_id=session_ctx.session_id,
                layer=intent.layer,
                intent=intent,
                tiers_searched=result.tiers_searched,
                rounds_executed=result.rounds_executed,
                degraded=result.degraded,
                degradation_reasons=result.degradation_reasons,
                total_latency_ms=result.total_latency_ms,
                queries=result.queries_issued,
                evidence=result.evidence,
            )
        except Exception as exc:  # noqa: BLE001
            # An audit failure must be loud. It does not fail the consult —
            # the evidence is already retrieved and a physician is waiting —
            # but it is an ERROR and it degrades the result, because a search
            # with no medico-legal record is not a search anyone should rely on.
            result.mark_degraded(f"audit write failed: {exc}")
            self.log.error(
                "audit write FAILED — result has no medico-legal record %s",
                kv(call_id=search_call_id, error=str(exc)),
            )


__all__ = ["SearchClient", "ALLOWED_SEARCH_LAYERS"]
