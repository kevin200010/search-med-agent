"""
SearchClient end to end (REQ-01, REQ-05, REQ-08, REQ-10, REQ-11, REQ-12).

Run:  python tests/search/test_client.py

All external calls are mocked. Adapters are either cassette-backed or the
scripted stubs below, so the suite exercises the client's own logic —
gating, rounds, budget, concurrency, degradation, audit — rather than any
source's behaviour.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
from datetime import date

from harness import (  # noqa: E402
    CASSETTE_DIR,
    capture_logs,
    check,
    check_eq,
    check_raises,
    quiet_logs,
    run,
    run_suite,
    temp_db_path,
)

from agent.search.adapters.base import (  # noqa: E402
    AdapterRegistry,
    AdapterResult,
    EvidenceCandidate,
    SourceAdapter,
)
from agent.search.audit import SqliteAuditStore  # noqa: E402
from agent.search.breaker import BreakerRegistry  # noqa: E402
from agent.search.client import SearchClient  # noqa: E402
from agent.search.config import SearchConfig, SourceLimits  # noqa: E402
from agent.search.contracts import SearchIntent, SessionContext  # noqa: E402
from agent.search.errors import BudgetExceededError, TransportError  # noqa: E402
from agent.search.ratelimit import MemoryBucketStore, RateLimiter  # noqa: E402
from agent.search.transport import CassetteTransport  # noqa: E402

CASSETTE = os.path.join(CASSETTE_DIR, "tier1_migraine.json")


# --------------------------------------------------------------------------- #
# Scripted adapters
# --------------------------------------------------------------------------- #
class StubAdapter(SourceAdapter):
    """Returns a fixed candidate set, optionally after a delay or an error."""

    def __init__(
        self,
        name: str,
        tier: int,
        candidates=None,
        delay_s: float = 0.0,
        error=None,
        config=None,
        default_license_code: str = "ingestible",
    ) -> None:
        self.name = name
        self.limiter_key = "local_corpus"      # a permissive limit for tests
        self.tier = tier
        # Remote sources stamp one access term across every record they return
        # (all PubMed abstracts are ingestible, all Cochrane is cite-only), so
        # a blank per-record code falls back to this. The local corpus sets it
        # to "" precisely because its chunks have mixed licensing.
        self.default_license_code = default_license_code
        self._candidates = candidates or []
        self._delay = delay_s
        self._error = error
        self.calls = 0
        config = config or SearchConfig()
        super().__init__(
            limits=config.limits_for("local_corpus"),
            transport=CassetteTransport(),
            limiter=RateLimiter(MemoryBucketStore(), config.source_limits),
            breaker=BreakerRegistry(config.breaker).get(name),
            retry=config.retry,
        )

    async def fetch(self, intent, limit, deadline, round_index, result):
        self.calls += 1
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error:
            raise self._error
        from agent.search.contracts import IssuedQuery

        result.queries.append(
            IssuedQuery(
                source_name=self.name,
                query_string=f"stub:{self.name}:round{round_index}",
                http_status=200,
                result_count=len(self._candidates),
                round_index=round_index,
                tier=self.tier,
            )
        )
        return list(self._candidates)


def candidate(
    source_id: str,
    pub_type: str = "Systematic Review",
    pub_date: date = date(2024, 1, 1),
    rank: int = 0,
    license_code: str = "ingestible",
    retracted: bool = False,
) -> EvidenceCandidate:
    return EvidenceCandidate(
        content=f"content {source_id}",
        source_id=source_id,
        publication_type=pub_type,
        publication_date=pub_date,
        license_code=license_code,
        is_retracted=retracted,
        rank=rank,
    )


def make_client(adapters, config=None, audit=None, **kwargs) -> SearchClient:
    config = config or SearchConfig()
    registry = AdapterRegistry()
    for adapter in adapters:
        registry.register(adapter)
    return SearchClient(
        config,
        None,
        audit or SqliteAuditStore(temp_db_path()),
        registry=registry,
        **kwargs,
    )


def intent(**kwargs) -> SearchIntent:
    base = dict(
        conditions=["Migraine Disorders"],
        question_type="treatment",
        layer="assessment",
        vertical="headache",
        max_results=5,
    )
    base.update(kwargs)
    return SearchIntent(**base)


def ctx(session_id: str = "sess-1") -> SessionContext:
    return SessionContext(session_id=session_id)


# --------------------------------------------------------------------------- #
# Happy path and audit integration
# --------------------------------------------------------------------------- #
def test_end_to_end_writes_audit_before_returning() -> None:
    audit = SqliteAuditStore(temp_db_path())
    # Four strong, recent results: above min_results and above the credibility
    # threshold, so no escalation predicate fires and the result is clean.
    client = make_client(
        [StubAdapter("pubmed", 1, [candidate(f"a{i}", rank=i) for i in range(4)])],
        audit=audit,
    )
    result = run(client.search(intent(), ctx()))

    check_eq(len(result.evidence), 4)
    check(not result.degraded, f"unexpected degradation: {result.degradation_reasons}")
    check_eq(result.rounds_executed, 1)
    check_eq(result.tiers_searched, [1])
    check(result.search_call_id, "the result must carry its audit id")
    check(all(e.credibility_score > 0 for e in result.evidence),
          "evidence must be scored before it is returned")

    # The rows exist already — not after some background task settles.
    call = audit.fetch_call(result.search_call_id)
    check(call is not None, "audit row must exist by the time search() returns")
    check_eq(len(audit.fetch_evidence(result.search_call_id)), 4)
    check_eq(len(audit.fetch_queries(result.search_call_id)), 1)
    run(audit.aclose())
    print("  end to end: scored, ranked, audited synchronously")


def test_thin_results_with_nowhere_to_escalate_degrade() -> None:
    """Wanting to escalate and being unable to is itself worth reporting."""
    client = make_client([StubAdapter("pubmed", 1, [candidate("only")])])
    result = run(client.search(intent(), ctx()))

    check_eq(len(result.evidence), 1, "the one result is still returned")
    check(result.degraded, "a thin set that could not be improved is degraded")
    check(
        any("no lower tier" in r for r in result.degradation_reasons),
        f"the reason should say escalation was impossible: {result.degradation_reasons}",
    )
    print("  thin results with no lower tier degrade with an explicit reason")


def test_integration_per_vertical() -> None:
    """One end-to-end per vertical, all external calls mocked."""
    verticals = {
        "headache": ("Migraine Disorders", "Topiramate"),
        "derm": ("Alopecia Areata", "Minoxidil"),
        "glp1": ("Obesity", "Semaglutide"),
        "hair_loss": ("Alopecia, Androgenetic", "Finasteride"),
        "general": ("Hypertension", "Lisinopril"),
    }
    for vertical, (condition, drug) in verticals.items():
        client = make_client([
            StubAdapter("pubmed", 1, [candidate(f"{vertical}-1", rank=0)]),
            StubAdapter("dailymed", 4, [
                candidate(f"{vertical}-label", "point_of_care", date(2025, 1, 1))
            ]),
        ])
        result = run(
            client.search(
                intent(conditions=[condition], interventions=[drug],
                       vertical=vertical),
                ctx(f"sess-{vertical}"),
            )
        )
        check(result.evidence, f"{vertical}: expected evidence")
        check(4 in result.tiers_searched,
              f"{vertical}: tier 4 must run for a named intervention")
        check(any(e.source_tier == 4 for e in result.evidence),
              f"{vertical}: the drug label should be in the result set")
    print(f"  {len(verticals)} verticals routed end to end with tier 4 bypass")


# --------------------------------------------------------------------------- #
# REQ-11 — the three gates
# --------------------------------------------------------------------------- #
def test_dedup_gate_returns_cached_result() -> None:
    adapter = StubAdapter("pubmed", 1, [candidate("a")])
    client = make_client([adapter])

    first = run(client.search(intent(), ctx()))
    with capture_logs() as logs:
        second = run(client.search(intent(), ctx()))

    check_eq(adapter.calls, 1, "an identical intent must not re-issue a search")
    check(second.cache_hit, "the cached result should be flagged")
    check_eq(
        [e.source_id for e in second.evidence],
        [e.source_id for e in first.evidence],
    )
    check(logs.has("INFO", "cache hit"), "REQ-09c requires a cache-hit INFO log")

    # A different clinical question in the same session does search again.
    run(client.search(intent(conditions=["Cluster Headache"]), ctx()))
    check_eq(adapter.calls, 2, "a different intent should search")
    print("  dedup gate: identical intent cached, different intent searches")


def test_session_search_counter_refuses() -> None:
    """REQ-11: more than max_searches_per_session is a routing defect."""
    config = SearchConfig()
    config.budget.max_searches_per_session = 2
    client = make_client([StubAdapter("pubmed", 1, [candidate("a")])], config=config)

    run(client.search(intent(conditions=["Migraine Disorders"]), ctx()))
    run(client.search(intent(conditions=["Cluster Headache"]), ctx()))

    with capture_logs() as logs:
        exc = check_raises(
            BudgetExceededError,
            lambda: run(client.search(intent(conditions=["Tension Headache"]), ctx())),
            "the third search should be refused",
        )
    check("routing problem" in str(exc), f"the error should say why: {exc}")
    check(logs.has("WARNING"), "refusal must be visible at WARNING")

    # A different session is unaffected.
    run(client.search(intent(), ctx("other-session")))
    print("  session counter refuses the 3rd search, other sessions unaffected")


def test_structural_gate_rejects_disallowed_layer() -> None:
    """REQ-08: retrieval never fires from intake or routing."""
    from agent.search.client import ALLOWED_SEARCH_LAYERS

    check_eq(
        ALLOWED_SEARCH_LAYERS,
        frozenset({"general_diagnostic", "assessment", "plan"}),
        "intake and routing must have no representation",
    )
    # The literal type is the first half of the gate.
    check_raises(
        Exception,
        lambda: intent(layer="intake"),
        "an intake layer must not even be expressible",
    )
    print("  structural gate: only post-hypothesis layers can retrieve")


def test_raw_patient_text_never_reaches_an_adapter() -> None:
    """REQ-08: the highest-value guardrail, checked at the client boundary."""
    from agent.search.errors import RawPatientTextError

    adapter = StubAdapter("pubmed", 1, [candidate("a")])
    make_client([adapter])
    check_raises(
        RawPatientTextError,
        lambda: intent(conditions=["bad headaches for the past three weeks"]),
        "raw narrative must be refused before a client call is possible",
    )
    check_eq(adapter.calls, 0, "no adapter may be reached with patient prose")
    print("  raw patient text refused before any adapter is touched")


# --------------------------------------------------------------------------- #
# REQ-05 / REQ-06 — escalation
# --------------------------------------------------------------------------- #
def test_escalation_runs_second_round_one_tier_down() -> None:
    config = SearchConfig(guideline_verticals=("headache",))
    tier3 = StubAdapter("local_corpus", 3, [candidate("g1", "Practice Guideline")])
    tier2 = StubAdapter("dynamed", 2, [candidate("d1", "point_of_care")])
    tier1 = StubAdapter("pubmed", 1, [candidate("p1")])
    client = make_client([tier3, tier2, tier1], config=config)

    with capture_logs() as logs:
        result = run(client.search(intent(), ctx()))

    # Round one returns a single result, below min_results=3 → escalate 3 → 2.
    check_eq(result.rounds_executed, 2, "one escalation round should have run")
    check_eq(result.tiers_searched, [3, 2], "escalation must be 3 → 2, one step")
    check_eq(tier1.calls, 0, "tier 1 must not be reached in a single escalation")
    check(logs.has("WARNING", "insufficient_results"),
          "the firing predicate must be logged by name at WARNING")
    print("  escalation: 3 → 2 in one step, predicate logged by name")


def test_no_escalation_when_results_are_good() -> None:
    config = SearchConfig(guideline_verticals=("headache",))
    tier3 = StubAdapter("local_corpus", 3, [
        candidate(f"g{i}", "Practice Guideline", date(2024, 1, 1), rank=i)
        for i in range(4)
    ])
    tier2 = StubAdapter("dynamed", 2, [candidate("d1")])
    client = make_client([tier3, tier2], config=config)

    result = run(client.search(intent(), ctx()))
    check_eq(result.rounds_executed, 1, "good results must not escalate")
    check_eq(tier2.calls, 0, "tier 2 must not be touched")
    check_eq(result.tiers_searched, [3])
    print("  sufficient high-grade results stop after one tier")


def test_max_rounds_is_a_hard_cap() -> None:
    config = SearchConfig(guideline_verticals=("headache",))
    config.budget.max_rounds = 2
    adapters = [
        StubAdapter("local_corpus", 3, []),
        StubAdapter("dynamed", 2, []),
        StubAdapter("pubmed", 1, []),
    ]
    client = make_client(adapters, config=config)
    result = run(client.search(intent(), ctx()))

    check_eq(result.rounds_executed, 2, "must stop at max_rounds even when empty")
    check_eq(adapters[2].calls, 0, "a third round must never run")
    print("  max_rounds caps escalation regardless of result quality")


# --------------------------------------------------------------------------- #
# REQ-10 / REQ-12 — concurrency, budget, failure modes
# --------------------------------------------------------------------------- #
def test_query_budget_counts_logical_searches_not_round_trips() -> None:
    """A multi-source round must not exhaust the budget on its own.

    Regression: E-utilities spends two HTTP calls (esearch, efetch) per search.
    Counting round trips meant four Tier 1 sources spent 7 of a 6-query budget
    in round one, so escalation could never run — and the failure was silent,
    surfacing only as an unexplained "query budget exhausted".
    """
    config = SearchConfig(guideline_verticals=("headache",))

    class TwoCallAdapter(StubAdapter):
        async def fetch(self, intent, limit, deadline, round_index, result):
            from agent.search.contracts import IssuedQuery

            candidates = await StubAdapter.fetch(
                self, intent, limit, deadline, round_index, result
            )
            # A second HTTP call for the same logical search.
            result.queries.append(
                IssuedQuery(
                    source_name=self.name,
                    query_string=f"stub:{self.name}:efetch",
                    http_status=200,
                    round_index=round_index,
                    tier=self.tier,
                )
            )
            return candidates

    tier3 = [TwoCallAdapter(f"g{i}", 3, [], config=config) for i in range(4)]
    tier2 = StubAdapter("dynamed", 2, [candidate("d1")], config=config)
    client = make_client(tier3 + [tier2], config=config)

    result = run(client.search(intent(), ctx()))

    check_eq(result.rounds_executed, 2,
             "four two-call sources must not exhaust a 6-query budget in one round")
    check_eq(tier2.calls, 1, "escalation to tier 2 must still happen")
    check(
        not any("query budget" in r for r in result.degradation_reasons),
        f"the query budget should not have fired: {result.degradation_reasons}",
    )
    check(
        len(result.queries_issued) >= 8,
        "the audit trail must still record every individual HTTP call",
    )
    print("  query budget counts logical searches; audit keeps every round trip")


def test_adapters_run_concurrently() -> None:
    """REQ-10: round-one adapters run concurrently, not serially."""
    adapters = [
        StubAdapter(f"src{i}", 1, [candidate(f"s{i}")], delay_s=0.15)
        for i in range(4)
    ]
    client = make_client(adapters)

    started = time.monotonic()
    result = run(client.search(intent(), ctx()))
    elapsed = time.monotonic() - started

    check_eq(len(result.evidence), 4, "every source should contribute")
    check(
        elapsed < 0.45,
        f"4 x 150ms sources took {elapsed:.2f}s — they ran serially, not concurrently",
    )
    print(f"  4 sources x 150ms completed in {elapsed*1000:.0f}ms (concurrent)")


def test_partial_failure_returns_partial_result() -> None:
    """REQ-12.3: two of three return → partial with degraded=True."""
    client = make_client([
        StubAdapter("pubmed", 1, [candidate("a")]),
        StubAdapter("europe_pmc", 1, [candidate("b")]),
        StubAdapter("broken", 1, error=TransportError("broken", "connection reset")),
    ])
    result = run(client.search(intent(), ctx()))

    check_eq(len(result.evidence), 2, "the two healthy sources must still return")
    check(result.degraded, "a failed source must mark the result degraded")
    check(any("broken" in r for r in result.degradation_reasons),
          f"the failing source should be named: {result.degradation_reasons}")
    print("  partial failure returns partial evidence, degraded=True")


def test_latency_budget_cancels_outstanding() -> None:
    """REQ-12.8: cancel outstanding, return what completed."""
    config = SearchConfig()
    config.budget.max_total_latency_ms = 200
    fast = StubAdapter("fast", 1, [candidate("quick")], delay_s=0.01, config=config)
    slow = StubAdapter("slow", 1, [candidate("late")], delay_s=5.0, config=config)
    client = make_client([fast, slow], config=config)

    started = time.monotonic()
    result = run(client.search(intent(), ctx()))
    elapsed = time.monotonic() - started

    check(elapsed < 1.5, f"the budget should have cut this short, took {elapsed:.2f}s")
    check_eq([e.source_id for e in result.evidence], ["quick"],
             "only the completed source should contribute")
    check(result.degraded, "budget exhaustion must degrade")
    check(any("cancelled" in r for r in result.degradation_reasons),
          f"cancellation should be reported: {result.degradation_reasons}")
    print(f"  budget exhausted at {elapsed*1000:.0f}ms, slow source cancelled")


def test_empty_results_are_a_clean_outcome() -> None:
    """REQ-12.4: empty is legitimate, not an error."""
    client = make_client([StubAdapter("pubmed", 1, [])])
    result = run(client.search(intent(), ctx()))

    check_eq(result.evidence, [], "an empty evidence list is the correct outcome")
    check(result.search_call_id, "the empty search is still audited")
    print("  empty result set returns cleanly and is still audited")


def test_all_sources_failing_still_returns() -> None:
    client = make_client([
        StubAdapter("a", 1, error=TransportError("a", "down")),
        StubAdapter("b", 1, error=TransportError("b", "down")),
    ])
    result = run(client.search(intent(), ctx()))
    check_eq(result.evidence, [], "no evidence, but no exception")
    check(result.degraded)
    reasons = " | ".join(result.degradation_reasons)
    check(
        reasons.count("down") == 2 and "[a]" in reasons and "[b]" in reasons,
        f"both failing sources should be named with their cause: {reasons}",
    )
    print("  total source failure degrades rather than raising")


def test_retracted_evidence_filtered_at_retrieval_too() -> None:
    """REQ-12.6: filter at ingest and again at retrieval."""
    # default_license_code="" makes each record carry its own access term,
    # the local-corpus posture, so an unlicensed record has nothing to fall
    # back on and must be dropped.
    adapter = StubAdapter("local_corpus", 3, [
        candidate("good"),
        candidate("bad", retracted=True),
        candidate("unlicensed", license_code=""),
    ], default_license_code="")
    client = make_client([adapter])
    result = run(client.search(intent(), ctx()))

    ids = [e.source_id for e in result.evidence]
    check_eq(ids, ["good"], f"only the admissible record should survive: {ids}")
    check(all(not e.is_retracted for e in result.evidence))
    print("  retracted and unlicensed records dropped before the client returns")


def test_no_adapters_degrades_cleanly() -> None:
    client = make_client([])
    result = run(client.search(intent(), ctx()))
    check_eq(result.evidence, [])
    check(result.degraded)
    check(any("no search adapters" in r for r in result.degradation_reasons))
    print("  a client with no adapters degrades instead of crashing")


# --------------------------------------------------------------------------- #
# REQ-01 — facade
# --------------------------------------------------------------------------- #
def test_sync_facade_without_running_loop() -> None:
    client = make_client([StubAdapter("pubmed", 1, [candidate("a")])])
    result = client.search_sync(intent(), ctx())
    check_eq(len(result.evidence), 1, "the sync facade should return a result")
    print("  sync facade works with no running event loop")


def test_sync_facade_inside_running_loop() -> None:
    """The bridge case: a sync tool called from inside an async handler."""
    client = make_client([StubAdapter("pubmed", 1, [candidate("a")])])

    async def scenario():
        # Emulates server.py: sync work handed to a worker thread from a
        # coroutine, so the sync facade must not try to reuse this loop.
        return await asyncio.to_thread(client.search_sync, intent(), ctx())

    result = run(scenario())
    check_eq(len(result.evidence), 1, "the facade must bridge across loops")
    print("  sync facade bridges correctly when a loop is already running")


def test_health_reports_components() -> None:
    client = make_client([
        StubAdapter("pubmed", 1, [candidate("a")]),
        StubAdapter("dailymed", 4, [candidate("b")]),
    ])
    health = run(client.health())
    check(health["ok"], f"expected healthy, got {health}")
    check_eq(sorted(health["adapters"]), ["dailymed", "pubmed"])
    check_eq(health["tiers_available"], [1, 4])
    check_eq(health["rate_limit_backend"], "memory")
    print("  health() reports adapters, breakers, tiers and limiter topology")


def test_adding_a_source_does_not_touch_the_client() -> None:
    """REQ-01: registration is the whole integration."""
    import inspect

    from agent.search import client as client_module

    source = inspect.getsource(client_module)
    for adapter_name in (
        "EutilsAdapter", "EuropePmcAdapter", "DynamedAdapter",
        "LocalCorpusAdapter", "DrugLabelAdapter",
    ):
        check(
            adapter_name not in source,
            f"SearchClient must not name {adapter_name}; adapters are resolved "
            "through the registry so adding one never edits the client",
        )
    print("  SearchClient names no adapter; sources resolve through the registry")


def test_wiring_omits_dynamed_when_unlicensed() -> None:
    """Ship tiers 1/3/4: an unsigned contract means no Tier 2 at all."""
    from agent.search.wiring import build_registry

    config = SearchConfig(dynamed_enabled=False)
    registry, _, _ = build_registry(config, transport=CassetteTransport(path=CASSETTE))
    check("dynamed" not in registry, "DynaMed must not register while unlicensed")
    check_eq(
        sorted(registry.tiers_available()), [1, 3, 4],
        "tiers 1/3/4 should ship; tier 2 stays absent so routing skips it",
    )
    print("  unlicensed DynaMed leaves tier 2 unregistered, tiers 1/3/4 ship")


def test_dynamed_refuses_construction_while_unlicensed() -> None:
    from agent.search.adapters.dynamed import (
        DynamedAdapter,
        DynamedNotLicensedError,
    )

    config = SearchConfig()
    check_raises(
        DynamedNotLicensedError,
        lambda: DynamedAdapter(
            limits=config.limits_for("dynamed"),
            transport=CassetteTransport(),
            limiter=RateLimiter(MemoryBucketStore(), config.source_limits),
            breaker=BreakerRegistry(config.breaker).get("dynamed"),
            retry=config.retry,
            base_url=None,
            enabled=False,
        ),
        "the stub must refuse to construct without a signed contract",
    )
    print("  DynaMed adapter refuses construction while unlicensed")


TESTS = [
    test_end_to_end_writes_audit_before_returning,
    test_thin_results_with_nowhere_to_escalate_degrade,
    test_integration_per_vertical,
    test_dedup_gate_returns_cached_result,
    test_session_search_counter_refuses,
    test_structural_gate_rejects_disallowed_layer,
    test_raw_patient_text_never_reaches_an_adapter,
    test_escalation_runs_second_round_one_tier_down,
    test_no_escalation_when_results_are_good,
    test_max_rounds_is_a_hard_cap,
    test_query_budget_counts_logical_searches_not_round_trips,
    test_adapters_run_concurrently,
    test_partial_failure_returns_partial_result,
    test_latency_budget_cancels_outstanding,
    test_empty_results_are_a_clean_outcome,
    test_all_sources_failing_still_returns,
    test_retracted_evidence_filtered_at_retrieval_too,
    test_no_adapters_degrades_cleanly,
    test_sync_facade_without_running_loop,
    test_sync_facade_inside_running_loop,
    test_health_reports_components,
    test_adding_a_source_does_not_touch_the_client,
    test_wiring_omits_dynamed_when_unlicensed,
    test_dynamed_refuses_construction_while_unlicensed,
]

if __name__ == "__main__":
    quiet_logs()
    print("SearchClient end to end (REQ-01, REQ-05, REQ-08, REQ-10, REQ-11, REQ-12)")
    sys.exit(run_suite("test_client", TESTS))
