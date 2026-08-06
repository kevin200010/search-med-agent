"""
Audit trail, tracing gate and auth refresh (REQ-09, REQ-12.2).

Run:  python tests/search/test_audit.py

The audit assertions are the medico-legal ones: a query string must be
replayable verbatim, ``used_in_output`` must distinguish what was retrieved
from what informed the assessment, and rows must exist *before* the call
returns rather than after some background task settles.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date

from harness import (  # noqa: E402
    check,
    check_eq,
    check_raises,
    quiet_logs,
    run,
    run_suite,
    temp_db_path,
)

from agent.search.audit import SqliteAuditStore  # noqa: E402
from agent.search.auth import TokenManager  # noqa: E402
from agent.search.config import AuthConfig  # noqa: E402
from agent.search.contracts import Evidence, IssuedQuery, SearchIntent  # noqa: E402
from agent.search.errors import AuthError  # noqa: E402
from agent.search.tracing import (  # noqa: E402
    HashingRedactor,
    LangSmithTracer,
    NullTracer,
    PassthroughRedactor,
    PHIRedactionRequiredError,
    build_tracer,
    summarize_evidence_for_trace,
)


def _intent() -> SearchIntent:
    return SearchIntent(
        conditions=["Migraine Disorders"],
        interventions=["Topiramate"],
        question_type="treatment",
        layer="assessment",
        vertical="headache",
    )


def _evidence(source_id: str, score: float = 0.7) -> Evidence:
    return Evidence(
        content="body",
        source_id=source_id,
        source_name="pubmed",
        source_tier=1,
        publication_type="Systematic Review",
        publication_date=date(2019, 6, 1),
        source_version="Cochrane 2019",
        license_code="ingestible",
        credibility_score=score,
        score_components={"evidence_weight": 0.9, "recency_score": 0.48},
        url=f"https://pubmed.ncbi.nlm.nih.gov/{source_id}/",
    )


def _store() -> SqliteAuditStore:
    return SqliteAuditStore(temp_db_path())


def _record(store: SqliteAuditStore, call_id: str = "call-1", **overrides):
    payload = dict(
        search_call_id=call_id,
        session_id="sess-1",
        layer="assessment",
        intent=_intent(),
        tiers_searched=[3, 1],
        rounds_executed=2,
        degraded=True,
        degradation_reasons=["europe_pmc: timeout"],
        total_latency_ms=1234,
        queries=[
            IssuedQuery(
                source_name="pubmed",
                query_string='https://eutils.ncbi.nlm.nih.gov/esearch.fcgi?term=("Migraine Disorders"[MeSH Terms])',
                http_status=200, result_count=5, latency_ms=310,
                rate_limited=False, retry_count=0, round_index=0,
            ),
            IssuedQuery(
                source_name="europe_pmc", query_string="https://ebi.ac.uk/search?query=x",
                http_status=None, result_count=0, latency_ms=6000,
                rate_limited=True, retry_count=3, round_index=1,
                error="timed out after 6000ms",
            ),
        ],
        evidence=[_evidence("30291066"), _evidence("31070001", 0.6)],
    )
    payload.update(overrides)
    run(store.record_call(**payload))
    return payload


def test_schema_migrates_and_is_idempotent() -> None:
    path = temp_db_path()
    store = SqliteAuditStore(path)
    reopened = SqliteAuditStore(path)   # must not double-apply migrations
    check(os.path.exists(path), "the database file should exist")

    rows = reopened._conn.execute(
        "SELECT version FROM schema_version ORDER BY version"
    ).fetchall()
    check_eq([r["version"] for r in rows], [1], "migrations must apply exactly once")
    run(store.aclose())
    run(reopened.aclose())
    print("  schema migrates once and survives reopening")


def test_all_three_tables_written() -> None:
    store = _store()
    _record(store)

    call = store.fetch_call("call-1")
    check(call is not None, "search_calls row missing")
    check_eq(call["session_id"], "sess-1")
    check_eq(call["rounds_executed"], 2)
    check_eq(call["degraded"], 1)
    check_eq(json.loads(call["tiers_searched"]), [3, 1])
    check_eq(json.loads(call["degradation_reasons"]), ["europe_pmc: timeout"])
    check_eq(call["total_latency_ms"], 1234)

    stored_intent = json.loads(call["intent_json"])
    check_eq(stored_intent["conditions"], ["Migraine Disorders"])
    check_eq(stored_intent["question_type"], "treatment")

    queries = store.fetch_queries("call-1")
    check_eq(len(queries), 2)
    check_eq(queries[1]["rate_limited"], 1, "rate limiting must be recorded")
    check_eq(queries[1]["retry_count"], 3)
    check_eq(queries[1]["error"], "timed out after 6000ms")

    evidence = store.fetch_evidence("call-1")
    check_eq(len(evidence), 2)
    check_eq(evidence[0]["source_id"], "30291066", "ordered by credibility")
    check_eq(evidence[0]["source_version"], "Cochrane 2019")
    check_eq(evidence[0]["license_code"], "ingestible")
    check_eq(json.loads(evidence[0]["score_components_json"])["evidence_weight"], 0.9)
    run(store.aclose())
    print("  search_calls, search_queries and search_evidence all written")


def test_query_string_is_replayable_verbatim() -> None:
    """REQ-09a: the exact string sent, so a query can be replayed months later."""
    store = _store()
    payload = _record(store)
    stored = store.fetch_queries("call-1")[0]["query_string"]
    check_eq(
        stored, payload["queries"][0].query_string,
        "the recorded query must be byte-identical to what was sent",
    )
    check("[MeSH Terms]" in stored, "the full query syntax must survive")
    run(store.aclose())
    print("  query strings persisted verbatim and replayable")


def test_used_in_output_distinguishes_retrieved_from_used() -> None:
    """The question an auditor asks."""
    store = _store()
    _record(store)

    before = store.fetch_evidence("call-1")
    check(all(r["used_in_output"] == 0 for r in before),
          "nothing is marked used until the assessment layer says so")

    updated = run(store.mark_used_in_output("call-1", ["30291066"]))
    check_eq(updated, 1, "exactly one row should be flagged")

    after = {r["source_id"]: r["used_in_output"] for r in store.fetch_evidence("call-1")}
    check_eq(after["30291066"], 1, "the cited item is marked used")
    check_eq(after["31070001"], 0, "the retrieved-but-unused item stays unmarked")
    run(store.aclose())
    print("  used_in_output separates retrieved evidence from cited evidence")


def test_evidence_content_is_not_persisted() -> None:
    """The audit trail records provenance, not licensed full text."""
    store = _store()
    _record(store)
    columns = {
        row[1]
        for row in store._conn.execute("PRAGMA table_info(search_evidence)").fetchall()
    }
    check("content" not in columns,
          "retrieved content must not be copied into the audit store; Tier 2 "
          "content is licensed and the row only needs provenance")
    check("url" in columns and "source_id" in columns,
          "provenance columns must exist so the record can be re-fetched")
    run(store.aclose())
    print("  audit stores provenance, not licensed content")


def test_failed_write_rolls_back() -> None:
    store = _store()
    _record(store, call_id="dup")
    # Re-recording the same id violates the primary key mid-transaction.
    check_raises(
        Exception,
        lambda: _record(store, call_id="dup"),
        "a duplicate call id should fail rather than half-write",
    )
    check_eq(len(store.fetch_queries("dup")), 2,
             "the rolled-back second write must not have appended query rows")
    run(store.aclose())
    print("  a failed audit write rolls back rather than half-committing")


# --------------------------------------------------------------------------- #
# Tracing gate (REQ-09b)
# --------------------------------------------------------------------------- #
def test_tracing_requires_a_redactor() -> None:
    """REQ-09b: no redaction layer exists, so tracing refuses by default."""
    exc = check_raises(
        PHIRedactionRequiredError,
        lambda: LangSmithTracer(project="curie-search"),
        "tracing without a redactor must refuse",
    )
    check("redact" in str(exc).lower(), f"the error should explain: {exc}")
    check(isinstance(build_tracer(False, "p", None), NullTracer),
          "tracing disabled should yield a NullTracer")
    check_raises(
        PHIRedactionRequiredError,
        lambda: build_tracer(True, "p", None),
        "enabling tracing with no redactor must refuse",
    )
    print("  tracing refuses to emit without a redactor")


def test_hashing_redactor() -> None:
    check_raises(ValueError, lambda: HashingRedactor(salt=""),
                 "an unsalted hash of a clinical vocabulary is reversible")

    redactor = HashingRedactor(salt="pepper")
    a = redactor.redact_term("Migraine Disorders")
    b = redactor.redact_term("migraine disorders  ")
    check_eq(a, b, "redaction should be stable across case and whitespace")
    check("Migraine" not in a, "the term must not survive redaction")
    check(a != HashingRedactor(salt="other").redact_term("Migraine Disorders"),
          "a different salt must produce a different hash")

    redacted = redactor.redact_intent(_intent())
    check("Migraine Disorders" not in json.dumps(redacted),
          "no clinical term may appear in a redacted intent")
    check_eq(redacted["question_type"], "treatment",
             "routing facts are not patient-derived and stay legible")
    check_eq(redacted["vertical"], "headache")
    print("  hashing redactor is stable, salted and term-free")


def test_passthrough_requires_acknowledgement() -> None:
    check_raises(
        PHIRedactionRequiredError,
        PassthroughRedactor,
        "sending terms verbatim must be an explicit, acknowledged choice",
    )
    redactor = PassthroughRedactor(acknowledged_internal_sink=True)
    check_eq(redactor.redact_term("Migraine Disorders"), "Migraine Disorders")
    print("  passthrough redaction requires explicit acknowledgement")


def test_trace_summary_excludes_content() -> None:
    summary = summarize_evidence_for_trace([_evidence("1")])
    blob = json.dumps(summary)
    check("body" not in blob, "retrieved content must not reach a trace span")
    check("source_id" in blob and "credibility_score" in blob,
          "identifiers and scores are what a span is for")
    print("  trace spans carry identifiers and scores, never content")


# --------------------------------------------------------------------------- #
# Auth (REQ-12.2)
# --------------------------------------------------------------------------- #
class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def test_token_refreshes_proactively_at_80_percent_ttl() -> None:
    clock = FakeClock()
    calls = {"n": 0}

    async def fetcher():
        calls["n"] += 1
        return f"token-{calls['n']}", 100.0

    manager = TokenManager("dynamed", fetcher, AuthConfig(), clock=clock)

    first = run(manager.get_token())
    check_eq(first.value, "token-1")
    check_eq(calls["n"], 1)

    clock.advance(50)                       # 50% of TTL — still fresh
    check_eq(run(manager.get_token()).value, "token-1", "should reuse at 50% TTL")
    check_eq(calls["n"], 1, "no refresh before the 80% mark")

    clock.advance(31)                       # 81% of TTL — refresh proactively
    check_eq(run(manager.get_token()).value, "token-2",
             "should refresh at 80% TTL, before expiry")
    check_eq(calls["n"], 2)
    print("  token refreshed proactively at 80% TTL, not reactively on 401")


def test_concurrent_refresh_is_single_flight() -> None:
    import asyncio

    clock = FakeClock()
    calls = {"n": 0}

    async def fetcher():
        calls["n"] += 1
        await asyncio.sleep(0.01)
        return f"token-{calls['n']}", 100.0

    manager = TokenManager("dynamed", fetcher, AuthConfig(), clock=clock)

    async def scenario():
        return await asyncio.gather(*(manager.get_token() for _ in range(8)))

    tokens = run(scenario())
    check_eq(calls["n"], 1, "8 concurrent callers must trigger exactly one refresh")
    check_eq(len({t.value for t in tokens}), 1, "all callers get the same token")
    print("  concurrent refreshes collapse to a single token request")


def test_token_fetch_failure_raises_auth_error() -> None:
    async def fetcher():
        raise RuntimeError("identity provider down")

    manager = TokenManager("dynamed", fetcher, AuthConfig())
    check_raises(AuthError, lambda: run(manager.get_token()),
                 "a failed refresh should surface as AuthError")
    print("  token fetch failure surfaces as AuthError")


TESTS = [
    test_schema_migrates_and_is_idempotent,
    test_all_three_tables_written,
    test_query_string_is_replayable_verbatim,
    test_used_in_output_distinguishes_retrieved_from_used,
    test_evidence_content_is_not_persisted,
    test_failed_write_rolls_back,
    test_tracing_requires_a_redactor,
    test_hashing_redactor,
    test_passthrough_requires_acknowledgement,
    test_trace_summary_excludes_content,
    test_token_refreshes_proactively_at_80_percent_ttl,
    test_concurrent_refresh_is_single_flight,
    test_token_fetch_failure_raises_auth_error,
]

if __name__ == "__main__":
    quiet_logs()
    print("audit trail, tracing gate, auth refresh (REQ-09, REQ-12.2)")
    sys.exit(run_suite("test_audit", TESTS))
