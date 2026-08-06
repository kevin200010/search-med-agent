# Curie Clinical Search Client — implementation report

Implements the twelve requirements against the codebase surveyed in
`SEARCH_CLIENT_FINDINGS.md`. New code lives in [agent/search/](agent/search/)
(21 modules, ~4,700 lines) and [tests/search/](tests/search/) (~2,600 lines).

**Test status: 94 tests across 7 suites, all passing. No skips.** All five
pre-existing repository suites still pass. Every test is offline — no live HTTP,
no OpenAI key, no database service.

```
python tests/search/run_all.py
```

| Suite | Tests | Covers |
| --- | --- | --- |
| [test_contracts.py](tests/search/test_contracts.py) | 11 | REQ-01, REQ-08 |
| [test_ratelimit.py](tests/search/test_ratelimit.py) | 9 | REQ-02, REQ-12.1/12.7 |
| [test_scoring.py](tests/search/test_scoring.py) | 11 | REQ-04, REQ-07 |
| [test_router.py](tests/search/test_router.py) | 12 | REQ-03, REQ-05, REQ-06 |
| [test_adapters.py](tests/search/test_adapters.py) | 14 | REQ-01, REQ-12.4/12.5/12.6 |
| [test_audit.py](tests/search/test_audit.py) | 13 | REQ-09, REQ-12.2 |
| [test_client.py](tests/search/test_client.py) | 24 | REQ-01, REQ-05, REQ-08, REQ-10, REQ-11, REQ-12 |

---

## Requirement-by-requirement

### REQ-01 — One search client, pluggable

**Where:** [agent/search/client.py:96-580](agent/search/client.py#L96-L580);
contracts in [agent/search/contracts.py](agent/search/contracts.py); adapter
interface and registry in
[agent/search/adapters/base.py:100-408](agent/search/adapters/base.py#L100-L408);
composition root in [agent/search/wiring.py](agent/search/wiring.py).

- Constructor takes every dependency by injection
  ([client.py:99-141](agent/search/client.py#L99-L141)). No module-level
  singletons; no configuration read at import time. `SearchConfig.from_env()`
  ([config.py:373-430](agent/search/config.py#L373-L430)) is an explicit call,
  which is a deliberate correction of the import-time environment capture the
  findings recorded in `agent/ncbi.py`.
- Adapters register through `AdapterRegistry`
  ([base.py:355-400](agent/search/adapters/base.py#L355-L400)) and the client
  resolves them **by tier**, never by name.
  [test_client.py](tests/search/test_client.py) asserts by source inspection
  that `client.py` mentions no adapter class at all, so adding a source cannot
  require editing it.
- Public surface: `search()`, `health()` — plus `mark_used_in_output()`, a
  deviation recorded below.
- Sync facade: `search_sync()`
  ([client.py:296-336](agent/search/client.py#L296-L336)). **The bridge point is
  documented there**: it detects a running loop and either drives `asyncio.run`
  directly or hands the coroutine to a worker thread with its own loop,
  mirroring the existing thread bridge at `server.py:110-136`. Both paths are
  tested.
- Admission control rejects retracted or unlicensed `Evidence` **at the adapter
  boundary** ([base.py:196-250](agent/search/adapters/base.py#L196-L250)), and
  the `Evidence` model itself refuses to construct one
  ([contracts.py:296-315](agent/search/contracts.py#L296-L315)), so a retracted
  record cannot exist downstream whatever a future adapter author forgets.

### REQ-02 — Per-source search limits

**Where:** [agent/search/ratelimit.py](agent/search/ratelimit.py);
`SourceLimits` and seeds in
[config.py:39-135](agent/search/config.py#L39-L135).

- `SourceLimits` is config, not code, with all five fields from the spec. Seeds
  match the REQ-02 table: E-utilities 2.8/s without a key and 9/s with one
  (deliberately under the 3/10 ceilings — a bucket running exactly at the
  published rate still trips it under clock skew); Europe PMC 5/s with a quota;
  DynaMed pessimistic pending contract; local corpus pool-bound.
- **Token bucket**, not a sleep-based throttle
  ([ratelimit.py:78-130](agent/search/ratelimit.py#L78-L130)).
- **Topology is enforced, not advised.** `SearchConfig` refuses to construct
  with `worker_count > 1` unless the backend is Redis
  ([config.py:342-360](agent/search/config.py#L342-L360)). A Redis store with an
  atomic refill-and-consume Lua script is provided
  ([ratelimit.py:133-200](agent/search/ratelimit.py#L133-L200)).
- Daily quota in the same store, keyed to a fixed UTC day
  ([ratelimit.py:47-56](agent/search/ratelimit.py#L47-L56)); exhaustion skips
  the source and adds a degradation reason rather than blocking.
- Session budget in `SessionBudget`
  ([config.py:233-250](agent/search/config.py#L233-L250)); exhaustion returns
  what exists with `degraded=True`. **A consult is never blocked on retrieval.**

The required concurrency test is
`test_rate_holds_across_simulated_workers`. It runs the same load twice and
measures achieved rate: **per-process 98/s against a configured 20/s; shared
store 21/s.** Testing only the shared path would have passed without
demonstrating the failure the requirement warns about.

### REQ-03 — Tier routing via system instruction and tool description

**Where:** [agent/search/router.py:70-160](agent/search/router.py#L70-L160);
tool description in
[agent/search/tool.py:112-160](agent/search/tool.py#L112-L160).

Tier selection is deterministic code; the LLM contributes term extraction only.
All four rows implemented, evaluated highest-tier-first so selection and the
3 → 2 → 1 escalation order agree in direction. Tier 4 bypasses tier logic
entirely and is started **concurrently with round one**
([client.py:394-404](agent/search/client.py#L394-L404)) so it costs concurrency
rather than latency. 14 tier-selection branches are table-tested.

The tool description is reproduced verbatim, **including the negative half**,
and is verified present in the built tool.

### REQ-04 — Credibility-based search per tier

**Where:** [agent/search/scoring.py](agent/search/scoring.py); weights and
half-lives in [config.py:139-230](agent/search/config.py#L139-L230).

- Composite `0.5/0.3/0.2` exactly as specified. `ScoringConfig` validates the
  components sum to 1.0 — a composite that does not normalise makes
  `credibility_score` incomparable across calls.
- Full evidence-weight table, config-driven. Raw source strings are normalised
  onto the weight keys
  ([scoring.py:36-80](agent/search/scoring.py#L36-L80)), **most-specific-first**:
  `"Systematic Review"` must be tested before `"Review"` or every systematic
  review scores 0.15 instead of 0.90.
- Per-vertical exponential half-lives with the specified seeds. Tested: the same
  2021 paper scores 0.177 under GLP-1 and 0.610 under headache.
- All three components persisted on `score_components`, plus their weighted
  contributions and the source rank, and asserted to sum to the total.

### REQ-05 — Only one tier at the start

**Where:** `should_escalate()`
[router.py:163-215](agent/search/router.py#L163-L215); round loop
[client.py:406-470](agent/search/client.py#L406-L470).

All four predicates implemented, returning the predicate **by name** rather than
a bool. Predicate 4 (harm) is checked *first*, because it holds regardless of
how good the Tier 2/3 results look — a confident point-of-care summary is not a
substitute for the harm literature, and that is asserted directly. Escalation
walks 3 → 2 → 1, one step per round, and the firing predicate is logged at
WARNING by name.

### REQ-06 — Multi-round search, constrained

**Where:** `SearchGap` [contracts.py:381-391](agent/search/contracts.py#L381-L391);
`apply_gap()` [router.py:240-300](agent/search/router.py#L240-L300);
`QueryPlan` [contracts.py:393-425](agent/search/contracts.py#L393-L425).

All five gap types map to exactly one deterministic transformation, per the
table. The model never rewrites the query: refinements are typed fields on a
`QueryPlan`, and `test_transformation_is_deterministic` asserts the same plan
and gap always produce the same next plan — which is what makes a round-two
query reproducible from an audit row. A caller-supplied refinement is
re-validated through the REQ-08 guardrail.

### REQ-07 — Result ordering, and the keyword/sorting conflict

**Where:** [scoring.py:225-275](agent/search/scoring.py#L225-L275);
over-fetch at [client.py:385-390](agent/search/client.py#L385-L390).

The four-step sequence is implemented: over-fetch ~3× by relevance, score
locally, sort by composite, truncate. `sort=relevance` is pinned explicitly in
the E-utilities adapter with a comment explaining why, and
`test_query_is_deterministic_and_relevance_sorted` asserts `sort=date` never
appears in an outbound query.

**The required test passes**, and is set up adversarially — the source returns
the case report at rank 0 and the review at rank 1, so relevance position
favours the wrong record and only the evidence weighting can correct it:

```
sr-2019   0.6937   evidence 0.90  recency 0.479  relevance 0.50
case-2026 0.5829   evidence 0.20  recency 0.943  relevance 1.00
```

The chronological view is provided as a presentation-layer sort
([scoring.py:277-291](agent/search/scoring.py#L277-L291)) over the
already-filtered set, and is tested to reorder without changing membership.

Tie-breaks are a deterministic total order (score, evidence weight, date,
`source_id`); without one, two runs over identical evidence can return different
orderings, and an audit trail that cannot be reproduced is not an audit trail.

### REQ-08 — When to call the search tool, and what to pass

**Where:** [contracts.py:44-160](agent/search/contracts.py#L44-L160); gates in
[client.py:186-240](agent/search/client.py#L186-L240).

All three rejection rules implemented; rejection raises **and** logs at
CRITICAL. `RawPatientTextError` deliberately does not inherit `ValueError`
([errors.py:27-38](agent/search/errors.py#L27-L38)) because Pydantic v2 re-wraps
those into `ValidationError`, erasing the type exactly where it matters most.

This is the highest-value guardrail, so it is tested in **both** directions —
and the false-positive direction is the one that bites. Naive implementations of
"contains `I`" or "contains `me`" reject real MeSH headings, and a false
positive fails a legitimate consult at CRITICAL. Two carve-outs, both tested
against 11 real terms:

- Roman-numeral `I` after a classifier noun — `Diabetes Mellitus, Type I`,
  `Anti-Arrhythmia Agents, Class I`, `Arnold-Chiari Malformation Type I`.
- Capitalised `ME` is myalgic encephalomyelitis — `ME/CFS`.

The guardrail is applied to `interventions` and `population_qualifiers` as well
as `conditions` (the requirement names only the latter); the same narrative leak
lands in any of the three.

Session dedup by normalized-intent hash returns the cached result and logs at
INFO. `max_results` is excluded from the hash (asking for 5 or 15 is the same
question); `layer` is included, because REQ-08 wires two distinct call sites.

### REQ-09 — Logging: DB, tracing, and output

**9a — Database.** [agent/search/audit.py](agent/search/audit.py). All three
tables with every specified column. Writes are **synchronous before returning**
([client.py:265-268](agent/search/client.py#L265-L268)) via `asyncio.to_thread`
— awaited, not fire-and-forget. `query_string` is the exact resolved URL and is
asserted byte-identical to what was sent; credentials are stripped, and a test
asserts an API key never reaches an audit row. `used_in_output` is settable and
tested. Retrieved **content is deliberately not a column** — the trail records
provenance, and Tier 2 content is licensed text that must not be copied into a
store. An audit write failure is logged at ERROR and degrades the result rather
than failing the consult.

**9b — Tracing. This is REQ-09b's blocking condition, and it is reported as
blocked.** The requirement says to check the findings for PHI redaction
utilities first; `SEARCH_CLIENT_FINDINGS.md` §3 and §5 record that there is no
LangSmith wiring anywhere and no redaction code of any kind. So
[agent/search/tracing.py](agent/search/tracing.py) encodes the consequence
rather than working around it: **tracing is off by default, and enabling it
without a `Redactor` raises `PHIRedactionRequiredError`.** A `SearchIntent` is
patient-derived — the set of conditions, interventions and qualifiers attached
to one session is a clinical profile, and exporting it is a disclosure decision,
not an engineering convenience. `HashingRedactor` (salted, salt required) is
offered as the minimal option a human can approve. Span structure and tags are
implemented and every SDK call is defensive: a tracing outage degrades to no
traces, never to a failed consult.

**9c — Application logs.** [agent/search/observability.py](agent/search/observability.py).
This is the **first logger in the repository** (the findings record zero
`import logging`), so it defines the house style: stdlib `logging`, one
namespaced tree under `curie.search`, `key=value` tails. `configure_logging()`
is opt-in and never touches the root logger; a `NullHandler` on the package root
keeps an unconfigured application silent instead of leaking through
`lastResort`. Every level in the REQ-09c table is emitted at the specified
event. Content-bearing keys are **dropped by `kv()`** rather than left to
reviewer discipline.

### REQ-10 — Iterative search loop, latency-bounded

**Where:** `_run_tier()` [client.py:472-545](agent/search/client.py#L472-L545).

Round-one adapters run concurrently; `test_adapters_run_concurrently` proves it
(4 × 150 ms sources complete in 154 ms). Per-source timeouts come from
`SourceLimits.timeout_ms` and are additionally clamped to the remaining global
budget, so no single attempt can outlive the call. On global exhaustion,
outstanding tasks are cancelled and completed work is returned. Round two runs
only if the remaining budget exceeds the slowest expected adapter
([client.py:445-465](agent/search/client.py#L445-L465)). Proactive OAuth refresh
at 80% TTL is in [agent/search/auth.py](agent/search/auth.py), with
single-flight collapsing so N concurrent callers trigger one token request.

### REQ-11 — Allow search only when needed

**Where:** [client.py:186-240](agent/search/client.py#L186-L240).

All three gates: structural (allowed layers; intake and routing have no
representation in the `layer` literal at all, and a non-empty `conditions` or
`interventions` is required, so retrieval cannot fire before a hypothesis
exists), semantic (the tool description's negative clauses), and deduplication.
The per-session counter refuses beyond `max_searches_per_session` with
`BudgetExceededError` and a WARNING naming the upstream routing problem.

### REQ-12 — Failure modes

Every one has a test.

| # | Mode | Where tested |
| --- | --- | --- |
| 1 | NCBI 429 → jittered backoff, 3 retries, degrade | `test_429_retries_then_degrades`, `test_backoff_is_exponential_and_jittered` |
| 2 | OAuth expiry → proactive refresh at 80% TTL | `test_token_refreshes_proactively_at_80_percent_ttl` |
| 3 | Partial failure → partial result, `degraded=True` | `test_partial_failure_returns_partial_result` |
| 4 | Empty results → legitimate, not an error | `test_empty_results_are_a_clean_outcome` |
| 5 | Malformed response → validate, quarantine, degrade | `test_malformed_response_is_quarantined` |
| 6 | Retracted article → filtered at ingest **and** retrieval | `test_pubmed_parses_and_filters_retractions`, `test_retracted_evidence_filtered_at_retrieval_too` |
| 7 | Circuit breaker → open, cooldown, half-open probe | `test_breaker_opens_after_threshold`, `test_breaker_half_open_probe_and_recovery` |
| 8 | Budget exhausted mid-round → cancel, return completed | `test_latency_budget_cancels_outstanding` |

On 12.4, the tool renders an empty result as an explicit instruction to state
that no evidence was retrieved and not to supply support from prior knowledge
([tool.py:74-92](agent/search/tool.py#L74-L92)). On 12.6, both MEDLINE markers
are checked — a `Retracted Publication` type *and* a `CommentsCorrections`
entry with `RefType="RetractionIn"`; checking only the first catches the
retraction notice while letting the discredited paper through.

---

## Deviations from the spec

1. **`Optional[X]` instead of `X | None` throughout.** Forced. The venv is
   Python 3.9.6 and PEP 604 unions are a runtime `TypeError` under Pydantic v2
   even with `from __future__ import annotations`, because Pydantic evaluates
   the annotation string. Verified before any contract was written. PEP 585
   builtin generics (`list[str]`, `dict[str, float]`) are valid on 3.9 and are
   used as written.

2. **A third public method, `mark_used_in_output()`.** REQ-01 budgets for one
   method plus `health()`; REQ-09a requires a `used_in_output` column. The
   assessment layer decides what it used *after* retrieval returns, so the
   column is unsettable during `search()`. The two requirements are in direct
   tension and this resolves it in favour of the audit trail.

3. **`max_total_queries` counts logical searches, not HTTP round trips.** Found
   during integration: E-utilities spends two calls (esearch, then efetch) per
   search, so four Tier 1 sources spent 7 of a 6-query budget in round one and
   escalation became structurally unreachable — surfacing only as an
   unexplained "query budget exhausted". Audit rows still record every
   individual HTTP call, because replay needs the real request. Regression test:
   `test_query_budget_counts_logical_searches_not_round_trips`.

4. **Novel/off-label interventions short-circuit to Tier 1 ahead of the Tier 3
   check.** My first implementation evaluated Tier 3 first, so a guideline pack
   captured the intent and the Tier 1 clause never fired. A guideline pack by
   definition does not cover an off-label agent, so routing there first spends a
   round confirming the guidelines are silent. `is_novel_intervention` is
   config-driven ([router.py:80-93](agent/search/router.py#L80-L93)) — "novel or
   off-label" is a formulary fact, not derivable from code — and an empty list
   means the clause never fires, which costs a round of escalation rather than a
   wrong answer.

5. **`SearchResult` carries two added fields**, `search_call_id` and
   `cache_hit`. Without the first, a caller cannot tie a returned result to its
   audit row, which is the point of the trail.

6. **Tests are plain scripts, not pytest.** Following the repo, per the spec's
   own instruction. pytest is not installed and not a declared dependency, and
   all five existing suites run as `python tests/<name>.py`. Cassettes are JSON
   fixtures replayed through a transport seam — the recorded-file form of the
   `patch_get`/`FakeResp` pattern already in `tests/test_parsing.py`.
   [run_all.py](tests/search/run_all.py) adds the exit-code aggregation the
   findings noted was missing.

7. **`requests` on a worker thread rather than an async HTTP client.**
   [transport.py](agent/search/transport.py). `httpx` is present in the venv but
   only transitively, and is not a declared dependency; `requests` is. A
   thread-per-request via `asyncio.to_thread` gives real I/O parallelism for
   `asyncio.gather` without adding a dependency, and avoids an event-loop-bound
   client object — which matters because the sync facade can run separate calls
   on separate loops. `Transport` is an interface, so swapping to `httpx` is one
   class.

8. **Pydantic for domain models.** The spec mandates it; the repo uses stdlib
   dataclasses everywhere except FastAPI request bodies. Following the spec here
   and recording the divergence from house style.

---

## Blocked by findings

- **REQ-09b tracing is blocked on PHI redaction**, as the requirement's own
  condition anticipated. No redaction layer exists to reuse. Tracing ships
  disabled and refuses to enable without an explicit redactor. **A human must
  decide** whether trace export is permissible and under what redaction before
  this is switched on.
- **DynaMed is stubbed, tiers 1/3/4 ship.** Per the build order. The contract is
  unsigned, so [adapters/dynamed.py](agent/search/adapters/dynamed.py) contains
  the auth and request wiring but its `_parse` **raises rather than guessing** a
  response shape, and the adapter refuses to construct while disabled.
  [wiring.py](agent/search/wiring.py) registers it conditionally, so Tier 2 is
  absent from the registry and the router skips it — "ship tiers 1/3/4"
  expressed as code, not as a Tier 2 that returns nothing. Bringing it up is a
  single-method change plus a cassette.
- **The local corpus is a seam, not an index.** The findings record no vector
  store, no embeddings, no chunker and no chunk schema. Building one would mean
  inventing answers to questions a human must settle, so
  [adapters/local_corpus.py](agent/search/adapters/local_corpus.py) provides the
  `CorpusBackend` interface, the chunk schema (with `source_version` and
  `revision_date` required — a guideline is a versioned document), and an
  in-memory implementation sufficient to exercise Tier 3 routing end to end.
  Until it exists, `wiring.py` serves Tier 3 from MEDLINE guideline-type
  records.
- **No Redis available to test against.** `RedisBucketStore` and its Lua script
  are written but **unverified against a real server** — `redis` is not
  installed. The multi-worker concurrency test proves the *shared-store*
  semantics using an in-process store standing in for Redis. This must be
  validated against real Redis before any multi-worker deployment.
- **No database existed**, so SQLite from the standard library is the audit
  backend, behind an `AuditStore` interface with an explicit migration ladder.
  Adding SQLAlchemy + Alembic would have been a far larger change than the
  requirement warrants, and the DDL is plain enough to port to Postgres.
- **Breaker state is process-local**, unlike the rate limiter. Each worker
  learns independently that a source is down, so the effective failure budget is
  `threshold × workers`. Acceptable — the breaker bounds latency and each worker
  bounds its own — but it is not the same guarantee, and it is a different
  decision from the Redis-backed limiter.

---

## Open questions

1. **Trace export and PHI.** Is exporting redacted clinical terms to LangSmith
   permissible under Curie's compliance posture? If yes, is a salted hash
   sufficient, or is an internal-only sink required? Blocking for REQ-09b.
2. **Audit retention and jurisdiction.** How long must `search_calls` /
   `search_queries` / `search_evidence` be retained, under which regime
   (HIPAA?), and does the store need encryption at rest or an append-only
   guarantee? This determines whether SQLite is acceptable beyond development.
3. **Who maintains `novel_interventions`?** The Tier 1 short-circuit needs a
   formulary-owned list. Presumably the formulary layer, but the ownership and
   update path are unspecified.
4. **The local corpus.** Source, size, update cadence, licensing per document,
   chunking strategy, and embedding model. Every one is a design decision I
   deliberately did not make.
5. **DynaMed contract specifics.** Response shape, auth flow, rate limits, and
   crucially whether content is ingestible or cite-only — that determines the
   `license_code` and whether an assessment may quote it.
6. **Deployment topology.** Confirms whether Redis is needed on day one
   (constraint: `worker_count > 1` will not construct without it).
7. **Are the escalation thresholds clinically right?** `min_results=3` and
   `escalation_threshold=0.6` are the spec's seeds, and the recency *windows*
   (used by predicate 3) are mine — the spec gave half-lives but not windows.
   These should be reviewed against real consults by someone clinical.
8. **`wrong_population` and `wrong_intervention` gaps cannot fire
   automatically.** Knowing that results were adult when the patient is pregnant
   is a clinical judgement, not a property of the records. Both transformations
   are implemented and tested for a caller-supplied gap, but `should_escalate()`
   never produces them. If they should fire autonomously, that needs a detection
   signal that does not exist today — most likely the assessment layer passing
   the gap back explicitly.
9. **Session identity.** `SessionContext` takes an opaque `session_id`; whether
   Curie supplies encounter and actor identifiers, and whether they belong in
   the audit rows, is unresolved.
