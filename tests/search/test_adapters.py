"""
Adapters against recorded cassettes (REQ-01, REQ-12).

Run:  python tests/search/test_adapters.py

No live calls. Every response is replayed from
``tests/search/cassettes/*.json`` through
:class:`~agent.search.transport.CassetteTransport`, and failure modes are
scripted with :class:`~agent.search.transport.SequenceTransport`.

The retraction tests are the ones to keep green. A retracted trial reaching a
physician's assessment is the worst output this component could produce, so
both MEDLINE markers and both Europe PMC markers are exercised.
"""
from __future__ import annotations

import os
import sys
from datetime import date

from harness import (  # noqa: E402
    CASSETTE_DIR,
    check,
    check_eq,
    check_raises,
    quiet_logs,
    run,
    run_suite,
)

from agent.search.adapters.base import AdapterRegistry  # noqa: E402
from agent.search.adapters.drug_label import DrugLabelAdapter  # noqa: E402
from agent.search.adapters.europepmc import EuropePmcAdapter  # noqa: E402
from agent.search.adapters.eutils import (  # noqa: E402
    build_medline_query,
    make_cochrane_adapter,
    make_landmark_adapter,
    make_pubmed_adapter,
)
from agent.search.adapters.local_corpus import (  # noqa: E402
    CorpusChunk,
    InMemoryCorpus,
    LocalCorpusAdapter,
)
from agent.search.breaker import BreakerRegistry  # noqa: E402
from agent.search.config import (  # noqa: E402
    SOURCE_DAILYMED,
    SOURCE_EUROPE_PMC,
    SOURCE_EUTILS,
    SOURCE_LOCAL_CORPUS,
    SearchConfig,
)
from agent.search.contracts import QueryPlan, SearchIntent  # noqa: E402
from agent.search.errors import SchemaDriftError, TransportError  # noqa: E402
from agent.search.ratelimit import MemoryBucketStore, RateLimiter  # noqa: E402
from agent.search.transport import (  # noqa: E402
    CassetteTransport,
    HttpResponse,
    SequenceTransport,
)

CASSETTE = os.path.join(CASSETTE_DIR, "tier1_migraine.json")


def plan(**kwargs) -> QueryPlan:
    base = dict(
        conditions=["Migraine Disorders"],
        interventions=["Topiramate"],
        question_type="treatment",
        layer="assessment",
        vertical="headache",
    )
    base.update(kwargs)
    return QueryPlan(intent=SearchIntent(**base), tier=1)


def deps(transport, source_key=SOURCE_EUTILS, config=None):
    config = config or SearchConfig()
    return dict(
        limits=config.limits_for(source_key),
        transport=transport,
        limiter=RateLimiter(MemoryBucketStore(), config.source_limits),
        breaker=BreakerRegistry(config.breaker).get(source_key),
        retry=config.retry,
    )


# --------------------------------------------------------------------------- #
# E-utilities
# --------------------------------------------------------------------------- #
def test_pubmed_parses_and_filters_retractions() -> None:
    adapter = make_pubmed_adapter(**deps(CassetteTransport(path=CASSETTE)))
    result = run(adapter.search(plan(), limit=10))

    check_eq(result.error, None, f"adapter errored: {result.error}")
    ids = sorted(e.source_id for e in result.evidence)
    check_eq(ids, ["30291066", "31070001"], "wrong records admitted")
    check_eq(
        result.dropped_retracted, 2,
        "both the Retracted Publication and the RetractionIn-marked article "
        "must be dropped",
    )

    review = next(e for e in result.evidence if e.source_id == "30291066")
    check_eq(review.publication_type, "Systematic Review")
    check_eq(review.publication_date, date(2019, 6, 1))
    check_eq(review.source_tier, 1)
    check_eq(review.license_code, "ingestible")
    check("Topiramate reduced headache frequency" in review.content,
          "structured abstract sections should be joined into content")
    check_eq(review.url, "https://pubmed.ncbi.nlm.nih.gov/30291066/")
    print("  pubmed: 2 admitted, 2 retractions dropped, fields parsed")


def test_medline_date_fallback() -> None:
    """PubDate/MedlineDate ('2022 Mar-Apr') must still yield a date."""
    adapter = make_pubmed_adapter(**deps(CassetteTransport(path=CASSETTE)))
    result = run(adapter.search(plan(), limit=10))
    guideline = next(e for e in result.evidence if e.source_id == "31070001")
    check_eq(guideline.publication_date, date(2022, 3, 1),
             "MedlineDate should parse to year and month")
    check_eq(guideline.publication_type, "Practice Guideline")
    print("  MedlineDate free-text fallback parsed to 2022-03")


def test_journal_filter_variants() -> None:
    """One class, three logical sources, distinguished by journal_filter."""
    pubmed = make_pubmed_adapter(**deps(CassetteTransport(path=CASSETTE)))
    cochrane = make_cochrane_adapter(**deps(CassetteTransport(path=CASSETTE)))
    landmark = make_landmark_adapter(**deps(CassetteTransport(path=CASSETTE)))

    check_eq(pubmed.journal_filter, "", "plain PubMed has no journal filter")
    check("Cochrane Database Syst Rev" in cochrane.journal_filter)
    check("N Engl J Med" in landmark.journal_filter)

    # Access terms differ, and that difference must reach the Evidence.
    check_eq(pubmed.default_license_code, "ingestible")
    check_eq(cochrane.default_license_code, "cite-only",
             "Cochrane full text is subscription-only")
    check_eq(landmark.default_license_code, "cite-only",
             "the landmark journals are paywalled")

    # All three share one limiter key: they are one API behind one key.
    for adapter in (pubmed, cochrane, landmark):
        check_eq(adapter.limiter_key, SOURCE_EUTILS,
                 f"{adapter.name} must share the E-utilities bucket")

    result = run(cochrane.search(plan(), limit=5))
    check(all(e.license_code == "cite-only" for e in result.evidence),
          "Cochrane records must carry the cite-only access term")
    print("  three logical sources, one bucket, distinct access terms")


def test_query_is_deterministic_and_relevance_sorted() -> None:
    """REQ-07: never sort=date at retrieval."""
    transport = CassetteTransport(path=CASSETTE)
    adapter = make_pubmed_adapter(**deps(transport))
    run(adapter.search(plan(), limit=10))

    esearch = next(q for q in transport.requests_made if "esearch" in q)
    check("sort=relevance" in esearch,
          f"retrieval must be relevance-sorted, got: {esearch}")
    check("sort=date" not in esearch,
          "sort=date would replace relevance ranking with chronology")

    query = build_medline_query(plan())
    check_eq(query, build_medline_query(plan()), "query must be deterministic")
    check("Migraine Disorders" in query and "MeSH Terms" in query)
    check("Title/Abstract" in query,
          "MeSH indexing lags for recent literature; tiab must be OR'd in")
    print("  queries deterministic and retrieved by relevance")


def test_api_key_never_reaches_the_audit_row() -> None:
    transport = CassetteTransport(path=CASSETTE)
    adapter = make_pubmed_adapter(**deps(transport), api_key="SECRET-KEY-123")
    result = run(adapter.search(plan(), limit=5))
    for query in result.queries:
        check("SECRET-KEY-123" not in query.query_string,
              "an API key must never be persisted in an audit row")
    check(result.queries, "queries should still be recorded")
    print("  credentials scrubbed from recorded query strings")


# --------------------------------------------------------------------------- #
# Failure modes (REQ-12)
# --------------------------------------------------------------------------- #
def test_429_retries_then_degrades() -> None:
    """REQ-12.1: 429 → backoff with jitter, max 3 retries, then degrade."""
    config = SearchConfig()
    config.retry.base_delay_ms = 1          # keep the test fast
    transport = SequenceTransport([HttpResponse(status=429, text="rate limited")])
    adapter = make_pubmed_adapter(**deps(transport, config=config))

    result = run(adapter.search(plan(), limit=5))
    check(result.error is not None, "persistent 429 should surface as an error")
    check("429" in result.error, f"error should name the status: {result.error}")
    check_eq(transport.calls, config.retry.max_retries + 1,
             "should attempt once then retry max_retries times")
    check(result.queries[0].rate_limited, "the audit row should record rate limiting")
    check_eq(result.queries[0].retry_count, config.retry.max_retries)
    print(f"  429 retried {config.retry.max_retries}x then degraded, audited")


def test_non_retryable_status_is_not_retried() -> None:
    """A 400 fails identically every time; retrying only spends budget."""
    config = SearchConfig()
    transport = SequenceTransport([HttpResponse(status=400, text="bad request")])
    adapter = make_pubmed_adapter(**deps(transport, config=config))

    result = run(adapter.search(plan(), limit=5))
    check(result.error is not None)
    check_eq(transport.calls, 1, "a 400 must not be retried")
    print("  400 fails fast without burning retries")


def test_malformed_response_is_quarantined() -> None:
    """REQ-12.5: schema drift is validated at the boundary and quarantined."""
    transport = CassetteTransport(
        {"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi":
            {"status": 200, "text": "<html>not json at all</html>"}}
    )
    adapter = make_pubmed_adapter(**deps(transport))
    result = run(adapter.search(plan(), limit=5))
    check(result.error is not None, "malformed JSON should degrade, not crash")
    check("shape" in result.error or "JSON" in result.error,
          f"error should identify schema drift: {result.error}")

    # And the raw payload is retained on the exception for inspection.
    exc = check_raises(
        SchemaDriftError,
        lambda: adapter._parse_articles("<not-xml"),
        "unparseable XML should raise SchemaDriftError",
    )
    check(exc.payload, "the raw payload must be quarantined for inspection")
    print("  schema drift degrades and quarantines the payload")


def test_empty_results_are_not_an_error() -> None:
    """REQ-12.4: empty is a legitimate outcome."""
    import json

    transport = CassetteTransport(
        {"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi":
            {"status": 200, "text": json.dumps({"esearchresult": {"idlist": []}})}}
    )
    adapter = make_pubmed_adapter(**deps(transport))
    result = run(adapter.search(plan(), limit=5))
    check_eq(result.error, None, "no results is not an error")
    check_eq(result.evidence, [], "empty evidence list")
    check_eq(result.queries[0].result_count, 0)
    print("  empty result set returns cleanly with a zero-count audit row")


def test_transport_exception_degrades() -> None:
    transport = SequenceTransport([TransportError("pubmed", "connection reset")])
    config = SearchConfig()
    config.retry.base_delay_ms = 1
    adapter = make_pubmed_adapter(**deps(transport, config=config))
    result = run(adapter.search(plan(), limit=5))
    check(result.error is not None, "a transport exception should degrade")
    check_eq(result.evidence, [])
    print("  transport exception degrades without raising")


# --------------------------------------------------------------------------- #
# Europe PMC
# --------------------------------------------------------------------------- #
def test_europepmc_parses_and_filters_retractions() -> None:
    adapter = EuropePmcAdapter(**deps(CassetteTransport(path=CASSETTE),
                                      SOURCE_EUROPE_PMC))
    result = run(adapter.search(plan(), limit=10))

    check_eq(result.error, None, f"adapter errored: {result.error}")
    check_eq(len(result.evidence), 1, "the retracted record must be dropped")
    check_eq(result.dropped_retracted, 1)

    item = result.evidence[0]
    check_eq(item.source_id, "33333333", "PMID preferred as the identifier")
    check_eq(item.publication_date, date(2023, 4, 12))
    check_eq(item.url, "https://doi.org/10.1000/epmc.1")
    check("CGRP antagonists" in item.content)
    print("  europe pmc: 1 admitted, 1 retraction dropped")


# --------------------------------------------------------------------------- #
# Tier 4 drug label
# --------------------------------------------------------------------------- #
def test_drug_label_adapter() -> None:
    adapter = DrugLabelAdapter(**deps(CassetteTransport(path=CASSETTE),
                                      SOURCE_DAILYMED))
    result = run(adapter.search(plan(), limit=5))

    check_eq(result.error, None, f"adapter errored: {result.error}")
    check_eq(len(result.evidence), 1)
    label = result.evidence[0]
    check_eq(label.source_tier, 4)
    check_eq(label.source_id, "abc-123-def")
    check_eq(label.source_version, "7", "the SPL version is the citable identity")
    check_eq(label.revision_date, date(2024, 1, 15))
    check("Contraindications" in label.content)
    check("Boxed warning" in label.content)
    check(label.content.index("Boxed warning") < label.content.index("Indications"),
          "safety sections must lead the label body")
    print("  drug label parsed, safety sections ordered first")


# --------------------------------------------------------------------------- #
# Local corpus
# --------------------------------------------------------------------------- #
def _corpus() -> InMemoryCorpus:
    return InMemoryCorpus([
        CorpusChunk(
            chunk_id="aan-2022-c1", document_id="aan-2022",
            content="Topiramate is established as effective for migraine prevention.",
            license_code="ingestible", source_version="AAN 2022 update",
            title="Pharmacologic treatment for episodic migraine prevention",
            revision_date=date(2022, 3, 1), publication_date=date(2022, 3, 1),
            vertical="headache", issuing_body="AAN",
            keywords=["migraine disorders", "topiramate"],
        ),
        CorpusChunk(
            chunk_id="aan-2012-c1", document_id="aan-2012",
            content="Superseded guidance on migraine prevention.",
            license_code="ingestible", source_version="AAN 2012",
            title="Older migraine prevention guidance",
            publication_date=date(2012, 1, 1), vertical="headache",
            is_superseded=True, keywords=["migraine disorders"],
        ),
        CorpusChunk(
            chunk_id="unlicensed-c1", document_id="mystery",
            content="Migraine Disorders content with no license recorded.",
            license_code="", source_version="unknown",
            vertical="headache", keywords=["migraine disorders"],
        ),
    ])


def test_local_corpus_adapter() -> None:
    adapter = LocalCorpusAdapter(
        **deps(CassetteTransport(), SOURCE_LOCAL_CORPUS), backend=_corpus()
    )
    result = run(adapter.search(plan(), limit=10))

    check_eq(result.error, None, f"adapter errored: {result.error}")
    ids = [e.source_id for e in result.evidence]
    check_eq(ids, ["aan-2022-c1"], f"only the current licensed chunk should pass: {ids}")
    check_eq(result.dropped_unlicensed, 1,
             "a chunk with no license_code must be dropped")

    item = result.evidence[0]
    check_eq(item.source_tier, 3)
    check_eq(item.source_version, "AAN 2022 update",
             "guideline version is the citable identity")
    check(item.score_components.get("similarity") is not None,
          "the corpus supplies a similarity that should reach scoring")
    check(result.queries and result.queries[0].query_string.startswith("corpus:"),
          "a corpus query must still be recorded for audit")
    print("  local corpus: superseded and unlicensed chunks dropped, version kept")


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_registry_resolves_by_tier() -> None:
    """REQ-01: adding a source must not require editing SearchClient."""
    registry = AdapterRegistry()
    pubmed = make_pubmed_adapter(**deps(CassetteTransport(path=CASSETTE)))
    epmc = EuropePmcAdapter(**deps(CassetteTransport(path=CASSETTE), SOURCE_EUROPE_PMC))
    drugs = DrugLabelAdapter(**deps(CassetteTransport(path=CASSETTE), SOURCE_DAILYMED))
    registry.register(pubmed).register(epmc).register(drugs)

    check_eq(len(registry.by_tier(1)), 2, "two tier 1 sources")
    check_eq(len(registry.by_tier(4)), 1, "one tier 4 source")
    check_eq(registry.by_tier(3), [], "no tier 3 registered")
    check_eq(registry.tiers_available(), {1, 4})
    check_eq(registry.by_name("pubmed"), pubmed)
    check_raises(ValueError, lambda: registry.register(pubmed),
                 "duplicate registration must be refused")
    print("  registry resolves adapters by tier and rejects duplicates")


TESTS = [
    test_pubmed_parses_and_filters_retractions,
    test_medline_date_fallback,
    test_journal_filter_variants,
    test_query_is_deterministic_and_relevance_sorted,
    test_api_key_never_reaches_the_audit_row,
    test_429_retries_then_degrades,
    test_non_retryable_status_is_not_retried,
    test_malformed_response_is_quarantined,
    test_empty_results_are_not_an_error,
    test_transport_exception_degrades,
    test_europepmc_parses_and_filters_retractions,
    test_drug_label_adapter,
    test_local_corpus_adapter,
    test_registry_resolves_by_tier,
]

if __name__ == "__main__":
    quiet_logs()
    print("adapters against cassettes (REQ-01, REQ-12)")
    sys.exit(run_suite("test_adapters", TESTS))
