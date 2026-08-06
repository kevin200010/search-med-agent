"""
Contracts and the raw-patient-text guardrail (REQ-01, REQ-08).

Run:  python tests/search/test_contracts.py

The guardrail is tested in **both** directions, and the negative direction is
the one that matters more in practice. A validator that rejects patient prose
but also rejects "Diabetes Mellitus, Type I" fails a legitimate consult, and it
fails it loudly at CRITICAL — so a false positive is not a cosmetic problem, it
is a page at 3am for a search that should have worked.
"""
from __future__ import annotations

import logging
import sys

from harness import (  # noqa: E402
    capture_logs,
    check,
    check_eq,
    check_raises,
    run_suite,
)

from agent.search.contracts import (  # noqa: E402
    Evidence,
    QueryPlan,
    SearchIntent,
    SessionContext,
    assert_structured_term,
    evidence_drop_reason,
)
from agent.search.errors import RawPatientTextError  # noqa: E402


# Real MeSH-preferred terms that must survive validation. Each one collides
# with a naive implementation of the rules in REQ-08.
LEGITIMATE_TERMS = [
    "Migraine Disorders",
    "Diabetes Mellitus, Type I",            # roman numeral I, not the pronoun
    "Anti-Arrhythmia Agents, Class I",
    "Arnold-Chiari Malformation Type I",
    "Histocompatibility Antigens Class I",
    "Glycogen Storage Disease I",
    "Myalgic Encephalomyelitis, ME/CFS",    # "ME" the disease, not "me"
    "Alopecia Areata",
    "Pregnancy",
    "Renal Insufficiency, Chronic",
    "Glucagon-Like Peptide-1 Receptor Agonists",
]

# Patient narrative that must be refused.
RAW_PATIENT_TEXT = [
    "I have bad headaches",
    "my head hurts when I stand up",
    "bad headaches for the past three weeks",
    "headaches since last Tuesday",
    "it started about a month ago",
    "the medication helps me sleep",
    "we noticed the rash getting worse",
    "x" * 121,
]


def test_legitimate_terms_pass() -> None:
    for term in LEGITIMATE_TERMS:
        try:
            assert_structured_term("conditions", term)
        except RawPatientTextError as exc:
            raise AssertionError(
                f"false positive on a real clinical term {term!r}: {exc.reason}. "
                "A false positive fails a legitimate consult at CRITICAL."
            ) from exc
    print(f"  {len(LEGITIMATE_TERMS)} legitimate clinical terms accepted")


def test_raw_patient_text_refused() -> None:
    for term in RAW_PATIENT_TEXT:
        check_raises(
            RawPatientTextError,
            lambda t=term: assert_structured_term("conditions", t),
            f"raw patient text accepted: {term!r}",
        )
    print(f"  {len(RAW_PATIENT_TEXT)} raw-narrative strings refused")


def test_rejection_logs_critical() -> None:
    """REQ-08: on rejection, raise AND log at CRITICAL."""
    with capture_logs() as logs:
        check_raises(
            RawPatientTextError,
            lambda: SearchIntent(
                conditions=["I have had headaches for the past three weeks"],
                question_type="treatment",
                layer="assessment",
            ),
        )
    check(
        logs.has("CRITICAL", "raw patient text"),
        f"expected a CRITICAL log line, got levels={logs.levels()}",
    )
    print("  rejection logged at CRITICAL")


def test_error_type_survives_pydantic() -> None:
    """Pydantic must not re-wrap RawPatientTextError into ValidationError."""
    exc = check_raises(
        RawPatientTextError,
        lambda: SearchIntent(
            conditions=["my head hurts"], question_type="harm", layer="plan"
        ),
    )
    check_eq(exc.field, "conditions", "error should name the offending field")
    check("my head hurts" in str(exc), "error should quote the offending value")
    print("  RawPatientTextError propagates out of Pydantic intact")


def test_guardrail_covers_all_term_lists() -> None:
    """Interventions and population qualifiers are guarded too."""
    for field in ("interventions", "population_qualifiers"):
        kwargs = {
            "conditions": ["Migraine Disorders"],
            "question_type": "treatment",
            "layer": "assessment",
            field: ["I took it for the past two weeks"],
        }
        check_raises(
            RawPatientTextError,
            lambda k=kwargs: SearchIntent(**k),
            f"raw text accepted in {field}",
        )
    print("  guardrail applies to conditions, interventions and qualifiers")


def test_empty_intent_refused() -> None:
    check_raises(
        Exception,
        lambda: SearchIntent(
            conditions=[], question_type="treatment", layer="assessment"
        ),
        "an intent with no conditions and no interventions must not route",
    )
    # Interventions alone is valid — that is the Tier 4 drug-label path.
    intent = SearchIntent(
        conditions=[], interventions=["Metformin"],
        question_type="harm", layer="plan",
    )
    check_eq(intent.interventions, ["Metformin"])
    print("  empty intent refused; interventions-only intent allowed")


def test_normalized_key_semantics() -> None:
    base = dict(
        conditions=["Migraine Disorders"], question_type="treatment",
        layer="assessment", vertical="headache",
    )
    a = SearchIntent(**base)
    b = SearchIntent(**base, max_results=25)
    check_eq(a.normalized_key(), b.normalized_key(),
             "max_results must not change intent identity")

    c = SearchIntent(**{**base, "conditions": ["migraine disorders"]})
    check_eq(a.normalized_key(), c.normalized_key(), "key must be case-insensitive")

    d = SearchIntent(**{**base, "layer": "plan"})
    check(a.normalized_key() != d.normalized_key(),
          "a different layer is a different call site and must not dedupe")
    print("  normalized_key ignores max_results and case, distinguishes layer")


def test_retracted_evidence_unconstructible() -> None:
    """REQ-01: reject at the boundary; the model makes it impossible."""
    check_raises(
        Exception,
        lambda: Evidence(
            content="c", source_id="1", source_name="pubmed", source_tier=1,
            license_code="ingestible", is_retracted=True,
        ),
        "a retracted Evidence must not be constructible",
    )
    check_raises(
        Exception,
        lambda: Evidence(
            content="c", source_id="1", source_name="pubmed", source_tier=1,
            license_code="",
        ),
        "Evidence without a license_code must not be constructible",
    )
    check_eq(evidence_drop_reason(True, "ingestible"), "retracted")
    check_eq(evidence_drop_reason(False, ""), "missing license_code")
    check_eq(evidence_drop_reason(False, "ingestible"), None)
    print("  retracted / unlicensed evidence cannot be constructed")


def test_credibility_score_bounds() -> None:
    check_raises(
        Exception,
        lambda: Evidence(
            content="c", source_id="1", source_name="p", source_tier=1,
            license_code="ingestible", credibility_score=1.5,
        ),
        "out-of-range credibility_score must be refused",
    )
    print("  credibility_score bounded to [0,1]")


def test_query_plan_broadening() -> None:
    """REQ-06 no_results: drop the most specific term."""
    intent = SearchIntent(
        conditions=["Migraine Disorders", "Migraine with Aura, Chronic"],
        question_type="treatment", layer="assessment",
    )
    plan = QueryPlan(intent=intent)
    check_eq(len(plan.effective_terms()), 2, "unbroadened plan keeps all terms")

    broadened = QueryPlan(intent=intent, broaden=True)
    terms = broadened.effective_terms()
    check_eq(terms, ["Migraine Disorders"],
             "broadening should drop the more specific term")

    single = QueryPlan(
        intent=SearchIntent(conditions=["Migraine Disorders"],
                            question_type="treatment", layer="assessment"),
        broaden=True,
    )
    check_eq(len(single.effective_terms()), 1,
             "broadening must never empty the query")
    print("  QueryPlan broadening drops the most specific term, never all")


def test_session_context_requires_id() -> None:
    check_raises(
        Exception,
        lambda: SessionContext(session_id="   "),
        "an empty session_id must be refused; audit rows key on it",
    )
    print("  SessionContext requires a non-empty session_id")


TESTS = [
    test_legitimate_terms_pass,
    test_raw_patient_text_refused,
    test_rejection_logs_critical,
    test_error_type_survives_pydantic,
    test_guardrail_covers_all_term_lists,
    test_empty_intent_refused,
    test_normalized_key_semantics,
    test_retracted_evidence_unconstructible,
    test_credibility_score_bounds,
    test_query_plan_broadening,
    test_session_context_requires_id,
]

if __name__ == "__main__":
    logging.getLogger("curie.search").propagate = False
    print("contracts + raw-text guardrail (REQ-01, REQ-08)")
    sys.exit(run_suite("test_contracts", TESTS))
