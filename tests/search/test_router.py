"""
Tier routing, escalation predicates and gap transformations
(REQ-03, REQ-05, REQ-06).

Run:  python tests/search/test_router.py

Table-driven across every tier-selection and escalation branch, because these
are the decisions a physician-facing system is judged on and each branch is one
line of code that is easy to get subtly wrong.
"""
from __future__ import annotations

import sys
from datetime import date

from harness import capture_logs, check, check_eq, quiet_logs, run_suite  # noqa: E402

from agent.search.config import SearchConfig  # noqa: E402
from agent.search.contracts import (  # noqa: E402
    Evidence,
    QueryPlan,
    SearchGap,
    SearchIntent,
)
from agent.search.router import (  # noqa: E402
    STRONG_DESIGN_FILTER,
    apply_gap,
    gap_for_predicate,
    next_tier,
    select_initial_tier,
    should_escalate,
    wants_drug_lookup,
)

AS_OF = date(2026, 8, 5)
ALL_TIERS = {1, 2, 3}


def intent(**kwargs) -> SearchIntent:
    base = dict(
        conditions=["Migraine Disorders"],
        question_type="treatment",
        layer="assessment",
        vertical="headache",
    )
    base.update(kwargs)
    return SearchIntent(**base)


def evidence(score: float, pub: date = date(2024, 1, 1), tier: int = 1) -> Evidence:
    return Evidence(
        content="c",
        source_id=f"e{score}-{pub}",
        source_name="pubmed",
        source_tier=tier,
        publication_type="Randomized Controlled Trial",
        publication_date=pub,
        license_code="ingestible",
        credibility_score=score,
    )


# --------------------------------------------------------------------------- #
# REQ-03 — tier selection
# --------------------------------------------------------------------------- #
def test_initial_tier_selection_table() -> None:
    with_pack = SearchConfig(guideline_verticals=("headache", "derm"))
    no_pack = SearchConfig(guideline_verticals=())

    cases = [
        # (label, config, intent kwargs, available tiers, expected tier)
        ("treatment + guideline pack -> tier 3",
         with_pack, dict(question_type="treatment", vertical="headache"), ALL_TIERS, 3),
        ("diagnosis + guideline pack -> tier 3",
         with_pack, dict(question_type="diagnosis", vertical="headache"), ALL_TIERS, 3),
        ("treatment, vertical has no pack -> tier 2 (assessment layer)",
         with_pack, dict(question_type="treatment", vertical="glp1"), ALL_TIERS, 2),
        ("no packs configured at all -> tier 2",
         no_pack, dict(question_type="treatment"), ALL_TIERS, 2),
        ("assessment layer, no pack -> tier 2",
         no_pack, dict(layer="assessment"), ALL_TIERS, 2),
        ("plan layer, no pack -> tier 2",
         no_pack, dict(layer="plan"), ALL_TIERS, 2),
        ("general_diagnostic, no pack -> tier 1",
         no_pack, dict(layer="general_diagnostic"), ALL_TIERS, 1),
        ("harm question short-circuits to tier 1",
         with_pack, dict(question_type="harm", vertical="headache"), ALL_TIERS, 1),
        ("harm question beats the assessment layer too",
         no_pack, dict(question_type="harm", layer="plan"), ALL_TIERS, 1),
        ("prognosis at plan layer -> tier 2",
         no_pack, dict(question_type="prognosis", layer="plan"), ALL_TIERS, 2),
        ("background at general_diagnostic -> tier 1",
         no_pack, dict(question_type="background", layer="general_diagnostic"),
         ALL_TIERS, 1),
        # Availability gating: tier 2 absent is the shipped 1/3/4 topology.
        ("tier 2 unavailable (no DynaMed) -> tier 1",
         no_pack, dict(layer="assessment"), {1, 3}, 1),
        ("tier 3 unavailable, pack configured -> tier 2",
         with_pack, dict(question_type="treatment", vertical="headache"), {1, 2}, 2),
        ("only tier 1 registered -> tier 1",
         with_pack, dict(question_type="treatment", vertical="headache"), {1}, 1),
    ]

    for label, config, kwargs, tiers, expected in cases:
        actual = select_initial_tier(intent(**kwargs), config, tiers)
        check_eq(actual, expected, label)
    print(f"  {len(cases)} tier-selection branches correct")


def test_novel_intervention_routes_to_tier1() -> None:
    """REQ-03: a novel or off-label agent goes to primary literature."""
    config = SearchConfig(
        guideline_verticals=("headache",), novel_interventions=("Rimegepant",)
    )
    routine = intent(interventions=["Topiramate"])
    novel = intent(interventions=["Rimegepant"])

    check_eq(select_initial_tier(routine, config, ALL_TIERS), 3,
             "a routine agent should still use the guideline pack")
    check_eq(select_initial_tier(novel, config, ALL_TIERS), 1,
             "a novel agent should short-circuit to primary literature")
    print("  novel/off-label intervention routes to tier 1")


def test_tier4_bypasses_tier_logic() -> None:
    """REQ-03: Tier 4 runs for any intent naming an intervention."""
    check(wants_drug_lookup(intent(interventions=["Topiramate"])),
          "an intent with an intervention wants the label lookup")
    check(not wants_drug_lookup(intent(interventions=[])),
          "no intervention, no label lookup")
    # It is independent of question_type and layer entirely.
    for question_type in ("treatment", "diagnosis", "prognosis", "harm", "background"):
        check(
            wants_drug_lookup(intent(question_type=question_type,
                                     interventions=["Metformin"])),
            f"tier 4 should run regardless of question_type={question_type}",
        )
    print("  tier 4 bypasses tier logic for any named intervention")


def test_escalation_order_is_3_2_1_one_step() -> None:
    check_eq(next_tier(3, ALL_TIERS), 2)
    check_eq(next_tier(2, ALL_TIERS), 1)
    check_eq(next_tier(1, ALL_TIERS), None, "tier 1 is the floor")
    # Never skips more than one available tier, but does skip unregistered ones.
    check_eq(next_tier(3, {1, 3}), 1, "tier 2 unregistered, so 3 -> 1")
    check_eq(next_tier(3, {3}), None, "nothing below 3 registered")
    print("  escalation walks 3 -> 2 -> 1, one available step at a time")


# --------------------------------------------------------------------------- #
# REQ-05 — escalation predicates
# --------------------------------------------------------------------------- #
def test_escalation_predicates_table() -> None:
    config = SearchConfig()
    good = [evidence(0.8, date(2024, 1, 1)) for _ in range(4)]

    cases = [
        ("enough good recent results -> no escalation",
         good, intent(), [3], None),
        ("too few results",
         good[:2], intent(), [3], "insufficient_results"),
        ("no results at all",
         [], intent(), [3], "insufficient_results"),
        ("top score below threshold",
         [evidence(0.4) for _ in range(4)], intent(), [3], "low_credibility"),
        ("everything outside the recency window",
         [evidence(0.8, date(1990, 1, 1)) for _ in range(4)],
         intent(), [3], "stale_evidence"),
        ("harm question with no tier 1 searched",
         good, intent(question_type="harm"), [2], "harm_without_primary_literature"),
        ("harm question, tier 1 already searched -> satisfied",
         good, intent(question_type="harm"), [1], None),
    ]

    for label, ev, itn, searched, expected in cases:
        actual = should_escalate(ev, itn, config, searched, AS_OF)
        check_eq(actual, expected, label)
    print(f"  {len(cases)} escalation predicates correct")


def test_harm_predicate_precedes_quality_checks() -> None:
    """A confident Tier 2 answer still does not satisfy a harm question."""
    config = SearchConfig()
    excellent = [evidence(0.95, date(2026, 1, 1)) for _ in range(10)]
    check_eq(
        should_escalate(excellent, intent(question_type="harm"), config, [2], AS_OF),
        "harm_without_primary_literature",
        "harm must escalate even when the existing evidence looks excellent",
    )
    print("  harm predicate outranks result-quality predicates")


def test_stale_uses_per_vertical_window() -> None:
    """A 2019 paper is current for headache and stale for GLP-1."""
    config = SearchConfig()
    ev = [evidence(0.8, date(2019, 1, 1)) for _ in range(4)]
    check_eq(should_escalate(ev, intent(vertical="headache"), config, [3], AS_OF), None,
             "2019 is inside the 12-year headache window")
    check_eq(should_escalate(ev, intent(vertical="glp1"), config, [3], AS_OF),
             "stale_evidence", "2019 is outside the 5-year GLP-1 window")
    print("  staleness measured against the vertical's own window")


def test_escalation_logs_predicate_by_name() -> None:
    """REQ-05: log the predicate that fired, by name, at WARNING."""
    from agent.search.router import log_escalation

    with capture_logs() as logs:
        log_escalation("low_credibility", 3, 2)
    check(logs.has("WARNING", "low_credibility"),
          f"expected the predicate name at WARNING, got {logs.messages()}")
    print("  escalation logs the firing predicate by name at WARNING")


# --------------------------------------------------------------------------- #
# REQ-06 — gap transformations
# --------------------------------------------------------------------------- #
def test_gap_transformations_table() -> None:
    base_intent = SearchIntent(
        conditions=["Migraine Disorders", "Migraine with Aura, Chronic"],
        interventions=["Calcitonin Gene-Related Peptide Antagonists"],
        question_type="treatment",
        layer="assessment",
        vertical="headache",
    )
    plan = QueryPlan(intent=base_intent, tier=3, round_index=0)

    # no_results -> broaden
    broadened = apply_gap(plan, SearchGap(gap_type="no_results", refinement="x"), 2)
    check(broadened.broaden, "no_results should set broaden")
    check_eq(broadened.effective_terms(), ["Migraine Disorders"],
             "broadening should drop the most specific condition")
    check_eq(broadened.round_index, 1, "round index should advance")
    check_eq(broadened.tier, 2, "tier should follow the escalation target")

    # wrong_population -> add a MeSH qualifier
    populated = apply_gap(
        plan, SearchGap(gap_type="wrong_population", refinement="Pregnancy"), 2
    )
    check("Pregnancy" in populated.intent.population_qualifiers,
          "wrong_population should add the qualifier")
    check_eq(populated.intent.conditions, base_intent.conditions,
             "conditions must be untouched")

    # wrong_intervention -> replace the class term with the named agent
    swapped = apply_gap(
        plan, SearchGap(gap_type="wrong_intervention", refinement="Erenumab"), 2
    )
    check_eq(swapped.intent.interventions, ["Erenumab"],
             "wrong_intervention should replace, not append")

    # insufficient_evidence_grade -> publication-type filter + broaden
    graded = apply_gap(
        plan, SearchGap(gap_type="insufficient_evidence_grade", refinement="x"), 2
    )
    check_eq(graded.publication_type_filter, STRONG_DESIGN_FILTER)
    check(graded.broaden, "grade gap should also drop one specificity term")

    # stale -> widen the window one step up the ladder
    staled = apply_gap(plan, SearchGap(gap_type="stale", refinement="x"), 2)
    check_eq(staled.date_window_years, 5, "first widening should be 5 years")
    again = apply_gap(staled, SearchGap(gap_type="stale", refinement="x"), 1)
    check_eq(again.date_window_years, 10, "second widening should be 10 years")
    print("  all five gap transformations are deterministic and correct")


def test_predicate_to_gap_mapping() -> None:
    itn = intent()
    cases = [
        ("insufficient_results", "no_results"),
        ("low_credibility", "insufficient_evidence_grade"),
        ("stale_evidence", "stale"),
        ("harm_without_primary_literature", "insufficient_evidence_grade"),
    ]
    for predicate, expected in cases:
        gap = gap_for_predicate(predicate, itn)
        check_eq(gap.gap_type, expected, f"gap for {predicate}")
        check(bool(gap.refinement), f"{predicate} should carry a refinement")
    print(f"  {len(cases)} predicates map to named gaps")


def test_gap_refinement_is_validated() -> None:
    """A caller-supplied refinement passes the REQ-08 guardrail too."""
    from agent.search.errors import RawPatientTextError
    from harness import check_raises

    plan = QueryPlan(intent=intent(), tier=3)
    check_raises(
        RawPatientTextError,
        lambda: apply_gap(
            plan,
            SearchGap(gap_type="wrong_population",
                      refinement="she has been pregnant since last spring"),
            2,
        ),
        "a narrative refinement must be refused like any other term",
    )
    print("  gap refinements are validated as structured terms")


def test_transformation_is_deterministic() -> None:
    plan = QueryPlan(intent=intent(), tier=3)
    gap = SearchGap(gap_type="stale", refinement="widen")
    first = apply_gap(plan, gap, 2)
    second = apply_gap(plan, gap, 2)
    check_eq(first.model_dump(), second.model_dump(),
             "the same plan and gap must always produce the same next plan")
    print("  transformations are reproducible from an audit row")


TESTS = [
    test_initial_tier_selection_table,
    test_novel_intervention_routes_to_tier1,
    test_tier4_bypasses_tier_logic,
    test_escalation_order_is_3_2_1_one_step,
    test_escalation_predicates_table,
    test_harm_predicate_precedes_quality_checks,
    test_stale_uses_per_vertical_window,
    test_escalation_logs_predicate_by_name,
    test_gap_transformations_table,
    test_predicate_to_gap_mapping,
    test_gap_refinement_is_validated,
    test_transformation_is_deterministic,
]

if __name__ == "__main__":
    quiet_logs()
    print("tier routing, escalation, gap transformations (REQ-03, REQ-05, REQ-06)")
    sys.exit(run_suite("test_router", TESTS))
