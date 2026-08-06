"""
Credibility scoring and result ordering (REQ-04, REQ-07).

Run:  python tests/search/test_scoring.py

Golden-file style: a fixed evidence set, a fixed ``as_of`` date, an asserted
output order. Every date is pinned so the suite does not start failing in a
year's time for a reason unrelated to the code.

The required test from REQ-07 is :func:`test_2019_review_outranks_2026_case_report`,
and it is set up adversarially — the source returns the case report *first*, so
relevance position favours the wrong record and only the evidence weighting can
correct it.
"""
from __future__ import annotations

import sys
from datetime import date

from harness import check, check_eq, quiet_logs, run_suite  # noqa: E402

from agent.search.config import ScoringConfig  # noqa: E402
from agent.search.contracts import Evidence  # noqa: E402
from agent.search.scoring import (  # noqa: E402
    CredibilityScorer,
    chronological_view,
    dedupe,
    normalize_publication_type,
    rank_and_truncate,
    recency_score,
    relevance_score,
)

AS_OF = date(2026, 8, 5)


def make(
    source_id: str,
    pub_type: str,
    pub_date,
    rank: int = 0,
    source: str = "pubmed",
    url=None,
) -> Evidence:
    return Evidence(
        content=f"content for {source_id}",
        source_id=source_id,
        source_name=source,
        source_tier=1,
        publication_type=pub_type,
        publication_date=pub_date,
        license_code="ingestible",
        url=url,
        score_components={"source_rank": float(rank)},
    )


def test_publication_type_normalization() -> None:
    """The ordering trap: 'Systematic Review' must not match 'Review' first."""
    cases = [
        ("Systematic Review", "systematic_review"),
        ("systematic review", "systematic_review"),
        ("Meta-Analysis", "meta_analysis"),
        ("Review", "narrative_review"),
        ("Practice Guideline", "practice_guideline"),
        ("Guideline", "practice_guideline"),
        ("Consensus Development Conference", "practice_guideline"),
        ("Randomized Controlled Trial", "rct"),
        ("Case Reports", "case_report"),
        ("Cohort Studies", "cohort"),
        ("Case-Control Studies", "case_control"),
        ("Editorial", "editorial"),
        ("Some Unmapped Type", None),
        (None, None),
    ]
    for raw, expected in cases:
        check_eq(normalize_publication_type(raw), expected, f"for {raw!r}")
    print(f"  {len(cases)} publication types normalized correctly")


def test_2019_review_outranks_2026_case_report() -> None:
    """REQ-07's required test. Adversarial: the case report is ranked first."""
    scorer = CredibilityScorer(ScoringConfig())
    case_report = make("case-2026", "Case Reports", date(2026, 1, 1), rank=0)
    systematic = make("sr-2019", "Systematic Review", date(2019, 3, 1), rank=1)

    scored = scorer.score_all([case_report, systematic], "headache", AS_OF)
    ordered = rank_and_truncate(scored, 10)

    check_eq(
        ordered[0].source_id, "sr-2019",
        "a 2019 systematic review must outrank a 2026 case report",
    )
    top, bottom = ordered[0], ordered[1]
    check(
        top.credibility_score > bottom.credibility_score,
        f"{top.credibility_score} !> {bottom.credibility_score}",
    )
    # And the case report genuinely won on the components it should win on,
    # so the result is not an artefact of a broken recency term.
    check(
        bottom.score_components["recency_score"]
        > top.score_components["recency_score"],
        "the case report should still score higher on recency",
    )
    check(
        top.score_components["evidence_weight"]
        > bottom.score_components["evidence_weight"],
        "the review should score higher on evidence weight",
    )
    print(
        f"  sr-2019 {top.credibility_score:.4f} > case-2026 "
        f"{bottom.credibility_score:.4f} (review wins on evidence, loses on recency)"
    )


def test_golden_order() -> None:
    """Fixed set, fixed date, asserted order."""
    scorer = CredibilityScorer(ScoringConfig())
    evidence = [
        make("guideline-2021", "Practice Guideline", date(2021, 6, 1), rank=4),
        make("case-2026", "Case Reports", date(2026, 1, 1), rank=0),
        make("rct-2023", "Randomized Controlled Trial", date(2023, 5, 1), rank=2),
        make("meta-2020", "Meta-Analysis", date(2020, 2, 1), rank=1),
        make("editorial-2025", "Editorial", date(2025, 9, 1), rank=3),
        make("cohort-2017", "Cohort Studies", date(2017, 1, 1), rank=5),
    ]
    scored = scorer.score_all(evidence, "headache", AS_OF)
    ranked = rank_and_truncate(scored, 10)
    ordered = [e.source_id for e in ranked]

    # Scores as of AS_OF, headache half-life 7.0y, six results:
    #   meta-2020      0.90*0.5 + 0.526*0.3 + 0.833*0.2 = 0.775
    #   guideline-2021 1.00*0.5 + 0.598*0.3 + 0.333*0.2 = 0.746
    #   rct-2023       0.70*0.5 + 0.750*0.3 + 0.667*0.2 = 0.708
    #   case-2026      0.20*0.5 + 0.943*0.3 + 1.000*0.2 = 0.583
    #   editorial-2025 0.15*0.5 + 0.910*0.3 + 0.500*0.2 = 0.448
    #   cohort-2017    0.50*0.5 + 0.397*0.3 + 0.167*0.2 = 0.402
    #
    # The meta-analysis edges out the guideline despite a lower evidence
    # weight, because the source ranked it 2nd and the guideline 5th. That is
    # the relevance component working as specified — a guideline the source
    # considered a marginal match should not automatically top a strongly
    # matched meta-analysis. If this ordering ever needs to change, the lever
    # is the 0.5/0.3/0.2 split in ScoringConfig, not a special case here.
    expected = [
        "meta-2020",
        "guideline-2021",
        "rct-2023",
        "case-2026",
        "editorial-2025",
        "cohort-2017",
    ]
    check_eq(ordered, expected, "golden ordering changed")

    # The weak designs must stay below every strong one, whatever their dates.
    strong = {"meta-2020", "guideline-2021", "rct-2023"}
    weak_positions = [i for i, s in enumerate(ordered) if s not in strong]
    check(
        min(weak_positions) > 2,
        f"a weak design broke into the top three: {ordered}",
    )
    print("  golden order held: " + " > ".join(ordered[:3]) + " > …")


def test_truncation_respects_max_results() -> None:
    scorer = CredibilityScorer(ScoringConfig())
    evidence = [
        make(f"item-{i}", "Randomized Controlled Trial", date(2024, 1, 1), rank=i)
        for i in range(10)
    ]
    scored = scorer.score_all(evidence, "general", AS_OF)
    check_eq(len(rank_and_truncate(scored, 3)), 3, "truncation to max_results")
    check_eq(len(rank_and_truncate(scored, 25)), 10, "cannot invent results")
    print("  over-fetched set truncated to max_results after scoring")


def test_per_vertical_half_life() -> None:
    """GLP-1 evidence decays fast; headache evidence does not (REQ-04)."""
    cfg = ScoringConfig()
    pub = date(2021, 8, 5)  # exactly 5 years before AS_OF
    glp1 = recency_score(cfg, pub, "glp1", AS_OF)      # half-life 2.0
    headache = recency_score(cfg, pub, "headache", AS_OF)  # half-life 7.0

    check(glp1 < 0.2, f"5-year-old GLP-1 evidence should be heavily decayed, got {glp1:.3f}")
    check(headache > 0.5, f"5-year-old headache evidence should hold up, got {headache:.3f}")
    check(glp1 < headache, "GLP-1 must decay faster than headache")
    # Sanity: exactly one half-life should score 0.5.
    check(
        abs(recency_score(cfg, date(2024, 8, 5), "glp1", AS_OF) - 0.5) < 0.01,
        "one half-life should score 0.5",
    )
    print(f"  same 2021 paper: glp1={glp1:.3f}, headache={headache:.3f}")


def test_missing_date_is_not_zero() -> None:
    cfg = ScoringConfig()
    undated = recency_score(cfg, None, "general", AS_OF)
    check(
        0.0 < undated < 1.0,
        "an undated guideline should score a middling recency, not zero",
    )
    check_eq(undated, cfg.missing_date_recency_score)
    print(f"  undated evidence scores {undated} rather than 0")


def test_relevance_normalization() -> None:
    check_eq(relevance_score(0, 5), 1.0, "top hit")
    check_eq(relevance_score(4, 5), 0.19999999999999996, "last of five")
    check(relevance_score(4, 5) > 0, "the last returned result must not score 0")
    check_eq(relevance_score(0, 5, similarity=0.42), 0.42, "similarity wins")
    print("  relevance normalized from rank; similarity honoured when present")


def test_components_are_persisted() -> None:
    """REQ-04: persist all three components, not just the total."""
    scorer = CredibilityScorer(ScoringConfig())
    scored = scorer.score_all(
        [make("x", "Practice Guideline", date(2024, 1, 1))], "derm", AS_OF
    )
    components = scored[0].score_components
    for key in (
        "evidence_weight", "recency_score", "relevance_score",
        "evidence_component", "recency_component", "relevance_component",
    ):
        check(key in components, f"score_components missing {key}")

    total = (
        components["evidence_component"]
        + components["recency_component"]
        + components["relevance_component"]
    )
    check(
        abs(total - scored[0].credibility_score) < 1e-5,
        f"components {total} should sum to the total {scored[0].credibility_score}",
    )
    print("  all three components persisted and sum to the composite")


def test_relevance_normalized_within_each_source() -> None:
    """Rank means something only relative to the set it came from."""
    scorer = CredibilityScorer(ScoringConfig())
    evidence = [
        make("a1", "Randomized Controlled Trial", date(2024, 1, 1), rank=0, source="pubmed"),
        make("a2", "Randomized Controlled Trial", date(2024, 1, 1), rank=1, source="pubmed"),
        make("b1", "Randomized Controlled Trial", date(2024, 1, 1), rank=0, source="europe_pmc"),
    ]
    scored = {e.source_id: e for e in scorer.score_all(evidence, "general", AS_OF)}
    check_eq(
        scored["a1"].score_components["relevance_score"],
        scored["b1"].score_components["relevance_score"],
        "top hit from each source should score the same relevance",
    )
    check(
        scored["a2"].score_components["relevance_score"]
        < scored["a1"].score_components["relevance_score"],
        "second hit within a source should score lower",
    )
    print("  relevance normalized per source, not across the merged pile")


def test_dedupe_keeps_higher_scoring_copy() -> None:
    a = make("111", "Systematic Review", date(2022, 1, 1), source="pubmed",
             url="https://doi.org/10.1/x")
    b = make("111", "Systematic Review", date(2022, 1, 1), source="europe_pmc",
             url="https://doi.org/10.1/X/")
    a = a.model_copy(update={"credibility_score": 0.8})
    b = b.model_copy(update={"credibility_score": 0.6})
    merged = dedupe([b, a])
    check_eq(len(merged), 1, "the same DOI from two sources is one piece of evidence")
    check_eq(merged[0].source_name, "pubmed", "the higher-scoring copy should win")
    print("  cross-source duplicates collapsed to the better-scoring copy")


def test_chronological_view_does_not_change_selection() -> None:
    """REQ-07: a date view is presentation-only, over an already-filtered set."""
    scorer = CredibilityScorer(ScoringConfig())
    evidence = [
        make("old-guideline", "Practice Guideline", date(2019, 1, 1), rank=0),
        make("new-case", "Case Reports", date(2026, 1, 1), rank=1),
    ]
    scored = scorer.score_all(evidence, "headache", AS_OF)
    selected = rank_and_truncate(scored, 10)
    view = chronological_view(selected)

    check_eq(selected[0].source_id, "old-guideline", "credibility drives selection")
    check_eq(view[0].source_id, "new-case", "the date view is newest-first")
    check_eq(
        sorted(e.source_id for e in view),
        sorted(e.source_id for e in selected),
        "the view must not change membership, only order",
    )
    print("  chronological view reorders without changing what was selected")


TESTS = [
    test_publication_type_normalization,
    test_2019_review_outranks_2026_case_report,
    test_golden_order,
    test_truncation_respects_max_results,
    test_per_vertical_half_life,
    test_missing_date_is_not_zero,
    test_relevance_normalization,
    test_components_are_persisted,
    test_relevance_normalized_within_each_source,
    test_dedupe_keeps_higher_scoring_copy,
    test_chronological_view_does_not_change_selection,
]

if __name__ == "__main__":
    quiet_logs()
    print("credibility scoring and ordering (REQ-04, REQ-07)")
    sys.exit(run_suite("test_scoring", TESTS))
