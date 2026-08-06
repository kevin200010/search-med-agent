"""
Tier routing, escalation predicates, and gap transformations
(REQ-03, REQ-05, REQ-06).

**Tier selection is deterministic code.** The LLM contributes clinical term
extraction only; it does not choose the tier and it does not rewrite queries.
Everything in this module is a pure function of the intent, the config and the
results so far, which is what makes a round-two query reproducible from an
audit row months later.

The three pieces:

* :func:`select_initial_tier` — the REQ-03 table, evaluated highest tier first
  so that initial selection and the 3 → 2 → 1 escalation order agree.
* :func:`should_escalate` — four named predicates (REQ-05). Returns the
  predicate that fired, by name, or ``None``. Without an explicit predicate,
  "one tier at the start" silently becomes "one tier ever".
* :func:`apply_gap` — the REQ-06 transformation table. A named
  :class:`~agent.search.contracts.SearchGap` maps to exactly one deterministic
  edit of the query plan. The model never rewrites the whole query, which is
  how round two ends up worse than round one, unreproducibly.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from .config import SearchConfig
from .contracts import Evidence, QueryPlan, SearchGap, SearchIntent, utcnow
from .observability import get_logger, kv

_log = get_logger("router")

# Tier 4 is a deterministic label lookup, not a search. It bypasses tier logic
# entirely and runs whenever the intent names an intervention (REQ-03).
TIER_DRUG_LOOKUP = 4

# REQ-05: escalation walks 3 → 2 → 1 and never skips.
_ESCALATION_ORDER = (3, 2, 1)

# Applied by the `insufficient_evidence_grade` transformation. Restricting to
# these publication types is what turns "only case reports came back" into a
# query that can only return stronger designs.
STRONG_DESIGN_FILTER = (
    "(systematic review[pt] OR meta-analysis[pt] OR "
    "randomized controlled trial[pt] OR practice guideline[pt])"
)

# `stale` widens the date window one step at a time. 0 means no date limit.
_DATE_WINDOW_LADDER = (5, 10, 20, 0)


# --------------------------------------------------------------------------- #
# REQ-03 — initial tier selection
# --------------------------------------------------------------------------- #
def wants_drug_lookup(intent: SearchIntent) -> bool:
    """Tier 4 runs for any intent naming an intervention, always."""
    return bool(intent.interventions)


def is_novel_intervention(intent: SearchIntent, config: SearchConfig) -> bool:
    """Whether any named intervention is novel or off-label (REQ-03, Tier 1).

    Config-driven rather than inferred. There is no way to derive "novel or
    off-label" from the code — it is a formulary fact — so the list is
    configuration that the formulary layer owns, and an empty list simply means
    the clause never fires.
    """
    novel = {n.strip().lower() for n in config.novel_interventions}
    if not novel:
        return False
    return any(i.strip().lower() in novel for i in intent.interventions)


def select_initial_tier(
    intent: SearchIntent, config: SearchConfig, available_tiers: Optional[set] = None
) -> int:
    """Choose the single tier round one searches (REQ-03, REQ-05).

    Evaluated highest-tier-first so selection and escalation agree in
    direction. A tier with no registered adapter is skipped rather than
    selected and then found empty — before the guideline corpus exists, that
    means Tier 3 is simply never chosen.
    """
    tiers = available_tiers if available_tiers is not None else {1, 2, 3}
    vertical = (intent.vertical or "general").strip().lower()

    # Tier 1 short-circuits, checked before everything else.
    #
    # Harm: neither a guideline nor a point-of-care summary is the right
    # authority for "what harm does this cause", and REQ-05 predicate 4 would
    # force this escalation a round later anyway — going straight there saves a
    # round of a two-round budget.
    #
    # Novel or off-label: a guideline pack does not cover an agent that is
    # novel or being used off-label. That is what makes it novel. Routing to
    # Tier 3 first would spend a round confirming the guidelines are silent,
    # which is the answer we already have.
    if intent.question_type == "harm" or is_novel_intervention(intent, config):
        if 1 in tiers:
            return 1

    # Tier 3 — guidelines. "What is standard of care?"
    if (
        3 in tiers
        and intent.question_type in ("treatment", "diagnosis")
        and vertical in {v.lower() for v in config.guideline_verticals}
    ):
        return 3

    # Tier 2 — point of care. "What do I do at the point of care?"
    if 2 in tiers and intent.layer in ("assessment", "plan"):
        return 2

    # Tier 1 — primary literature. "What does the evidence say?"
    if 1 in tiers:
        return 1
    return sorted(tiers)[0] if tiers else 1


def next_tier(current: int, available_tiers: set) -> Optional[int]:
    """The next tier down the 3 → 2 → 1 ladder, one step only (REQ-05)."""
    try:
        position = _ESCALATION_ORDER.index(current)
    except ValueError:
        return None
    for candidate in _ESCALATION_ORDER[position + 1 :]:
        if candidate in available_tiers:
            return candidate
    return None


# --------------------------------------------------------------------------- #
# REQ-05 — escalation predicates
# --------------------------------------------------------------------------- #
def should_escalate(
    evidence: list[Evidence],
    intent: SearchIntent,
    config: SearchConfig,
    tiers_searched: list[int],
    as_of: Optional[date] = None,
) -> Optional[str]:
    """Return the name of the predicate that fired, or ``None``.

    Four predicates, evaluated in order. The name is returned rather than a
    bare bool so the caller can log *which* condition triggered the extra round
    and map it to a :class:`SearchGap` (REQ-06).
    """
    reference = as_of or utcnow().date()

    # 4 — safety questions always warrant primary literature. Checked first
    # because it holds regardless of how good the Tier 2/3 results look: a
    # confident point-of-care summary is not a substitute for the harm
    # literature.
    if intent.question_type == "harm" and 1 not in tiers_searched:
        return "harm_without_primary_literature"

    # 1 — too few results after credibility filtering.
    if len(evidence) < config.escalation.min_results:
        return "insufficient_results"

    # 2 — nothing scored well enough to rely on.
    top = max((e.credibility_score for e in evidence), default=0.0)
    if top < config.escalation.escalation_threshold:
        return "low_credibility"

    # 3 — everything is outside the vertical's recency window.
    window_years = config.scoring.recency_window_for(intent.vertical)
    cutoff_ordinal = reference.toordinal() - int(window_years * 365.25)
    has_recent = any(
        e.publication_date is not None
        and e.publication_date.toordinal() >= cutoff_ordinal
        for e in evidence
    )
    if not has_recent:
        return "stale_evidence"

    return None


# Predicate → the named gap that drives the round-two transformation (REQ-06).
_PREDICATE_TO_GAP: dict[str, str] = {
    "insufficient_results": "no_results",
    "low_credibility": "insufficient_evidence_grade",
    "stale_evidence": "stale",
    "harm_without_primary_literature": "insufficient_evidence_grade",
}


def gap_for_predicate(predicate: str, intent: SearchIntent) -> SearchGap:
    """Build the :class:`SearchGap` a fired predicate implies."""
    gap_type = _PREDICATE_TO_GAP.get(predicate, "no_results")
    refinements = {
        "insufficient_results": "broaden to parent concept",
        "low_credibility": "restrict to higher-grade study designs",
        "stale_evidence": "widen the publication date window one step",
        "harm_without_primary_literature": (
            "primary literature required for a harm question"
        ),
    }
    return SearchGap(
        gap_type=gap_type,  # type: ignore[arg-type]
        refinement=refinements.get(predicate, "broaden to parent concept"),
    )


# --------------------------------------------------------------------------- #
# REQ-06 — deterministic gap transformations
# --------------------------------------------------------------------------- #
def apply_gap(plan: QueryPlan, gap: SearchGap, tier: int) -> QueryPlan:
    """Transform a plan for the next round. One gap, one defined edit.

    ``wrong_population`` and ``wrong_intervention`` cannot be detected from
    result metadata — knowing that results were adult when the patient is
    pregnant is a clinical judgement, not a property of the records. They are
    implemented here because a caller may supply them explicitly, but
    :func:`should_escalate` never produces them on its own. That limitation is
    recorded in the final report rather than papered over with a heuristic.
    """
    intent = plan.intent
    updates: dict = {
        "round_index": plan.round_index + 1,
        "tier": tier,
        "applied_gap": gap,
        "broaden": plan.broaden,
        "publication_type_filter": plan.publication_type_filter,
        "date_window_years": plan.date_window_years,
    }

    if gap.gap_type == "no_results":
        # Drop the most specific term; broaden MeSH to the parent concept.
        updates["broaden"] = True

    elif gap.gap_type == "wrong_population":
        # Add the population qualifier as a MeSH filter.
        qualifiers = list(intent.population_qualifiers)
        if gap.refinement and gap.refinement not in qualifiers:
            qualifiers.append(gap.refinement)
        intent = intent.model_copy(update={"population_qualifiers": qualifiers})

    elif gap.gap_type == "wrong_intervention":
        # Replace the class term with the named agent.
        intent = intent.model_copy(update={"interventions": [gap.refinement]})

    elif gap.gap_type == "insufficient_evidence_grade":
        # Add a publication-type filter and drop one specificity term.
        updates["publication_type_filter"] = STRONG_DESIGN_FILTER
        updates["broaden"] = True

    elif gap.gap_type == "stale":
        # Widen the date window one step up the ladder.
        current = plan.date_window_years
        if current is None:
            updates["date_window_years"] = _DATE_WINDOW_LADDER[0]
        else:
            try:
                position = _DATE_WINDOW_LADDER.index(current)
                updates["date_window_years"] = _DATE_WINDOW_LADDER[
                    min(position + 1, len(_DATE_WINDOW_LADDER) - 1)
                ]
            except ValueError:
                updates["date_window_years"] = _DATE_WINDOW_LADDER[-1]

    updates["intent"] = intent
    # Re-validating through the constructor is deliberate: a caller-supplied
    # refinement is untrusted text, and it must clear the REQ-08 raw-text
    # guardrail exactly like an original term.
    return QueryPlan(**{**plan.model_dump(), **updates})


def describe_route(tier: int) -> str:
    return {
        1: "tier1_primary_literature",
        2: "tier2_point_of_care",
        3: "tier3_guidelines",
        4: "tier4_drug_label",
    }.get(tier, f"tier{tier}")


def log_escalation(predicate: str, from_tier: int, to_tier: int) -> None:
    """REQ-05: log the predicate that fired, by name, at WARNING."""
    _log.warning(
        "escalation predicate fired %s",
        kv(predicate=predicate, from_tier=from_tier, to_tier=to_tier),
    )


__all__ = [
    "select_initial_tier",
    "next_tier",
    "should_escalate",
    "gap_for_predicate",
    "apply_gap",
    "wants_drug_lookup",
    "is_novel_intervention",
    "describe_route",
    "log_escalation",
    "TIER_DRUG_LOOKUP",
    "STRONG_DESIGN_FILTER",
]
