"""
Credibility scoring and result ordering (REQ-04, REQ-07).

REQ-04 and REQ-07 are two halves of one rule, and the rule is: **the source
orders by relevance, we order by credibility.**

Passing ``sort=date`` to a source API replaces its relevance ranking with
chronological ordering, and keyword matches degrade badly — a 2026 case report
outranks a 2019 Cochrane review, which is precisely backwards for a clinical
decision. So the pipeline is:

1. retrieve **by relevance**, over-fetching ~3× (done by the client),
2. score locally here,
3. sort by composite score,
4. truncate to ``max_results``.

Recency is a ranking *input* at 0.3 weight, never the sort key.

The composite::

    score = evidence_weight * 0.5 + recency_score * 0.3 + relevance_score * 0.2

All three components are persisted on ``Evidence.score_components``, not just
the total. When a physician asks why a weak paper ranked first, the answer has
to be inspectable — a bare 0.63 is not an answer.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Iterable, Optional

from .config import ScoringConfig
from .contracts import Evidence, utcnow
from .observability import get_logger, kv

_log = get_logger("scoring")

# Raw source publication-type strings → the canonical keys REQ-04 weights.
# Ordered most-specific-first: "Systematic Review" must be tested before
# "Review", or every systematic review is scored as a narrative one (0.90 vs
# 0.15 — a six-fold misweighting of the strongest evidence class there is).
_PUB_TYPE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"practice guideline", "practice_guideline"),
    (r"consensus development conference", "practice_guideline"),
    (r"\bguideline\b", "practice_guideline"),
    (r"systematic review", "systematic_review"),
    (r"meta[- ]?analysis", "meta_analysis"),
    (r"point[- ]of[- ]care", "point_of_care"),
    (r"randomized controlled trial", "rct"),
    (r"controlled clinical trial", "rct"),
    (r"clinical trial,? phase iii", "rct"),
    (r"\brandomi[sz]ed\b", "rct"),
    (r"case[- ]control", "case_control"),
    (r"cohort", "cohort"),
    (r"prospective studies", "cohort"),
    (r"observational study", "cohort"),
    (r"case reports?", "case_report"),
    (r"case series", "case_series"),
    (r"editorial", "editorial"),
    (r"\bcomment\b", "editorial"),
    (r"\bletter\b", "editorial"),
    # Bare "Review" in MEDLINE means a narrative review, and must be tested
    # last so it cannot capture the systematic/meta variants above.
    (r"\breview\b", "narrative_review"),
)

_COMPILED = tuple((re.compile(p, re.IGNORECASE), key) for p, key in _PUB_TYPE_PATTERNS)


def normalize_publication_type(raw: Optional[str]) -> Optional[str]:
    """Map a source's publication-type string onto a REQ-04 weight key."""
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    for pattern, key in _COMPILED:
        if pattern.search(text):
            return key
    return None


def evidence_weight(
    config: ScoringConfig, publication_type: Optional[str]
) -> tuple[float, Optional[str]]:
    """Weight plus the canonical key it came from, for the audit trail."""
    key = normalize_publication_type(publication_type)
    return config.weight_for(key), key


def recency_score(
    config: ScoringConfig,
    publication_date: Optional[date],
    vertical: Optional[str],
    as_of: Optional[date] = None,
) -> float:
    """Exponential decay on a per-vertical half-life (REQ-04).

    ``0.5 ** (years / half_life)``. GLP-1 evidence has a 2-year half-life and
    a 2021 paper is worth ~0.18 of a current one; headache has 7 years, and
    ICHD-3 criteria from 2018 still score ~0.55.
    """
    if publication_date is None:
        return config.missing_date_recency_score
    reference = as_of or utcnow().date()
    years = max(0.0, (reference - publication_date).days / 365.25)
    half_life = config.half_life_for(vertical)
    if half_life <= 0:
        return 0.0
    return float(0.5 ** (years / half_life))


def relevance_score(rank: int, total: int, similarity: Optional[float] = None) -> float:
    """Normalised position in the source's own relevance ordering.

    A direct similarity (the local vector corpus) is used when present.
    Otherwise position is normalised as ``1 - rank/total``, which keeps the
    last item at ``1/total`` rather than 0 — a result the source still chose to
    return should not have its relevance component annihilated.
    """
    if similarity is not None:
        return max(0.0, min(1.0, float(similarity)))
    if total <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (rank / float(total))))


class CredibilityScorer:
    """Computes the composite and records its components."""

    def __init__(self, config: ScoringConfig) -> None:
        self.config = config

    def score_one(
        self,
        item: Evidence,
        rank: int,
        total: int,
        vertical: Optional[str],
        as_of: Optional[date] = None,
    ) -> Evidence:
        cfg = self.config
        weight, canonical = evidence_weight(cfg, item.publication_type)
        recency = recency_score(cfg, item.publication_date, vertical, as_of)
        similarity = item.score_components.get("similarity")
        relevance = relevance_score(rank, total, similarity)

        composite = (
            weight * cfg.evidence_component_weight
            + recency * cfg.recency_component_weight
            + relevance * cfg.relevance_component_weight
        )

        components = dict(item.score_components)
        components.update(
            {
                "evidence_weight": round(weight, 6),
                "recency_score": round(recency, 6),
                "relevance_score": round(relevance, 6),
                "evidence_component": round(weight * cfg.evidence_component_weight, 6),
                "recency_component": round(recency * cfg.recency_component_weight, 6),
                "relevance_component": round(
                    relevance * cfg.relevance_component_weight, 6
                ),
                "source_rank": float(rank),
            }
        )

        # model_copy keeps Evidence immutable-in-spirit: scoring produces a new
        # object rather than mutating one that has already been admitted.
        return item.model_copy(
            update={
                "credibility_score": round(min(1.0, max(0.0, composite)), 6),
                "score_components": components,
                "publication_type": item.publication_type,
            }
        )

    def score_all(
        self,
        items: Iterable[Evidence],
        vertical: Optional[str],
        as_of: Optional[date] = None,
    ) -> list[Evidence]:
        """Score a set, normalising relevance *within each source*.

        Rank position only means something relative to the ordering it came
        from, so a rank-3 PubMed hit and a rank-3 Europe PMC hit are each
        normalised against their own result set, not against the merged pile.
        """
        by_source: dict[str, list[Evidence]] = {}
        for item in items:
            by_source.setdefault(item.source_name, []).append(item)

        scored: list[Evidence] = []
        for source_items in by_source.values():
            total = len(source_items)
            for rank, item in enumerate(source_items):
                stored_rank = item.score_components.get("source_rank")
                effective_rank = int(stored_rank) if stored_rank is not None else rank
                scored.append(
                    self.score_one(item, effective_rank, total, vertical, as_of)
                )
        return scored


def _identity(item: Evidence) -> str:
    """Cross-source identity for deduplication."""
    if item.url:
        return item.url.rstrip("/").lower()
    return f"{item.source_id}".strip().lower()


def dedupe(items: list[Evidence]) -> list[Evidence]:
    """Collapse the same article retrieved from two sources.

    Not a stated requirement, but a correctness one: PubMed and Europe PMC
    index the same literature, and the same PMID appearing twice in an
    assessment reads as two independent supports for a claim when it is one.
    The higher-scoring copy wins so the better-attributed record survives.
    """
    best: dict[str, Evidence] = {}
    for item in items:
        key = _identity(item)
        existing = best.get(key)
        if existing is None or item.credibility_score > existing.credibility_score:
            if existing is not None:
                _log.info(
                    "deduplicated cross-source evidence %s",
                    kv(
                        identity=key,
                        kept=item.source_name,
                        dropped=existing.source_name,
                    ),
                )
            best[key] = item
    return list(best.values())


def rank_and_truncate(
    items: list[Evidence], max_results: int, deduplicate: bool = True
) -> list[Evidence]:
    """Sort by composite score, then cut (REQ-07 steps 3 and 4).

    The tie-break chain is deliberate and deterministic: score, then the
    stronger evidence component, then the more recent publication, then
    ``source_id``. Without a total order, two runs over the same evidence can
    return different orderings, and an audit trail that cannot be reproduced is
    not an audit trail.
    """
    working = dedupe(items) if deduplicate else list(items)

    working.sort(
        key=lambda e: (
            -e.credibility_score,
            -e.score_components.get("evidence_weight", 0.0),
            -(e.publication_date.toordinal() if e.publication_date else 0),
            str(e.source_id),
        )
    )
    return working[: max(0, max_results)]


def chronological_view(items: list[Evidence]) -> list[Evidence]:
    """Newest-first presentation over an already-filtered set (REQ-07).

    Offered so a physician-review UI can show evidence by date *without*
    anyone reaching for ``sort=date`` at retrieval time. This is a
    presentation-layer sort over results that were already selected on
    credibility; it never changes what was retrieved.
    """
    return sorted(
        items,
        key=lambda e: (
            -(e.publication_date.toordinal() if e.publication_date else 0),
            -e.credibility_score,
        ),
    )


__all__ = [
    "normalize_publication_type",
    "evidence_weight",
    "recency_score",
    "relevance_score",
    "CredibilityScorer",
    "dedupe",
    "rank_and_truncate",
    "chronological_view",
]
