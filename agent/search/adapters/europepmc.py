"""
Europe PMC adapter — Tier 1 (build step 8).

SEARCH_CLIENT_FINDINGS.md §2 records zero hits for ``europepmc`` anywhere in
the repository, so this is entirely new. Europe PMC indexes MEDLINE plus
preprints, agency reports and European content PubMed does not carry, which is
why it is worth running alongside the E-utilities adapter rather than instead
of it. Overlap is expected and handled by cross-source deduplication in
:mod:`agent.search.scoring`.

Rate limit is unpublished. REQ-02 says start at 5/sec, measure, and back off
hard on any non-200 — the seed limit lives in
:func:`agent.search.config.default_source_limits` and the backing off is the
shared retry/breaker path in :class:`~agent.search.adapters.base.SourceAdapter`.

Retraction handling: Europe PMC exposes withdrawal in two places, and both are
checked. ``pubType`` carries a ``retract...`` token for the retraction notice
itself, and ``commentCorrectionList`` carries a ``Retraction`` entry on the
*retracted* article. Checking only the first catches the notice while letting
the discredited paper through, which is the wrong half.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from ...registry import INGESTIBLE
from ..config import SOURCE_EUROPE_PMC
from ..contracts import QueryPlan
from ..errors import SchemaDriftError
from ..observability import get_logger, kv
from .base import AdapterResult, EvidenceCandidate, SourceAdapter

_log = get_logger("adapter.europepmc")

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def build_europepmc_query(plan: QueryPlan) -> str:
    """Compose a Europe PMC query string.

    Europe PMC accepts a Lucene-ish syntax; terms are quoted phrases joined by
    AND, mirroring the MEDLINE builder so the two adapters ask the same
    clinical question in their own dialects.
    """
    clauses: list[str] = []
    for term in plan.effective_terms():
        clean = term.replace('"', "").strip()
        if clean:
            clauses.append(f'"{clean}"')
    for term in plan.intent.interventions:
        clean = term.replace('"', "").strip()
        if clean:
            clauses.append(f'"{clean}"')
    for term in plan.intent.population_qualifiers:
        clean = term.replace('"', "").strip()
        if clean:
            clauses.append(f'"{clean}"')

    query = " AND ".join(clauses)

    if plan.publication_type_filter:
        # Europe PMC spells the strong designs differently from MEDLINE.
        query = f'({query}) AND (PUB_TYPE:"Review" OR PUB_TYPE:"Journal Article")'

    if plan.date_window_years:
        current_year = date.today().year
        query = (
            f"({query}) AND "
            f"(FIRST_PDATE:[{current_year - int(plan.date_window_years)} TO "
            f"{current_year}])"
        )
    return query


def _parse_year(record: dict) -> Optional[date]:
    raw = record.get("firstPublicationDate") or ""
    if raw and len(raw) >= 10:
        try:
            year, month, day = raw[:10].split("-")
            return date(int(year), int(month), int(day))
        except (ValueError, TypeError):
            pass
    year = record.get("pubYear")
    try:
        return date(int(year), 1, 1) if year else None
    except (TypeError, ValueError):
        return None


def _is_retracted(record: dict) -> bool:
    pub_type = str(record.get("pubType") or "").lower()
    if "retract" in pub_type:
        return True
    corrections = (record.get("commentCorrectionList") or {}).get(
        "commentCorrection"
    ) or []
    if isinstance(corrections, dict):
        corrections = [corrections]
    for correction in corrections:
        if "retract" in str(correction.get("type") or "").lower():
            return True
    return False


class EuropePmcAdapter(SourceAdapter):
    """Europe PMC REST search."""

    name = "europe_pmc"
    limiter_key = SOURCE_EUROPE_PMC
    tier = 1
    default_license_code = INGESTIBLE

    async def fetch(
        self,
        intent: object,
        limit: int,
        deadline: Optional[float],
        round_index: int,
        result: AdapterResult,
    ) -> list[EvidenceCandidate]:
        plan: QueryPlan = intent  # type: ignore[assignment]
        query = build_europepmc_query(plan)
        if not query:
            return []

        params = {
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": min(self.limits.max_results_per_query, max(1, limit)),
            # REQ-07: relevance, never date. Europe PMC's default sort *is*
            # relevance, and it is left unset rather than pinned so the
            # intent is explicit in this comment instead of a magic string.
        }
        response = await self._request(
            EUROPE_PMC_SEARCH,
            params,
            result,
            round_index=round_index,
            deadline=deadline,
        )

        try:
            payload = response.json()
            records = (payload.get("resultList") or {}).get("result") or []
        except (ValueError, AttributeError) as exc:
            raise SchemaDriftError(
                self.name,
                f"unexpected Europe PMC response shape: {exc}",
                payload=response.text[:2000],
            ) from exc

        if result.queries:
            result.queries[-1].result_count = len(records)

        candidates: list[EvidenceCandidate] = []
        for rank, record in enumerate(records):
            if not isinstance(record, dict):
                continue
            retracted = _is_retracted(record)
            if retracted:
                _log.warning(
                    "retracted article filtered at ingest %s",
                    kv(source=self.name, id=record.get("id")),
                )

            title = str(record.get("title") or "").strip()
            abstract = str(record.get("abstractText") or "").strip()
            if not (title or abstract):
                continue

            identifier = str(
                record.get("pmid") or record.get("id") or f"epmc-{rank}"
            )
            doi = record.get("doi")
            url = (
                f"https://doi.org/{doi}"
                if doi
                else f"https://europepmc.org/article/"
                f"{record.get('source', 'MED')}/{record.get('id', identifier)}"
            )

            candidates.append(
                EvidenceCandidate(
                    content=f"{title}\n\n{abstract}".strip(),
                    source_id=identifier,
                    publication_type=str(record.get("pubType") or "") or None,
                    publication_date=_parse_year(record),
                    url=url,
                    license_code=self.default_license_code,
                    is_retracted=retracted,
                    audience="physician_only",
                    source_version=str(record.get("journalTitle") or "") or None,
                    rank=rank,
                )
            )
        return candidates


__all__ = ["EuropePmcAdapter", "build_europepmc_query", "EUROPE_PMC_SEARCH"]
