"""
FDA structured product label adapter — Tier 4 (REQ-03).

Tier 4 **bypasses tier logic entirely**: it is a deterministic lookup keyed on
the intervention name, not a search, and it runs for any intent naming an
intervention regardless of which tier the router selected. The client starts it
concurrently with round one so it costs concurrency rather than latency.

This duplicates some of what ``agent/drugs.py`` already does, and that is
deliberate. The existing module (SEARCH_CLIENT_FINDINGS.md §1) is synchronous,
carries its own private throttle and its own ``_get_json``, and has no retry,
no breaker, no quota and no audit hook. Calling it from here would route Tier 4
traffic around every control this component exists to provide. The existing
module stays as the FAQ agent's path; this is the audited path.

The label-quality ranking heuristic *is* borrowed, because it encodes something
real: openFDA returns thin repackager and OTC filings alongside the reference
listed drug, and the first result is frequently not the useful one.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Optional

from ...registry import INGESTIBLE
from ..config import SOURCE_DAILYMED
from ..contracts import QueryPlan
from ..errors import SchemaDriftError
from ..observability import get_logger
from .base import AdapterResult, EvidenceCandidate, SourceAdapter

_log = get_logger("adapter.drug_label")

OPENFDA_LABEL = "https://api.fda.gov/drug/label.json"
DAILYMED_WEB = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="

# Ordered so the sections that drive a contraindication check come first.
LABEL_SECTIONS: tuple[tuple[str, str], ...] = (
    ("boxed_warning", "Boxed warning"),
    ("contraindications", "Contraindications"),
    ("indications_and_usage", "Indications and usage"),
    ("warnings_and_cautions", "Warnings and precautions"),
    ("dosage_and_administration", "Dosage and administration"),
    ("drug_interactions", "Drug interactions (label section)"),
    ("use_in_specific_populations", "Use in specific populations"),
    ("pregnancy", "Pregnancy"),
)

MAX_SECTION_CHARS = 1500


def _first(value: Any, default: str = "") -> str:
    """openFDA returns almost every field as a single-element list."""
    if isinstance(value, list):
        return str(value[0]) if value else default
    return default if value is None else str(value)


def _quote(term: str) -> str:
    return '"' + term.replace('"', "").strip() + '"'


def _parse_effective_time(raw: str) -> Optional[date]:
    raw = (raw or "").strip()
    if len(raw) >= 8 and raw[:8].isdigit():
        try:
            return date(int(raw[:4]), int(raw[4:6]), int(raw[6:8]))
        except ValueError:
            return None
    return None


def _label_score(record: dict, wanted: str) -> tuple:
    """Prefer the reference listed drug over a thin repackager filing."""
    openfda = record.get("openfda") or {}
    generics = [g.lower() for g in (openfda.get("generic_name") or [])]
    single = 1 if len(generics) == 1 else 0
    exact = 1 if any(wanted == g for g in generics) else 0
    body = sum(len(" ".join(record.get(key) or [])) for key, _ in LABEL_SECTIONS)
    return (
        single and exact,
        bool(record.get("boxed_warning")),
        bool(record.get("contraindications")),
        bool(record.get("dosage_and_administration")),
        body,
    )


class DrugLabelAdapter(SourceAdapter):
    """openFDA / DailyMed structured product labels."""

    name = "dailymed"
    limiter_key = SOURCE_DAILYMED
    tier = 4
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
        candidates: list[EvidenceCandidate] = []

        for rank, drug in enumerate(plan.intent.interventions):
            record = await self._best_label(
                drug, result, round_index, deadline
            )
            if record is None:
                continue
            candidate = self._to_candidate(record, drug, rank)
            if candidate is not None:
                candidates.append(candidate)
        return candidates

    async def _best_label(
        self,
        drug: str,
        result: AdapterResult,
        round_index: int,
        deadline: Optional[float],
    ) -> Optional[dict]:
        name = drug.strip()
        if not name:
            return None

        for field_name in (
            "openfda.generic_name",
            "openfda.brand_name",
            "openfda.substance_name",
        ):
            response = await self._request(
                OPENFDA_LABEL,
                {"search": f"{field_name}:{_quote(name)}", "limit": "25"},
                result,
                round_index=round_index,
                deadline=deadline,
            )
            # openFDA answers "nothing matched" with a 404 and a JSON error
            # body, which the guarded request path has already surfaced as a
            # non-2xx. Reaching here means 2xx, so parse and move on.
            try:
                payload = response.json()
            except ValueError as exc:
                raise SchemaDriftError(
                    self.name,
                    f"openFDA returned non-JSON: {exc}",
                    payload=response.text[:2000],
                ) from exc

            records = payload.get("results") or []
            if result.queries:
                result.queries[-1].result_count = len(records)
            if records:
                return max(records, key=lambda r: _label_score(r, name.lower()))
        return None

    def _to_candidate(
        self, record: dict, drug: str, rank: int
    ) -> Optional[EvidenceCandidate]:
        openfda = record.get("openfda") or {}
        brand = _first(openfda.get("brand_name"))
        generic = _first(openfda.get("generic_name"))
        title = (
            f"{brand} ({generic})"
            if brand and generic and brand.lower() != generic.lower()
            else (brand or generic or drug)
        )

        sections: list[str] = []
        for key, heading in LABEL_SECTIONS:
            text = " ".join(record.get(key) or []).strip()
            if not text:
                continue
            if text.lower().startswith(heading.lower()):
                text = text[len(heading) :].lstrip(" :.")
            if len(text) > MAX_SECTION_CHARS:
                text = text[:MAX_SECTION_CHARS].rsplit(" ", 1)[0] + " …[truncated]"
            sections.append(f"{heading}: {text}")

        if not sections:
            return None

        set_id = record.get("set_id", "")
        effective = _parse_effective_time(record.get("effective_time", ""))

        return EvidenceCandidate(
            content=f"FDA label — {title}\n\n" + "\n\n".join(sections),
            source_id=set_id or f"label-{drug.lower()}",
            publication_type="point_of_care",
            publication_date=effective,
            revision_date=effective,
            # The SPL version is the citable identity of a label: dosing and
            # contraindications change between revisions.
            source_version=str(record.get("version") or "") or None,
            url=f"{DAILYMED_WEB}{set_id}" if set_id else None,
            license_code=self.default_license_code,
            is_retracted=False,
            audience="physician_only",
            rank=rank,
        )


__all__ = ["DrugLabelAdapter", "OPENFDA_LABEL", "LABEL_SECTIONS"]
