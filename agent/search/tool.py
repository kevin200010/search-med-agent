"""
``search_clinical_evidence`` — the model-facing tool (REQ-03, REQ-11 gate 2).

The docstring below *is* the contract exposed to the model, reproduced from
REQ-03. The negative half is not optional: without "DO NOT CALL THIS WHEN",
the model searches on every turn and the cost lands in latency and tokens on a
path that already has a 4-second retrieval budget.

Repository conventions this follows (SEARCH_CLIENT_FINDINGS.md §3, §8):

* ``@tool`` from ``langchain_core.tools``, schema derived from the signature
  and the docstring.
* **Synchronous, returning ``str``.** Every one of the 13 existing tools does,
  and the graph is driven through the sync ``agent.stream(...)`` path. The
  async client is reached through
  :meth:`~agent.search.client.SearchClient.search_sync`.
* Output built through the shared result-block format in
  ``agent/tools/formatting.py``, so the web UI's ``parse_result_blocks`` can
  recover source cards and citation chips. A tool that invents its own layout
  silently loses its citations — findings §8, constraint 8.
* Model-supplied numbers coerced through ``clamp``.

The tool takes *structured* arguments rather than a free-text query, which is
how REQ-08's guardrail is reached: raw chief-complaint text fails validation
before an adapter is constructed.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from ..tools.formatting import Record, clamp, format_records
from .client import SearchClient
from .contracts import SearchIntent, SessionContext
from .errors import BudgetExceededError, RawPatientTextError
from .observability import get_logger, kv

_log = get_logger("tool")

# Module-level holder, populated by build_search_tool(). The tool decorator
# needs a module-level function, but the client itself is still injected rather
# than constructed here — nothing is built at import time (REQ-01).
_CLIENT: Optional[SearchClient] = None
_SESSION_FACTORY = None


TOOL_DESCRIPTION = """\
Retrieve clinical evidence to support an assessment or treatment plan.

CALL THIS WHEN:
- You have formed a specific differential (at least one named condition) and
  need guideline or evidence support before drafting an assessment.
- You are recommending a specific drug or intervention and need to confirm
  guideline concordance.
- The patient's medication list or comorbidities raise an interaction or
  contraindication question not resolvable from the drug label.

DO NOT CALL THIS WHEN:
- You are still gathering history. Retrieval before a hypothesis exists returns
  noise. Ask the next intake question instead.
- The question is answerable from the drug label — use lookup_drug_label.
- You have already searched this session and the returned evidence covers the
  question. Re-searching the same intent is a bug, not diligence.
- A red flag has fired. Escalation is not an evidence question.

INPUT: structured clinical terms, not patient language. Pass "Migraine
Disorders", not "bad headaches for three weeks".\
"""


def _render(result, intent: SearchIntent) -> str:
    """Render a SearchResult into the repository's shared result-block format."""
    if not result.evidence:
        # REQ-12.4: empty is a legitimate outcome. The wording matters — the
        # assessment layer must be able to say "no supporting evidence
        # retrieved" rather than fabricate support.
        reasons = (
            f" Reasons: {'; '.join(result.degradation_reasons)}."
            if result.degradation_reasons
            else ""
        )
        return (
            "No supporting evidence retrieved for "
            f"{intent.summary()}.{reasons}\n\n"
            "State plainly that no evidence was retrieved. Do not supply "
            "support from prior knowledge."
        )

    records = []
    for item in result.evidence:
        meta_parts = [
            item.source_name,
            item.publication_type or "unclassified",
            item.publication_date.isoformat() if item.publication_date else "undated",
            f"credibility {item.credibility_score:.2f}",
        ]
        if item.source_version:
            meta_parts.append(f"version {item.source_version}")
        records.append(
            Record(
                title=item.content.splitlines()[0][:200] if item.content else item.source_id,
                meta=" · ".join(meta_parts),
                body=item.content,
                url=item.url or "",
            )
        )

    header = (
        f"Tiers searched: {result.tiers_searched} · rounds: "
        f"{result.rounds_executed} · {result.total_latency_ms}ms"
    )
    if result.degraded:
        header += (
            "\nDEGRADED — this evidence set is incomplete: "
            + "; ".join(result.degradation_reasons)
        )
    return f"{header}\n\n" + format_records(records, "")


@tool
def search_clinical_evidence(
    conditions: list,
    question_type: str,
    layer: str,
    interventions: Optional[list] = None,
    population_qualifiers: Optional[list] = None,
    vertical: Optional[str] = None,
    max_results: int = 10,
) -> str:
    """TIER 1-3 — Retrieve clinical evidence to support an assessment or plan.

    CALL THIS WHEN:
    - You have formed a specific differential (at least one named condition)
      and need guideline or evidence support before drafting an assessment.
    - You are recommending a specific drug or intervention and need to confirm
      guideline concordance.
    - The patient's medication list or comorbidities raise an interaction or
      contraindication question not resolvable from the drug label.

    DO NOT CALL THIS WHEN:
    - You are still gathering history. Retrieval before a hypothesis exists
      returns noise. Ask the next intake question instead.
    - The question is answerable from the drug label — use lookup_drug_label.
    - You have already searched this session and the returned evidence covers
      the question. Re-searching the same intent is a bug, not diligence.
    - A red flag has fired. Escalation is not an evidence question.

    INPUT: structured clinical terms, not patient language. Pass "Migraine
    Disorders", not "bad headaches for three weeks".

    Args:
        conditions: MeSH-preferred condition terms, e.g. ["Migraine Disorders"].
        question_type: treatment | diagnosis | prognosis | harm | background.
        layer: general_diagnostic | assessment | plan.
        interventions: Named agents or procedures, e.g. ["Topiramate"].
        population_qualifiers: adult, pregnancy, pediatric, renal impairment.
        vertical: headache, derm, glp1, hair_loss, general.
        max_results: How many results to return (1-25). Default 10.
    """
    if _CLIENT is None:
        return (
            "Search client is not configured. This is a wiring error, not a "
            "clinical finding — do not answer from prior knowledge."
        )

    try:
        intent = SearchIntent(
            conditions=list(conditions or []),
            interventions=list(interventions or []),
            population_qualifiers=list(population_qualifiers or []),
            question_type=question_type,  # type: ignore[arg-type]
            layer=layer,  # type: ignore[arg-type]
            vertical=vertical,
            max_results=clamp(max_results, 1, 25, 10),
        )
    except RawPatientTextError as exc:
        # Already logged at CRITICAL inside the validator. The model is told
        # precisely what to fix, because the recovery is for it to re-extract
        # structured terms rather than retry the same string.
        return (
            f"REFUSED: {exc}\n\n"
            "Re-extract the clinical concept as a MeSH-preferred term and call "
            "again. Do not pass the patient's own words."
        )
    except Exception as exc:  # noqa: BLE001 - surfaced to the model as text
        return f"Invalid search intent: {exc}"

    session = (
        _SESSION_FACTORY()
        if _SESSION_FACTORY is not None
        else SessionContext(session_id="unbound-session")
    )

    try:
        result = _CLIENT.search_sync(intent, session)
    except BudgetExceededError as exc:
        _log.warning("search refused by budget gate %s", kv(error=str(exc)))
        return (
            f"REFUSED: {exc}\n\n"
            "Work with the evidence already retrieved this session, or escalate "
            "to physician review."
        )
    except Exception as exc:  # noqa: BLE001 - a tool never raises into the graph
        _log.error("search failed %s", kv(error=f"{type(exc).__name__}: {exc}"))
        return (
            f"Evidence search failed: {type(exc).__name__}: {exc}. "
            "State that no evidence was retrieved."
        )

    return _render(result, intent)


def build_search_tool(client: SearchClient, session_factory=None):
    """Bind a client to the tool and return it for registration.

    Args:
        client: the injected :class:`SearchClient`.
        session_factory: zero-arg callable returning a
            :class:`~agent.search.contracts.SessionContext`. Supplied by the
            orchestrator so every tool call is attributable to a consult;
            without it, audit rows land under ``unbound-session``, which is
            useless as a medico-legal record.
    """
    global _CLIENT, _SESSION_FACTORY
    _CLIENT = client
    _SESSION_FACTORY = session_factory
    if session_factory is None:
        _log.warning(
            "search tool bound without a session factory %s",
            kv(detail="audit rows will not be attributable to a consult"),
        )
    return search_clinical_evidence


TOOLS = [search_clinical_evidence]
LABELS = {"search_clinical_evidence": "Clinical evidence"}

__all__ = [
    "search_clinical_evidence",
    "build_search_tool",
    "TOOL_DESCRIPTION",
    "TOOLS",
    "LABELS",
]
