"""
Tier 3 — guidelines, the per-vertical protocol-pack fuel.

Guideline bodies publish PDFs on their own sites, which have no common API. What
they do share is that their recommendation statements are indexed in MEDLINE
with a guideline publication type. So these tools search PubMed scoped by
publication type and by issuing body, and pair every result with the body's
official guidelines page from :mod:`agent.registry` — the retrieved abstract
plus the canonical link to the document itself.

Bodies live in the registry, not here. Adding a vertical is a registry entry.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from .. import ncbi, registry
from .formatting import clamp, format_articles


def _resolve_body(name: str) -> Optional[registry.GuidelineBody]:
    """Match a body by key, name, or a distinctive word in either."""
    query = (name or "").strip().lower()
    if not query:
        return None
    if query in registry.BODIES_BY_KEY:
        return registry.BODIES_BY_KEY[query]
    for body in registry.GUIDELINE_BODIES:
        if query == body.name.lower():
            return body
    for body in registry.GUIDELINE_BODIES:
        haystack = f"{body.key} {body.name} {body.domain}".lower()
        if query in haystack:
            return body
    return None


def _body_menu() -> str:
    return "\n".join(
        f"- {b.key}: {b.name} — {b.domain}" for b in registry.GUIDELINE_BODIES
    )


@tool
def search_guidelines(
    query: str, body: str = "", years: int = 10, max_results: int = 5
) -> str:
    """TIER 3 — clinical practice guidelines from professional bodies.

    Guidelines are what a physician is actually held to, so for any
    "what should be done for X" or "what is first-line for X" question, check
    here BEFORE or alongside primary literature. A guideline recommendation
    outranks an individual trial for practice questions.

    Optionally scope to one issuing body. Available bodies:
    uspstf (screening/prevention), cdc (infectious disease, STI, vaccines),
    aafp (family medicine), aad (dermatology), headache (AHS/AAN/ICHD-3),
    acc_aha (cardiology, hypertension, lipids), ada (diabetes),
    obesity (TOS/AACE, GLP-1 and weight), endocrine (thyroid, testosterone),
    acog (women's health), aua (urology, ED, BPH), idsa (infectious disease),
    gi (ACG/AGA), gold_gina (COPD/asthma), apa (psychiatry), nice (UK, all areas).

    Args:
        query: The clinical topic, e.g. "acne vulgaris management".
        body: Optional body key from the list above. Omit to search all bodies.
        years: Restrict to the last N years. Default 10 — guidelines go stale.
        max_results: How many to return (1-10). Default 5.
    """
    max_results = clamp(max_results, 1, 10, 5)
    years = clamp(years, 0, 50, 10)

    body_filter = ""
    resolved = None
    if (body or "").strip():
        resolved = _resolve_body(body)
        if resolved is None:
            return (
                f"Unknown guideline body {body!r}. Available bodies:\n"
                f"{_body_menu()}\n\n"
                "Re-run with one of these keys, or omit `body` to search all."
            )
        body_filter = resolved.pubmed

    try:
        articles = ncbi.search_guidelines(
            query, body_filter=body_filter, years=years, max_results=max_results
        )
        # Recommendation statements are not consistently indexed with a
        # guideline publication type. If the strict search is empty but we do
        # have a body, retry without the type filter before giving up.
        if not articles and body_filter:
            articles = ncbi.search_body_publications(
                body_filter, query, years=years, max_results=max_results
            )
    except ncbi.NCBIError as exc:
        return f"Guideline search failed: {exc}"

    header = ""
    if resolved is not None:
        note = (
            f"\nAccess note: {resolved.access_note}"
            if resolved.access == registry.CITE_ONLY
            else ""
        )
        header = (
            f"Issuing body: {resolved.name} — {resolved.domain}\n"
            f"Official guidelines page (cite this alongside any abstract below): "
            f"{resolved.url}{note}\n\n"
        )

    if not articles:
        return (
            header
            + f"No guideline records found in MEDLINE for {query!r}"
            + (f" from {resolved.name}" if resolved else "")
            + ".\n"
            + (
                "The body's own site may still carry a relevant guideline — "
                f"link the user to {resolved.url} rather than asserting a "
                "recommendation.\n"
                if resolved
                else "Try a broader topic, widen `years`, or drop the `body` filter.\n"
            )
        )
    return header + format_articles(articles, "")


@tool
def search_uspstf(query: str, max_results: int = 5) -> str:
    """TIER 3 — U.S. Preventive Services Task Force recommendations.

    THE authority for screening and prevention questions in US practice: cancer
    screening, statin and aspirin prevention, screening for depression, diabetes,
    osteoporosis, STIs, and so on. Use this for anything shaped like "should
    person X be screened for Y" or "at what age should screening start".

    USPSTF recommendations carry a letter grade that drives both practice and
    insurance coverage, so always report the grade when the abstract gives it:
      A — recommended, high certainty of substantial net benefit
      B — recommended, moderate certainty or moderate benefit
      C — offer selectively based on individual circumstances
      D — recommended AGAINST
      I — insufficient evidence to assess the balance of benefit and harm
    Grades A and B are the ones covered without cost sharing under the ACA.

    Args:
        query: The screening or prevention topic, e.g. "colorectal cancer screening".
        max_results: How many recommendation records to return (1-10). Default 5.
    """
    body = registry.BODIES_BY_KEY["uspstf"]
    max_results = clamp(max_results, 1, 10, 5)
    try:
        articles = ncbi.search_body_publications(
            body.pubmed, query, years=0, max_results=max_results
        )
    except ncbi.NCBIError as exc:
        return f"USPSTF search failed: {exc}"

    header = (
        "USPSTF recommendations are versioned and superseded over time. Check "
        "the date on any record below and confirm it is the current version at "
        f"{body.url}\n\n"
    )
    if not articles:
        return (
            header
            + f"No USPSTF records found for {query!r}. The Task Force may not "
            "cover this topic — say so rather than inferring a grade, and "
            "consider search_guidelines for another body."
        )
    return header + format_articles(articles, "")


TOOLS = [search_guidelines, search_uspstf]

LABELS = {
    "search_guidelines": "Guidelines",
    "search_uspstf": "USPSTF",
}
