"""
Tier 1 — primary literature and synthesis.

The evidence tier. Everything here is reached through the free NCBI E-utilities
API: no scraping, no keys. Cochrane and the major journals are paywalled at full
text, so those tools deliberately return abstract-level records only, which is
the licensed cite-and-link path the source map calls for.
"""
from __future__ import annotations

from langchain_core.tools import tool

from .. import ncbi
from .formatting import clamp, format_articles


@tool
def search_statpearls(query: str, max_results: int = 5) -> str:
    """TIER 1 — StatPearls (NCBI Bookshelf). Broad, current, peer-reviewed
    condition summaries. START HERE for general background on a condition:
    definition, etiology, presentation, evaluation, and management overview.

    This is the general-knowledge layer. Use it before primary literature so
    you have the shape of the topic before you go looking for specific trials.

    Args:
        query: The condition or topic to look up.
        max_results: How many chapters to return (1-8). Default 5.
    """
    try:
        results = ncbi.search_statpearls(query, max_results=clamp(max_results, 1, 8, 5))
    except ncbi.NCBIError as exc:
        return f"StatPearls search failed: {exc}"
    return format_articles(results, f"No StatPearls chapters found for: {query!r}")


@tool
def search_pubmed(query: str, max_results: int = 5) -> str:
    """TIER 1 — PubMed/MEDLINE. Abstract-level evidence from the primary
    literature: clinical trials, cohort studies, meta-analyses.

    Use for specific clinical questions of the form "does A improve B in
    population C". Prefer specific queries; PubMed field tags and MeSH terms
    work here (e.g. "hypertension[Title] AND 2023:2025[dp]",
    "metformin[MeSH] AND randomized controlled trial[pt]").

    Args:
        query: The PubMed search query (keywords, MeSH terms, or field tags).
        max_results: How many articles to return (1-10). Default 5.
    """
    try:
        results = ncbi.search_pubmed(query, max_results=clamp(max_results, 1, 10, 5))
    except ncbi.NCBIError as exc:
        return f"PubMed search failed: {exc}"
    return format_articles(results, f"No PubMed results found for: {query!r}")


@tool
def search_cochrane_reviews(query: str, max_results: int = 5) -> str:
    """TIER 1 — Cochrane Library systematic reviews. The HIGHEST GRADE of
    evidence for treatment and intervention questions.

    Reach for this FIRST on "does treatment X work" questions, before
    search_pubmed. A Cochrane review supersedes the individual trials beneath
    it, so one hit here is worth several primary studies.

    Returns free abstracts via the reviews' MEDLINE records. Full Cochrane
    reviews are subscription-only — cite the abstract and link to the review;
    never claim to have read the full text.

    Args:
        query: The intervention and population, e.g. "amitriptyline migraine prophylaxis".
        max_results: How many reviews to return (1-10). Default 5.
    """
    try:
        results = ncbi.search_cochrane(query, max_results=clamp(max_results, 1, 10, 5))
    except ncbi.NCBIError as exc:
        return f"Cochrane search failed: {exc}"
    return format_articles(
        results,
        f"No Cochrane systematic reviews found for: {query!r}. "
        "Try broader intervention terms, or fall back to search_pubmed with "
        "'systematic review[pt] OR meta-analysis[pt]'.",
    )


@tool
def search_landmark_trials(query: str, max_results: int = 5) -> str:
    """TIER 1 — NEJM, JAMA, The Lancet, BMJ, Annals of Internal Medicine.
    Landmark trials and major review articles from the highest-impact journals.

    Use when a question turns on a specific practice-changing trial, or when the
    user asks what the major journals say. These journals are PAYWALLED: you get
    the abstract and a link, nothing more. Cite at abstract level and link the
    reader to the publisher. Never assert details that were not in the abstract.

    Args:
        query: The topic or trial subject.
        max_results: How many articles to return (1-10). Default 5.
    """
    try:
        results = ncbi.search_landmark_journals(
            query, max_results=clamp(max_results, 1, 10, 5)
        )
    except ncbi.NCBIError as exc:
        return f"Landmark journal search failed: {exc}"
    return format_articles(
        results, f"No major-journal articles found for: {query!r}"
    )


@tool
def search_pmc_fulltext(query: str, max_results: int = 3) -> str:
    """TIER 1 — PubMed Central open-access subset. Returns the FULL TEXT
    (excerpted) of matching articles, not just abstracts.

    ESCALATE HERE ONLY when the abstract is genuinely insufficient — you need
    methods, subgroup results, dosing detail, or the limitations section. Full
    text is expensive to read; do not use it as a first search.

    Restricted to open-access articles, so full text is legally available.

    Args:
        query: The search query.
        max_results: How many full-text articles to return (1-5). Default 3.
    """
    try:
        results = ncbi.search_pmc(query, max_results=clamp(max_results, 1, 5, 3))
    except ncbi.NCBIError as exc:
        return f"PMC search failed: {exc}"
    return format_articles(
        results, f"No open-access PMC full-text found for: {query!r}"
    )


TOOLS = [
    search_statpearls,
    search_pubmed,
    search_cochrane_reviews,
    search_landmark_trials,
    search_pmc_fulltext,
]

LABELS = {
    "search_statpearls": "StatPearls",
    "search_pubmed": "PubMed",
    "search_cochrane_reviews": "Cochrane",
    "search_landmark_trials": "Major journals",
    "search_pmc_fulltext": "PMC full text",
}
