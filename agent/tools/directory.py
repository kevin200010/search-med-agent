"""
Cross-tier — the source map itself, exposed as a tool.

Roughly half the sources in the map are not tool-backed: UpToDate and DynaMed
are licensed, Merck Manual has no API, Lexicomp is deliberately excluded. The
agent still needs to know they exist, because the honest answer to "what does
UpToDate say" is "that is the authority here, we do not have a license, here is
the link" — not silence, and certainly not a guess.

So this tool reports the map: which source owns a question, whether it is
tool-backed, ingestible, cite-only, or licensed, and where the canonical
document lives.
"""
from __future__ import annotations

from langchain_core.tools import tool

from .. import registry


_ACCESS_LABEL = {
    registry.INGESTIBLE: "connected — searchable through a tool",
    registry.CITE_ONLY: "cite-and-link only — abstracts or links, no full text",
    registry.LICENSED: "licensed — NOT connected, cannot be searched",
}


def _render(source: registry.Source) -> str:
    lines = [
        f"**{source.name}** (Tier {source.tier} — {registry.TIER_NAMES[source.tier]})",
        f"  Use: {source.use}",
        f"  Access: {_ACCESS_LABEL[source.access]}",
        f"  Note: {source.access_note}",
        f"  URL: {source.url}",
    ]
    if source.tool:
        lines.append(f"  Tool: {source.tool}")
    return "\n".join(lines)


def _matches(source: registry.Source, query: str) -> bool:
    haystack = " ".join(
        (source.key, source.name, source.use, source.access_note, source.tool)
    ).lower()
    return all(word in haystack for word in query.split())


@tool
def source_directory(query: str = "", tier: int = 0) -> str:
    """CROSS-TIER — the source map: which sources exist, which are connected,
    and which are licensed or paywalled.

    Use this when:
    - a user asks where your information comes from, or which sources you cover;
    - a user asks what UpToDate, DynaMed, Lexicomp, Micromedex, or the Merck
      Manual says. Those are NOT connected. Report that honestly and give the
      link — never invent their content;
    - you need to know which professional body owns a clinical domain before
      calling search_guidelines;
    - a user asks about drug INTERACTIONS. Interaction checking is deliberately
      not implemented: it requires a licensed database, and this system must not
      produce interaction checks from model output. Say so and point to a
      pharmacist or a licensed checker.

    Args:
        query: Optional keyword — a source name ("uptodate"), a clinical domain
            ("dermatology"), or a concern ("interaction"). Omit to list everything.
        tier: Optional tier filter, 1-4. 1 primary literature, 2 point-of-care
            reference, 3 guidelines, 4 drug and formulary data. 0 for all tiers.
    """
    query = (query or "").strip().lower()
    try:
        tier = int(tier)
    except (TypeError, ValueError):
        tier = 0

    sources = registry.ALL_SOURCES
    if tier in registry.TIER_NAMES:
        sources = [s for s in sources if s.tier == tier]
    if query:
        matched = [s for s in sources if _matches(s, query)]
        if not matched:
            # Fall back to any single word matching, then to the full listing.
            matched = [
                s for s in sources if any(_matches(s, w) for w in query.split())
            ]
        if matched:
            sources = matched
        else:
            return (
                f"No source in the map matches {query!r}"
                + (f" in tier {tier}" if tier else "")
                + ".\n\nThe map covers: primary literature (Tier 1), "
                "point-of-care reference (Tier 2), guideline bodies (Tier 3), "
                "and drug/formulary data (Tier 4). Call source_directory with "
                "no arguments to see everything."
            )

    by_tier: dict[int, list[registry.Source]] = {}
    for source in sources:
        by_tier.setdefault(source.tier, []).append(source)

    blocks = []
    for tier_num in sorted(by_tier):
        blocks.append(
            f"## Tier {tier_num} — {registry.TIER_NAMES[tier_num]}\n\n"
            + "\n\n".join(_render(s) for s in by_tier[tier_num])
        )

    footer = (
        "\n\nSources marked 'licensed' are not connected and must never be "
        "quoted or paraphrased — name them as the authority and link them. "
        "Sources marked 'cite-and-link only' give you abstracts; do not claim "
        "to have read their full text."
    )
    return "\n\n".join(blocks) + footer


TOOLS = [source_directory]

LABELS = {"source_directory": "Source map"}
