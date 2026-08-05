"""
The tool surface, assembled from the four source tiers.

Each tier module owns its tools and their display labels; this module is only
the assembly point plus the public names the rest of the app imports.

    Tier 1  tier1_literature   primary literature & synthesis
    Tier 2  tier2_reference    point-of-care reference (calculators)
    Tier 3  tier3_guidelines   professional-body guidelines
    Tier 4  tier4_drugs        drug & formulary data
    —       directory          the source map itself, cross-tier

Adding a source: put it in :mod:`agent.registry` with its access terms, add the
``@tool`` to the tier module it belongs to, list it in that module's ``TOOLS``
and ``LABELS``. It gets picked up here automatically.
"""
from __future__ import annotations

from . import directory, tier1_literature, tier2_reference, tier3_guidelines, tier4_drugs
from .formatting import RESULT_SEP, Record, format_articles, format_records, parse_result_blocks


TIERS = {
    1: tier1_literature,
    2: tier2_reference,
    3: tier3_guidelines,
    4: tier4_drugs,
}

# Ordered by tier so the model sees the intended escalation path first.
ALL_TOOLS = (
    tier1_literature.TOOLS
    + tier2_reference.TOOLS
    + tier3_guidelines.TOOLS
    + tier4_drugs.TOOLS
    + directory.TOOLS
)

# Human-readable labels for the UIs (CLI trace and web tool cards).
TOOL_LABELS = {
    **tier1_literature.LABELS,
    **tier2_reference.LABELS,
    **tier3_guidelines.LABELS,
    **tier4_drugs.LABELS,
    **directory.LABELS,
}

# Which tier a tool belongs to, for grouping in the UIs. 0 = cross-tier.
TOOL_TIERS = {
    **{t.name: tier for tier, module in TIERS.items() for t in module.TOOLS},
    **{t.name: 0 for t in directory.TOOLS},
}

__all__ = [
    "ALL_TOOLS",
    "TOOL_LABELS",
    "TOOL_TIERS",
    "TIERS",
    "RESULT_SEP",
    "Record",
    "format_articles",
    "format_records",
    "parse_result_blocks",
]
