"""Medical evidence agent — a LangGraph assistant over a tiered source map."""

__all__ = [
    "ncbi",         # Tier 1 & 3 client: NCBI E-utilities
    "drugs",        # Tier 4 client: RxNorm, DailyMed/openFDA, Drugs@FDA, FAERS
    "calculators",  # Tier 2: validated scores from published formulas
    "registry",     # the source map as data — access terms and guideline bodies
    "tools",        # the tiered @tool surface
    "graph",
    "prompts",
    "streaming",    # LangGraph stream → the UI's event vocabulary
]
