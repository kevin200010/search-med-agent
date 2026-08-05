"""
Live smoke test — hits the real NCBI, RxNorm, DailyMed and openFDA APIs.

Run on a machine with internet access (no OpenAI key needed):

    python tests/live_check.py            # every tier
    python tests/live_check.py 4          # just tier 4

It invokes each tool the way the agent does and reports whether the output
parses back into citable source records, which is what the web UI needs.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.registry import TIER_NAMES  # noqa: E402
from agent.tools import ALL_TOOLS, TOOL_TIERS  # noqa: E402
from agent.tools.formatting import parse_result_blocks  # noqa: E402

TOOLS = {t.name: t for t in ALL_TOOLS}

# One representative call per tool, in tier order.
CHECKS = [
    ("search_statpearls", {"query": "community acquired pneumonia", "max_results": 3}),
    ("search_pubmed", {"query": "metformin cardiovascular outcomes", "max_results": 2}),
    ("search_cochrane_reviews",
     {"query": "amitriptyline migraine prophylaxis", "max_results": 2}),
    ("search_landmark_trials",
     {"query": "semaglutide cardiovascular outcomes", "max_results": 2}),
    ("search_pmc_fulltext",
     {"query": "sepsis early goal directed therapy", "max_results": 1}),
    ("clinical_calculator",
     {"calculator": "cha2ds2_vasc",
      "inputs": {"age": 76, "sex": "female", "chf": True, "hypertension": True,
                 "diabetes": False, "stroke_or_tia": False,
                 "vascular_disease": False}}),
    ("search_guidelines",
     {"query": "acne vulgaris management", "body": "aad", "max_results": 2}),
    ("search_uspstf", {"query": "colorectal cancer screening", "max_results": 2}),
    ("normalize_drug_name", {"name": "Ozempic"}),
    ("lookup_drug_label",
     {"drug": "metformin", "sections": "boxed_warning,contraindications"}),
    ("check_drug_approval", {"drug": "semaglutide", "max_results": 3}),
    ("search_adverse_events", {"drug": "semaglutide", "max_results": 5}),
    ("source_directory", {"query": "uptodate"}),
]


def main() -> int:
    wanted = {int(a) for a in sys.argv[1:] if a.isdigit()}
    failures = []
    current_tier = None

    for name, args in CHECKS:
        tier = TOOL_TIERS[name]
        if wanted and tier not in wanted:
            continue
        if tier != current_tier:
            current_tier = tier
            heading = TIER_NAMES.get(tier, "Cross-tier")
            print(f"\n=== Tier {tier or '—'}: {heading} ===")

        started = time.monotonic()
        try:
            output = TOOLS[name].invoke(args)
        except Exception as exc:  # a live API is allowed to be down; report it
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            print(f"  x {name:24} raised {type(exc).__name__}: {exc}")
            continue

        elapsed = time.monotonic() - started
        records = parse_result_blocks(output)
        first_line = output.splitlines()[0] if output.strip() else ""
        empty = first_line.lower().startswith(("no ", "unknown ", "cannot ")) or (
            "failed:" in first_line.lower()
        )
        print(
            f"  {'x' if empty else '+'} {name:24} {len(output):>6} chars · "
            f"{len(records)} citable record(s) · {elapsed:.1f}s"
        )
        if empty:
            failures.append(f"{name}: {first_line[:100]}")
        for record in records[:2]:
            print(f"      - {record['title'][:70]}")
            if record["url"]:
                print(f"        {record['url']}")

    print()
    if failures:
        print(f"{len(failures)} check(s) returned nothing usable:")
        for f in failures:
            print(f"  - {f}")
        print(
            "\nA single empty result may just be a thin query; a whole tier "
            "failing points at an API or network problem."
        )
        return 1
    print("Live check complete — every tier returned citable records.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
