"""
Run the whole search-client suite and aggregate exit codes.

Run:  python tests/search/run_all.py

SEARCH_CLIENT_FINDINGS.md §7 recorded that the repository has no CI, no test
runner and no exit-code aggregation — the five existing suites are run by hand,
one command each. This is the aggregator for the search client's own tests, and
it is what a CI job should call.

Every suite here is offline. No live HTTP, no OpenAI key, no database service.
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SUITES = [
    ("contracts + raw-text guardrail", "test_contracts.py"),
    ("rate limiting + breaker", "test_ratelimit.py"),
    ("credibility scoring + ordering", "test_scoring.py"),
    ("tier routing + escalation", "test_router.py"),
    ("adapters (cassettes)", "test_adapters.py"),
    ("audit + tracing + auth", "test_audit.py"),
    ("client end to end", "test_client.py"),
]


def main() -> int:
    failed: list = []
    for label, filename in SUITES:
        print(f"\n{'=' * 70}\n{label}  ({filename})\n{'=' * 70}")
        completed = subprocess.run(
            [sys.executable, "-W", "ignore", os.path.join(HERE, filename)],
            cwd=HERE,
        )
        if completed.returncode != 0:
            failed.append(label)

    print(f"\n{'=' * 70}")
    if failed:
        print(f"FAILED: {len(failed)} of {len(SUITES)} suites")
        for label in failed:
            print(f"  - {label}")
        return 1
    print(f"All {len(SUITES)} search-client suites passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
