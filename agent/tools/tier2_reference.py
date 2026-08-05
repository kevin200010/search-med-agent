"""
Tier 2 — clinical reference (point-of-care).

The source map's Tier 2 is mostly licensed: UpToDate and DynaMed need
enterprise agreements and are not wired up, and Merck Manual has no API and
unclear ingestion terms. What is free and safe to build on is MDCalc's tier —
validated calculators — which the map says to implement from the underlying
published formulas rather than scrape. That is :mod:`agent.calculators`, and
this module is its tool surface.

The licensed Tier 2 sources are still reachable as knowledge: ``source_directory``
reports what they are, why they are not connected, and where to find them, so
the agent can name UpToDate as the authority without pretending to have read it.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from .. import calculators
from .formatting import Record, format_records


def _catalog() -> str:
    """The self-documenting response when no calculator is named."""
    lines = [
        "Available calculators — call clinical_calculator again with "
        "`calculator` set to one of these keys and `inputs` filled in.",
        "",
    ]
    for calc in calculators.CALCULATORS.values():
        lines.append(f"**{calc.key}** — {calc.name}")
        lines.append(f"  Use: {calc.use}")
        lines.append("  Inputs:")
        lines.extend(f"    - {spec.describe()}" for spec in calc.inputs)
        lines.append("")
    lines.append(
        "Booleans accept true/false. Choice inputs accept the listed values. "
        "All inputs listed for a calculator are required."
    )
    return "\n".join(lines)


@tool
def clinical_calculator(calculator: str = "", inputs: Optional[dict] = None) -> str:
    """TIER 2 — validated clinical calculators and risk scores, computed
    deterministically from their published formulas.

    NEVER compute a clinical score in your head. Arithmetic errors in a risk
    score change management decisions. Call this tool instead — it returns the
    score, its interpretation, a line-by-line breakdown, and the citation.

    Call it with NO arguments to list every available calculator and the exact
    inputs each one needs. Then call it again with the values.

    Covers: BMI, creatinine clearance (Cockcroft-Gault), eGFR (CKD-EPI 2021),
    FIB-4, CHA2DS2-VASc, HAS-BLED, 10-year ASCVD risk, CURB-65, Centor/McIsaac,
    Wells for PE and DVT, and PHQ-9.

    If the user has not given you a value the calculator needs, ASK for it
    rather than assuming a default — a guessed input produces a real-looking
    but wrong score.

    Args:
        calculator: The calculator key (e.g. "cha2ds2_vasc"). Omit to list all.
        inputs: Mapping of input name to value, per the listing.
    """
    if not (calculator or "").strip():
        return _catalog()

    try:
        result = calculators.run(calculator, inputs or {})
    except calculators.CalculatorError as exc:
        return (
            f"Cannot compute: {exc}\n\n"
            "Call clinical_calculator with no arguments to see the required "
            "inputs, then ask the user for anything you are missing."
        )

    key = calculator.strip().lower().replace("-", "_").replace(" ", "_")
    spec = calculators.CALCULATORS[key]
    body = [result.interpretation]
    if result.breakdown:
        body.append("\nScore components:\n" + "\n".join(result.breakdown))
    if result.caveats:
        body.append("\nCaveats:\n" + "\n".join(f"- {c}" for c in result.caveats))
    body.append(f"\nFormula source: {spec.reference}")

    return format_records(
        [
            Record(
                title=f"{spec.name}: {result.value}",
                meta=f"Calculated · {spec.reference}",
                body="\n".join(body),
                url=spec.url,
            )
        ],
        "",
    )


TOOLS = [clinical_calculator]

LABELS = {"clinical_calculator": "Clinical calculator"}
