"""
Offline tests for the tiered source structure — no network, no OpenAI key.

Run:  python tests/test_tiers.py

Covers the three things that can break silently:
  * the tool registry — every tool labelled, tiered, and uniquely named;
  * the calculators — checked against published reference values, because a
    wrong score looks exactly like a right one;
  * the result-block contract — every tier's formatter must round-trip through
    ``parse_result_blocks``, or its citations vanish from the web UI.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import calculators, registry  # noqa: E402
from agent.tools import (  # noqa: E402
    ALL_TOOLS,
    TOOL_LABELS,
    TOOL_TIERS,
    Record,
    format_records,
    parse_result_blocks,
)
from agent.tools import tier2_reference, directory  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


# --------------------------------------------------------------------------- #
# Tool registry
# --------------------------------------------------------------------------- #
def test_tool_registry() -> None:
    names = [t.name for t in ALL_TOOLS]
    check(len(names) == len(set(names)), f"duplicate tool names: {names}")
    check(set(names) == set(TOOL_LABELS), "TOOL_LABELS does not cover every tool")
    check(set(names) == set(TOOL_TIERS), "TOOL_TIERS does not cover every tool")

    for tier in (1, 2, 3, 4):
        check(
            any(t == tier for t in TOOL_TIERS.values()),
            f"tier {tier} has no tools",
        )

    for tool in ALL_TOOLS:
        check(bool(tool.description), f"{tool.name} has no description")
        # The model routes on the tier marker in the docstring.
        check(
            "TIER" in tool.description.upper(),
            f"{tool.name} description does not state its tier",
        )
    print(f"tool registry OK ({len(names)} tools across 4 tiers + cross-tier)")


def test_registry_access_terms() -> None:
    valid = {registry.INGESTIBLE, registry.CITE_ONLY, registry.LICENSED}
    for source in registry.ALL_SOURCES:
        check(source.access in valid, f"{source.key} has bogus access {source.access!r}")
        check(bool(source.url), f"{source.key} has no URL")
        check(source.tier in registry.TIER_NAMES, f"{source.key} has bogus tier")
        # A licensed source must never claim a tool — that's the whole point.
        if source.access == registry.LICENSED:
            check(not source.tool, f"licensed source {source.key} claims a tool")

    # Every tool named in the registry must actually exist.
    tool_names = {t.name for t in ALL_TOOLS}
    for source in registry.ALL_SOURCES:
        if source.tool:
            check(
                source.tool in tool_names,
                f"{source.key} points at missing tool {source.tool}",
            )

    licensed = [s.name for s in registry.ALL_SOURCES if s.access == registry.LICENSED]
    check(len(licensed) >= 3, "expected UpToDate, DynaMed and Lexicomp as licensed")
    print(f"registry access terms OK ({len(licensed)} licensed, not connected)")


def test_guideline_bodies() -> None:
    for body in registry.GUIDELINE_BODIES:
        check(bool(body.pubmed), f"{body.key} has no PubMed fragment")
        check(body.pubmed.count("(") == body.pubmed.count(")"),
              f"{body.key} has unbalanced parens in its PubMed fragment")
    keys = [b.key for b in registry.GUIDELINE_BODIES]
    check(len(keys) == len(set(keys)), "duplicate guideline body keys")
    for expected in ("uspstf", "aad", "headache", "obesity"):
        check(expected in registry.BODIES_BY_KEY, f"missing vertical: {expected}")
    print(f"guideline bodies OK ({len(keys)} bodies)")


def test_prompt_lists_every_tool() -> None:
    from agent.prompts import SYSTEM_PROMPT

    for tool in ALL_TOOLS:
        check(
            tool.name in SYSTEM_PROMPT,
            f"{tool.name} is not mentioned in the system prompt",
        )
    for body in registry.GUIDELINE_BODIES:
        check(body.key in SYSTEM_PROMPT, f"body {body.key} missing from prompt")
    print("system prompt covers every tool and guideline body OK")


# --------------------------------------------------------------------------- #
# Calculators — reference values from the source publications
# --------------------------------------------------------------------------- #
REFERENCE_CASES = [
    # (calculator, inputs, substring that must appear in the value)
    # ACC/AHA published reference case for the Pooled Cohort Equations.
    ("ascvd", dict(age=55, sex="male", race="white", total_cholesterol_mg_dl=213,
                   hdl_mg_dl=50, systolic_bp=120, on_bp_medication=False,
                   smoker=False, diabetes=False), "5.4%"),
    ("ascvd", dict(age=55, sex="female", race="white", total_cholesterol_mg_dl=213,
                   hdl_mg_dl=50, systolic_bp=120, on_bp_medication=False,
                   smoker=False, diabetes=False), "2.1%"),
    # CKD-EPI 2021: a 55-year-old male at Scr 1.0 sits just under 90.
    ("ckd_epi", dict(age=55, sex="male", creatinine_mg_dl=1.0), "89"),
    ("ckd_epi", dict(age=55, sex="female", creatinine_mg_dl=1.0), "67"),
    # Cockcroft-Gault: ((140-55) x 80) / (72 x 1.0) = 94.4
    ("cockcroft_gault", dict(age=55, sex="male", weight_kg=80,
                             creatinine_mg_dl=1.0), "94"),
    ("bmi", dict(weight_kg=80, height_cm=180), "24.7"),
    # FIB-4: (55 x 40) / (200 x sqrt(30)) = 2.01
    ("fib4", dict(age=55, ast_u_l=40, alt_u_l=30, platelets_10e9_l=200), "2.01"),
    # Age 76 (2) + female (1) + CHF (1) + hypertension (1) = 5
    ("cha2ds2_vasc", dict(age=76, sex="female", chf=True, hypertension=True,
                          diabetes=False, stroke_or_tia=False,
                          vascular_disease=False), "5"),
    # Urea + RR>=30 + age>=65 = 3
    ("curb65", dict(age=70, confusion=False, urea_over_7=True, resp_rate=32,
                    systolic_bp=100, diastolic_bp=70), "3"),
    # DVT signs (3) + PE most likely (3) + HR>100 (1.5) = 7.5
    ("wells_pe", dict(dvt_signs=True, pe_most_likely=True, heart_rate=110,
                      immobilization_or_surgery=False, previous_pe_dvt=False,
                      hemoptysis=False, malignancy=False), "7.5"),
    # Cancer + tenderness + calf swelling = 3
    ("wells_dvt", dict(active_cancer=True, paralysis_or_cast=False,
                       bedridden_or_surgery=False, localized_tenderness=True,
                       entire_leg_swollen=False, calf_swelling=True,
                       pitting_edema=False, collateral_veins=False,
                       previous_dvt=False,
                       alternative_diagnosis_likely=False), "3"),
    # Age 30 scores 0; four clinical criteria = 4
    ("centor", dict(age=30, tonsillar_exudate=True, tender_nodes=True,
                    fever=True, cough=False), "4"),
    ("phq9", {f"q{i}": 2 for i in range(1, 10)}, "18"),
]


def test_calculator_reference_values() -> None:
    for key, inputs, expected in REFERENCE_CASES:
        result = calculators.run(key, inputs)
        check(
            expected in result.value,
            f"{key}: expected {expected!r} in {result.value!r}",
        )
        check(bool(result.interpretation), f"{key} produced no interpretation")
    print(f"calculator reference values OK ({len(REFERENCE_CASES)} cases)")


def test_calculator_input_validation() -> None:
    # Missing input is refused, not defaulted to zero.
    try:
        calculators.run("bmi", {"weight_kg": 80})
    except calculators.CalculatorError as exc:
        check("height_cm" in str(exc), f"error should name the missing input: {exc}")
    else:
        raise AssertionError("missing input silently accepted")

    # Out-of-range input is refused.
    try:
        calculators.run("bmi", {"weight_kg": 80, "height_cm": 5})
    except calculators.CalculatorError:
        pass
    else:
        raise AssertionError("out-of-range height accepted")

    # Unknown calculator names the alternatives.
    try:
        calculators.run("does_not_exist", {})
    except calculators.CalculatorError as exc:
        check("cha2ds2_vasc" in str(exc), "unknown-calculator error should list options")
    else:
        raise AssertionError("unknown calculator accepted")

    # Strings and loose booleans coerce the way an LLM will send them.
    result = calculators.run(
        "cha2ds2_vasc",
        dict(age="76", sex="Female", chf="yes", hypertension="true",
             diabetes="no", stroke_or_tia=0, vascular_disease=False),
    )
    check("5" in result.value, f"string coercion changed the score: {result.value}")
    print("calculator input validation OK")


def test_cha2ds2_vasc_sex_threshold() -> None:
    """Female sex alone must not trigger an anticoagulation recommendation."""
    base = dict(chf=False, hypertension=False, diabetes=False,
                stroke_or_tia=False, vascular_disease=False)
    female = calculators.run("cha2ds2_vasc", dict(age=50, sex="female", **base))
    check("1" in female.value, f"expected score 1, got {female.value}")
    check(
        "No anticoagulation" in female.interpretation,
        f"female sex alone should not indicate anticoagulation: {female.interpretation}",
    )
    print("CHA2DS2-VASc sex threshold OK")


def test_phq9_item9_escalates() -> None:
    result = calculators.run("phq9", {**{f"q{i}": 0 for i in range(1, 10)}, "q9": 1})
    check(
        any("ITEM 9" in c for c in result.caveats),
        "a positive item 9 must raise a suicide-risk caveat regardless of total",
    )
    print("PHQ-9 item 9 escalation OK")


# --------------------------------------------------------------------------- #
# The shared result-block contract
# --------------------------------------------------------------------------- #
def test_record_round_trip() -> None:
    records = [
        Record(title="First", meta="a · b · 2024", body="Body one.",
               url="https://example.org/1"),
        Record(title="Second", meta="c · 2023", body="Body two.\nSecond line.",
               url="https://example.org/2"),
    ]
    parsed = parse_result_blocks(format_records(records, "empty"))
    check(len(parsed) == 2, f"expected 2 records, got {len(parsed)}")
    check(parsed[0]["title"] == "First", parsed[0]["title"])
    check(parsed[0]["url"] == "https://example.org/1", parsed[0]["url"])
    check(parsed[1]["meta"] == "c · 2023", parsed[1]["meta"])
    check("Second line." in parsed[1]["snippet"], parsed[1]["snippet"])
    print("Record round-trip OK")


def test_preamble_does_not_eat_first_result() -> None:
    """Tier 3 and 4 tools prepend context; the first result must survive it."""
    body = format_records(
        [Record(title="Only", meta="m", body="b", url="https://example.org/x")],
        "empty",
    )
    parsed = parse_result_blocks("Issuing body: Someone\nSee https://x\n\n" + body)
    check(len(parsed) == 1, f"preamble swallowed the first result: {parsed}")
    check(parsed[0]["title"] == "Only", parsed[0]["title"])
    print("preamble-tolerant parsing OK")


def test_empty_output_parses_to_nothing() -> None:
    check(parse_result_blocks("") == [], "empty string should parse to no records")
    check(
        parse_result_blocks("No PubMed results found for: 'zzz'") == [],
        "an error string must not parse as a source card",
    )
    print("empty and error output parse to no sources OK")


# --------------------------------------------------------------------------- #
# Tool behaviour that does not need the network
# --------------------------------------------------------------------------- #
def test_calculator_tool_self_documents() -> None:
    catalog = tier2_reference.clinical_calculator.invoke({})
    for key in calculators.CALCULATORS:
        check(key in catalog, f"catalog omits {key}")
    check("cha2ds2_vasc" in catalog and "sex" in catalog, "catalog omits inputs")

    computed = tier2_reference.clinical_calculator.invoke(
        {"calculator": "bmi", "inputs": {"weight_kg": 80, "height_cm": 180}}
    )
    parsed = parse_result_blocks(computed)
    check(len(parsed) == 1, f"calculator output is not a source card: {computed[:200]}")
    check("24.7" in parsed[0]["title"], parsed[0]["title"])

    bad = tier2_reference.clinical_calculator.invoke(
        {"calculator": "bmi", "inputs": {"weight_kg": 80}}
    )
    check("height_cm" in bad, "missing-input guidance should name the input")
    check(parse_result_blocks(bad) == [], "an input error must not become a citation")
    print("clinical_calculator self-documentation and error paths OK")


def test_source_directory_reports_licensed_sources() -> None:
    everything = directory.source_directory.invoke({})
    for name in ("UpToDate", "DynaMed", "Lexicomp", "Cochrane", "DailyMed"):
        check(name in everything, f"source_directory omits {name}")

    uptodate = directory.source_directory.invoke({"query": "uptodate"})
    check("NOT connected" in uptodate, "UpToDate must be reported as unavailable")

    interactions = directory.source_directory.invoke({"query": "interaction"})
    check(
        "Lexicomp" in interactions or "Micromedex" in interactions,
        "an interaction query should surface the licensed checkers",
    )

    tier4 = directory.source_directory.invoke({"tier": 4})
    check("DailyMed" in tier4 and "UpToDate" not in tier4, "tier filter leaked")

    unknown = directory.source_directory.invoke({"query": "zzzznotasource"})
    check("No source in the map matches" in unknown, unknown[:120])
    print("source_directory OK")


def test_no_interaction_checking_tool() -> None:
    """The source map says do not ship interaction checks. Enforce it."""
    for tool in ALL_TOOLS:
        check(
            "interaction" not in tool.name.lower(),
            f"{tool.name} looks like an interaction checker — the source map "
            "requires a licensed database for that",
        )
    print("no interaction-checking tool is exposed OK")


if __name__ == "__main__":
    test_tool_registry()
    test_registry_access_terms()
    test_guideline_bodies()
    test_prompt_lists_every_tool()
    test_calculator_reference_values()
    test_calculator_input_validation()
    test_cha2ds2_vasc_sex_threshold()
    test_phq9_item9_escalates()
    test_record_round_trip()
    test_preamble_does_not_eat_first_result()
    test_empty_output_parses_to_nothing()
    test_calculator_tool_self_documents()
    test_source_directory_reports_licensed_sources()
    test_no_interaction_checking_tool()
    print("\nAll tier tests passed.")
