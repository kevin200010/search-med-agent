"""
Tier 4 — drug and formulary data.

Four free NLM/FDA APIs, wrapped as four tools: name normalization (RxNorm),
label data (DailyMed/openFDA SPL), approval and generic status (Drugs@FDA), and
post-marketing adverse events (openFDA FAERS).

There is no drug-drug interaction tool, on purpose. The source map is explicit
that production-grade interaction checking needs a Lexicomp or Micromedex
license and that interaction checks must not ship on LLM output alone. The
label's own interactions section is available through ``lookup_drug_label``,
clearly labelled as label text rather than a checked interaction, and the system
prompt tells the agent to refer interaction questions to a pharmacist.
"""
from __future__ import annotations

from langchain_core.tools import tool

from .. import drugs
from .formatting import Record, clamp, format_records


@tool
def normalize_drug_name(name: str) -> str:
    """TIER 4 — RxNorm. Resolve any drug name to its standard concept: RxCUI,
    active ingredients, brand names, and available dose forms.

    Call this FIRST when a user names a drug you are not certain about — a brand
    name, a combination product, or a possible misspelling. The normalized
    ingredient name is what the other Tier 4 tools search on, so normalizing
    first makes the label and adverse-event lookups far more likely to hit.

    Also the right tool for "is X the same as Y", "what is the generic for X",
    and "what brands contain X".

    Args:
        name: The drug name as the user wrote it.
    """
    try:
        concept = drugs.normalize_drug(name)
    except drugs.DrugDataError as exc:
        return f"RxNorm lookup failed: {exc}"

    if not concept.rxcui:
        if concept.suggestions:
            return (
                f"No RxNorm concept matched {name!r}. Did you mean: "
                + ", ".join(concept.suggestions)
                + "? Ask the user to confirm before looking anything else up."
            )
        return (
            f"No RxNorm concept matched {name!r}. It may be a non-US product, a "
            "supplement, or a misspelling — ask the user to clarify rather than "
            "guessing the ingredient."
        )

    lines = [f"RxCUI {concept.rxcui} · term type {concept.tty or 'unknown'}"]
    if concept.ingredients:
        lines.append("Active ingredient(s): " + ", ".join(concept.ingredients))
    if concept.brands:
        lines.append("Brand names: " + ", ".join(concept.brands))
    if concept.dose_forms:
        lines.append("Dose forms: " + ", ".join(concept.dose_forms))

    return format_records(
        [
            Record(
                title=concept.name,
                meta=f"RxNorm · RxCUI {concept.rxcui}",
                body="\n".join(lines),
                url=concept.url,
            )
        ],
        "",
    )


@tool
def lookup_drug_label(drug: str, sections: str = "") -> str:
    """TIER 4 — the FDA structured product label via DailyMed/openFDA. The
    authoritative source for indications, contraindications, boxed warnings,
    and dosing.

    This is the backbone of any contraindication or dosing question. The label
    is a regulatory document, not a literature summary: when it and a study
    disagree about approved use, the label defines what the drug is APPROVED
    for, while the literature may describe off-label use. Say which you are
    quoting.

    Returns the boxed warning first when one exists — never omit a boxed
    warning from your answer if the label carries one.

    Args:
        drug: Generic or brand name. Run normalize_drug_name first if unsure.
        sections: Optional comma-separated filter to keep the response focused,
            from: boxed_warning, indications_and_usage, contraindications,
            warnings_and_cautions, dosage_and_administration,
            dosage_forms_and_strengths, drug_interactions,
            use_in_specific_populations, pregnancy, adverse_reactions.
            Omit for all sections.
    """
    wanted = [s.strip().lower() for s in (sections or "").split(",") if s.strip()]
    try:
        label = drugs.fetch_drug_label(drug, sections=wanted)
    except drugs.DrugDataError as exc:
        return f"Drug label lookup failed: {exc}"

    if label is None:
        return (
            f"No FDA label found for {drug!r}. Try normalize_drug_name to get "
            "the generic ingredient name, then look up that. Non-US drugs, "
            "supplements, and compounded products have no FDA label."
        )
    if not label.sections:
        return (
            f"An FDA label exists for {drug!r} (set id {label.set_id}) but the "
            "requested sections are empty. Retry without the `sections` filter."
        )

    body = "\n\n".join(f"{title}\n{text}" for title, text in label.sections)
    if any("interaction" in t.lower() for t, _ in label.sections):
        body += (
            "\n\nNOTE: the interactions text above is the label's own section. "
            "It is not a checked interaction screen. Do not present it as a "
            "complete interaction check — refer the user to a pharmacist or a "
            "licensed interaction database for that."
        )

    meta_bits = [
        p
        for p in (
            "FDA structured product label",
            label.manufacturer,
            label.route.title() if label.route else "",
            f"Label version {label.effective_time}" if label.effective_time else "",
        )
        if p
    ]
    return format_records(
        [Record(title=label.title, meta=" · ".join(meta_bits), body=body, url=label.url)],
        "",
    )


@tool
def check_drug_approval(drug: str, max_results: int = 5) -> str:
    """TIER 4 — Drugs@FDA. Approval status, sponsor, marketing status, and
    whether generics exist.

    Use for "is X approved", "is X available as a generic", "who makes X",
    "was X withdrawn", and formulary questions where cost turns on generic
    availability (ANDA applications are generics; NDA/BLA are brand).

    Args:
        drug: Generic or brand name.
        max_results: How many application records to return (1-10). Default 5.
    """
    try:
        approvals = drugs.fetch_approvals(drug, limit=clamp(max_results, 1, 10, 5))
    except drugs.DrugDataError as exc:
        return f"Drugs@FDA lookup failed: {exc}"

    if not approvals:
        return (
            f"No Drugs@FDA application found for {drug!r}. It may not be "
            "FDA-approved, may be a supplement or non-US product, or may be "
            "named differently — try normalize_drug_name."
        )

    generics = sum(1 for a in approvals if a.is_generic)
    records = []
    for a in approvals:
        lines = [f"Application: {a.application_number} ({'generic' if a.is_generic else 'brand/originator'})"]
        if a.sponsor:
            lines.append(f"Sponsor: {a.sponsor}")
        if a.ingredients:
            lines.append("Ingredients: " + "; ".join(a.ingredients[:6]))
        if a.dosage_forms:
            lines.append("Dosage forms: " + ", ".join(a.dosage_forms[:6]))
        if a.marketing_status:
            lines.append("Marketing status: " + ", ".join(a.marketing_status))
        if a.first_approval:
            lines.append(f"Original approval date: {a.first_approval}")
        records.append(
            Record(
                title=(a.brand_names[0] if a.brand_names else a.application_number),
                meta=f"Drugs@FDA · {a.sponsor or 'unknown sponsor'}",
                body="\n".join(lines),
                url=a.url,
            )
        )

    summary = (
        f"{len(approvals)} application(s) matched, {generics} of them generic "
        f"(ANDA). Marketing status of 'Discontinued' means that specific "
        f"product is no longer marketed, not that the drug is unavailable.\n\n"
    )
    return summary + format_records(records, "")


@tool
def search_adverse_events(drug: str, max_results: int = 15) -> str:
    """TIER 4 — openFDA FAERS. The most frequently reported adverse events for a
    drug from post-marketing surveillance.

    Use for "what side effects do people report with X" and for signal-spotting
    on newer drugs where trial data is thin.

    READ THE CAVEAT BEFORE USING THE NUMBERS. These are spontaneous reports.
    They have no denominator, so they are NOT incidence rates and cannot be
    turned into percentages or compared between drugs. Report volume tracks
    market size, media attention, and litigation as much as biology, and a
    report is not evidence of causation. For incidence, use the label's adverse
    reactions section (lookup_drug_label) or a trial from Tier 1.

    Args:
        drug: Generic or brand name.
        max_results: How many distinct reactions to return (1-25). Default 15.
    """
    try:
        events = drugs.fetch_adverse_events(drug, limit=clamp(max_results, 1, 25, 15))
    except drugs.DrugDataError as exc:
        return f"Adverse event lookup failed: {exc}"

    if not events.reactions:
        return (
            f"No FAERS reports found for {drug!r}. Try normalize_drug_name for "
            "the generic ingredient name and search that."
        )

    ranked = "\n".join(
        f"{i}. {term.title()} — {count:,} reports"
        for i, (term, count) in enumerate(events.reactions, 1)
    )
    body = (
        f"Total FAERS reports naming this drug: {events.total_reports:,}"
        + (
            f" ({events.serious_reports:,} flagged serious)"
            if events.serious_reports
            else ""
        )
        + f"\n\nMost frequently reported reactions:\n{ranked}\n\n"
        "CAVEAT — these are voluntary post-marketing reports with no "
        "denominator. They are not incidence rates, cannot be expressed as "
        "percentages of patients treated, and do not establish that the drug "
        "caused the event. Present them as 'most commonly reported', never as "
        "'X% of patients experience'."
    )
    return format_records(
        [
            Record(
                title=f"FAERS adverse event reports: {events.drug}",
                meta="openFDA · post-marketing spontaneous reports",
                body=body,
                url=events.url,
            )
        ],
        "",
    )


TOOLS = [
    normalize_drug_name,
    lookup_drug_label,
    check_drug_approval,
    search_adverse_events,
]

LABELS = {
    "normalize_drug_name": "RxNorm",
    "lookup_drug_label": "FDA label",
    "check_drug_approval": "Drugs@FDA",
    "search_adverse_events": "FAERS",
}
