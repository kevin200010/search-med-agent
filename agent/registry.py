"""
The source map, as data.

Every source from the tiered source map lives here with its access terms and
official URL. Two things depend on this being data rather than prose:

* the ``source_directory`` tool, so the agent can tell a user which body owns a
  question and link the authoritative document even when we cannot ingest it;
* :data:`GUIDELINE_BODIES`, which supplies the PubMed search fragments the
  Tier 3 tools use to scope a query to an issuing body.

``access`` is the field that matters. It decides what may be ingested, what may
only be cited-and-linked, and what needs a license before it ships.
"""
from __future__ import annotations

from dataclasses import dataclass


INGESTIBLE = "ingestible"       # free and licensed for retrieval into answers
CITE_ONLY = "cite-only"         # linkable at abstract level; do not scrape
LICENSED = "licensed"           # requires a commercial license; not wired up


@dataclass(frozen=True)
class Source:
    key: str
    name: str
    tier: int
    use: str
    access: str          # one of INGESTIBLE / CITE_ONLY / LICENSED
    access_note: str
    url: str
    tool: str = ""       # the tool that reaches it, "" if not tool-backed


# --------------------------------------------------------------------------- #
# Tier 1 — Primary literature & synthesis
# --------------------------------------------------------------------------- #
TIER1 = [
    Source(
        key="statpearls",
        name="StatPearls (NCBI Bookshelf)",
        tier=1,
        use="Broad, current, peer-reviewed condition summaries — the general layer",
        access=INGESTIBLE,
        access_note="Free full text via E-utilities",
        url="https://www.ncbi.nlm.nih.gov/books/NBK430685/",
        tool="search_statpearls",
    ),
    Source(
        key="pubmed",
        name="PubMed / MEDLINE",
        tier=1,
        use="Abstract-level evidence: trials, cohorts, meta-analyses",
        access=INGESTIBLE,
        access_note="Free E-utilities API; abstracts ingestible",
        url="https://pubmed.ncbi.nlm.nih.gov/",
        tool="search_pubmed",
    ),
    Source(
        key="pmc",
        name="PubMed Central (PMC)",
        tier=1,
        use="Full text of open-access articles — methods and detailed results",
        access=INGESTIBLE,
        access_note="Free; open-access subset only",
        url="https://www.ncbi.nlm.nih.gov/pmc/",
        tool="search_pmc_fulltext",
    ),
    Source(
        key="cochrane",
        name="Cochrane Library",
        tier=1,
        use="Systematic reviews — highest-grade evidence for treatment questions",
        access=CITE_ONLY,
        access_note=(
            "Full reviews are subscription-only. Abstracts are free and indexed "
            "in MEDLINE, which is how this agent reaches them"
        ),
        url="https://www.cochranelibrary.com/",
        tool="search_cochrane_reviews",
    ),
    Source(
        key="landmark_journals",
        name="NEJM / JAMA / Lancet / BMJ",
        tier=1,
        use="Landmark trials and major review articles",
        access=CITE_ONLY,
        access_note=(
            "Paywalled. Abstract-level metadata via MEDLINE only — cite and link "
            "to the publisher, never scrape full text"
        ),
        url="https://pubmed.ncbi.nlm.nih.gov/",
        tool="search_landmark_trials",
    ),
]

# --------------------------------------------------------------------------- #
# Tier 2 — Clinical reference (point-of-care)
# --------------------------------------------------------------------------- #
TIER2 = [
    Source(
        key="mdcalc",
        name="MDCalc",
        tier=2,
        use="Validated clinical calculators and risk scores",
        access=INGESTIBLE,
        access_note=(
            "Free to read, but this agent implements the underlying published "
            "formulas directly rather than scraping MDCalc"
        ),
        url="https://www.mdcalc.com/",
        tool="clinical_calculator",
    ),
    Source(
        key="merck_manual",
        name="Merck Manual Professional",
        tier=2,
        use="Free, reputable condition reference",
        access=CITE_ONLY,
        access_note=(
            "Free to read but there is no API and the terms do not clearly "
            "permit ingestion — link only. StatPearls covers the same need "
            "and is tool-backed"
        ),
        url="https://www.merckmanuals.com/professional",
    ),
    Source(
        key="uptodate",
        name="UpToDate (Wolters Kluwer)",
        tier=2,
        use="Gold-standard point-of-care synthesis; what reviewing physicians trust",
        access=LICENSED,
        access_note=(
            "Enterprise license required, no scraping. Not wired up. Worth a "
            "licensing conversation for physician trust"
        ),
        url="https://www.uptodate.com/",
    ),
    Source(
        key="dynamed",
        name="DynaMed (EBSCO)",
        tier=2,
        use="UpToDate alternative, sometimes friendlier enterprise/API terms",
        access=LICENSED,
        access_note="License required. Not wired up",
        url="https://www.dynamed.com/",
    ),
]

# --------------------------------------------------------------------------- #
# Tier 3 — Guidelines (per-vertical protocol pack fuel)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GuidelineBody:
    key: str
    name: str
    domain: str
    assets: str
    url: str
    # PubMed fragment scoping a search to this body. Corporate-author indexing
    # is inconsistent, so each fragment also matches the name as free text.
    pubmed: str = ""
    access: str = INGESTIBLE
    access_note: str = "Free"


GUIDELINE_BODIES = [
    GuidelineBody(
        key="uspstf",
        name="U.S. Preventive Services Task Force",
        domain="Screening and prevention",
        assets="All recommendation statements, free and structured, with grades A-D/I",
        url="https://www.uspreventiveservicestaskforce.org/uspstf/topic_search_results?topic_status=P",
        pubmed='("US Preventive Services Task Force"[cn] OR "Preventive Services Task Force"[all])',
    ),
    GuidelineBody(
        key="cdc",
        name="Centers for Disease Control and Prevention",
        domain="Infectious disease, STI treatment, vaccines",
        assets="STI treatment guidelines, ACIP vaccine schedules — free and ingestible",
        url="https://www.cdc.gov/",
        pubmed='("Centers for Disease Control and Prevention"[cn] OR "MMWR Recomm Rep"[ta])',
    ),
    GuidelineBody(
        key="aafp",
        name="American Academy of Family Physicians",
        domain="General and family medicine",
        assets="Clinical guidelines plus American Family Physician (AFP) journal",
        url="https://www.aafp.org/family-physician/patient-care/clinical-recommendations.html",
        pubmed='("American Academy of Family Physicians"[all] OR "Am Fam Physician"[ta])',
    ),
    GuidelineBody(
        key="aad",
        name="American Academy of Dermatology",
        domain="Dermatology (live vertical)",
        assets="Acne, actinic keratosis, psoriasis, alopecia guidelines",
        url="https://www.aad.org/member/clinical-quality/guidelines",
        pubmed='("American Academy of Dermatology"[all] OR "J Am Acad Dermatol"[ta])',
    ),
    GuidelineBody(
        key="headache",
        name="AHS / AAN / ICHD-3",
        domain="Headache (next vertical)",
        assets="AHS consensus statements, AAN guidelines, ICHD-3 diagnostic criteria (free online)",
        url="https://ichd-3.org/",
        pubmed=(
            '("American Headache Society"[all] OR "American Academy of Neurology"[all] '
            'OR "International Classification of Headache Disorders"[all])'
        ),
    ),
    GuidelineBody(
        key="acc_aha",
        name="ACC / AHA",
        domain="Cardiology, hypertension, lipids",
        assets="Guideline PDFs free",
        url="https://www.acc.org/Guidelines",
        pubmed=(
            '("American College of Cardiology"[all] OR "American Heart Association"[all])'
        ),
    ),
    GuidelineBody(
        key="ada",
        name="American Diabetes Association",
        domain="Diabetes",
        assets="Standards of Care in Diabetes — free full text, updated annually",
        url="https://diabetesjournals.org/care/issue/standards-of-care",
        pubmed='("American Diabetes Association"[all] OR "Diabetes Care"[ta])',
    ),
    GuidelineBody(
        key="obesity",
        name="The Obesity Society / AACE",
        domain="Obesity and GLP-1 weight management (vertical)",
        assets="Obesity pharmacotherapy guidelines",
        url="https://www.obesity.org/",
        pubmed=(
            '("Obesity Society"[all] OR "American Association of Clinical '
            'Endocrinologists"[all] OR "American Association of Clinical '
            'Endocrinology"[all])'
        ),
    ),
    GuidelineBody(
        key="endocrine",
        name="Endocrine Society",
        domain="Endocrinology, testosterone, thyroid",
        assets="Clinical practice guidelines, free",
        url="https://www.endocrine.org/clinical-practice-guidelines",
        pubmed='("Endocrine Society"[all] OR "J Clin Endocrinol Metab"[ta])',
    ),
    GuidelineBody(
        key="acog",
        name="American College of Obstetricians and Gynecologists",
        domain="Women's health",
        assets="Practice bulletins and committee opinions",
        url="https://www.acog.org/clinical",
        pubmed='("American College of Obstetricians and Gynecologists"[all] OR "Obstet Gynecol"[ta])',
        access=CITE_ONLY,
        access_note="Some practice bulletins are paywalled — link rather than ingest",
    ),
    GuidelineBody(
        key="aua",
        name="American Urological Association",
        domain="Urology, erectile dysfunction, BPH",
        assets="Guidelines free",
        url="https://www.auanet.org/guidelines-and-quality",
        pubmed='("American Urological Association"[all] OR "J Urol"[ta])',
    ),
    GuidelineBody(
        key="idsa",
        name="Infectious Diseases Society of America",
        domain="Infectious disease",
        assets="Free guidelines",
        url="https://www.idsociety.org/practice-guideline/practice-guidelines/",
        pubmed='("Infectious Diseases Society of America"[all] OR "Clin Infect Dis"[ta])',
    ),
    GuidelineBody(
        key="gi",
        name="ACG / AGA",
        domain="Gastroenterology",
        assets="Guidelines free",
        url="https://gi.org/guidelines/",
        pubmed=(
            '("American College of Gastroenterology"[all] OR "American '
            'Gastroenterological Association"[all])'
        ),
    ),
    # GOLD and GINA are one row in the source map but two different documents
    # for two different diseases. Routing needs them separate: asthma must go to
    # GINA and COPD to GOLD, never to whichever matched first.
    GuidelineBody(
        key="gina",
        name="GINA (Global Initiative for Asthma)",
        domain="Asthma",
        assets="Free strategy report, updated annually",
        url="https://ginasthma.org/reports/",
        pubmed=(
            '("Global Initiative for Asthma"[all] OR "GINA"[ti] OR '
            '"asthma"[ti] AND ("guideline"[ti] OR "strategy"[ti] OR "report"[ti]))'
        ),
    ),
    GuidelineBody(
        key="gold",
        name="GOLD (Global Initiative for Chronic Obstructive Lung Disease)",
        domain="COPD",
        assets="Free strategy report, updated annually",
        url="https://goldcopd.org/",
        pubmed=(
            '("Global Initiative for Chronic Obstructive Lung Disease"[all] OR '
            '"GOLD"[ti] OR "pulmonary disease, chronic obstructive"[mh])'
        ),
    ),
    GuidelineBody(
        key="apa",
        name="American Psychiatric Association",
        domain="Psychiatry",
        assets="Practice guidelines",
        url="https://www.psychiatry.org/psychiatrists/practice/clinical-practice-guidelines",
        pubmed='("American Psychiatric Association"[all] OR "Am J Psychiatry"[ta])',
    ),
    GuidelineBody(
        key="nice",
        name="NICE (UK)",
        domain="Everything — exceptionally well structured and machine readable",
        assets="Free guidance. UK-context caveat: drug availability and thresholds may differ from US practice",
        url="https://www.nice.org.uk/guidance",
        pubmed='("National Institute for Health and Care Excellence"[all] OR "NICE"[ti])',
    ),
]

BODIES_BY_KEY = {b.key: b for b in GUIDELINE_BODIES}

TIER3 = [
    Source(
        key=b.key,
        name=b.name,
        tier=3,
        use=b.domain,
        access=b.access,
        access_note=f"{b.access_note}. {b.assets}",
        url=b.url,
        tool="search_guidelines",
    )
    for b in GUIDELINE_BODIES
]

# --------------------------------------------------------------------------- #
# Tier 4 — Drug & formulary data
# --------------------------------------------------------------------------- #
TIER4 = [
    Source(
        key="dailymed",
        name="DailyMed (NLM)",
        tier=4,
        use="FDA label data — indications, contraindications, dosing, boxed warnings",
        access=INGESTIBLE,
        access_note="Free API and bulk download — the backbone of the Rx contraindication check",
        url="https://dailymed.nlm.nih.gov/dailymed/",
        tool="lookup_drug_label",
    ),
    Source(
        key="rxnorm",
        name="RxNorm (NLM)",
        tier=4,
        use="Drug naming and coding normalization for the formulary scan",
        access=INGESTIBLE,
        access_note="Free RxNav API",
        url="https://rxnav.nlm.nih.gov/",
        tool="normalize_drug_name",
    ),
    Source(
        key="drugsfda",
        name="Drugs@FDA / Orange Book",
        tier=4,
        use="Approval status, sponsors, generic availability",
        access=INGESTIBLE,
        access_note="Free via openFDA",
        url="https://www.accessdata.fda.gov/scripts/cder/daf/",
        tool="check_drug_approval",
    ),
    Source(
        key="openfda",
        name="openFDA (FAERS)",
        tier=4,
        use="Post-marketing adverse event reports",
        access=INGESTIBLE,
        access_note=(
            "Free API. Spontaneous reports only — counts are not incidence "
            "rates and do not establish causation"
        ),
        url="https://open.fda.gov/",
        tool="search_adverse_events",
    ),
    Source(
        key="interactions",
        name="Lexicomp / Micromedex",
        tier=4,
        use="Drug-drug interaction checking at production grade",
        access=LICENSED,
        access_note=(
            "License required and recommended before launch. Deliberately not "
            "wired up: do not ship interaction checks on LLM output alone. The "
            "label's own interactions section is available via lookup_drug_label "
            "but is not a substitute"
        ),
        url="https://www.wolterskluwer.com/en/solutions/lexicomp",
    ),
]

ALL_SOURCES = TIER1 + TIER2 + TIER3 + TIER4

TIER_NAMES = {
    1: "Primary literature & synthesis",
    2: "Clinical reference (point-of-care)",
    3: "Guidelines (per-vertical protocol packs)",
    4: "Drug & formulary data",
}

__all__ = [
    "Source",
    "GuidelineBody",
    "ALL_SOURCES",
    "GUIDELINE_BODIES",
    "BODIES_BY_KEY",
    "TIER_NAMES",
    "TIER1",
    "TIER2",
    "TIER3",
    "TIER4",
    "INGESTIBLE",
    "CITE_ONLY",
    "LICENSED",
]
