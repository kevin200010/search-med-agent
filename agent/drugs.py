"""
Tier 4 client — drug and formulary data.

Three free government APIs, no keys required:

* **RxNorm** (rxnav.nlm.nih.gov) — name normalization. Resolves a brand name,
  misspelling, or ingredient to an RxCUI, which is the join key everything else
  in a formulary scan hangs off.
* **DailyMed / openFDA labels** — the FDA structured product label (SPL). The
  same SPL data is served by both; openFDA exposes it as JSON with the sections
  already split out, so we read there and link back to the DailyMed page, which
  is the canonical human-facing copy.
* **openFDA FAERS** — spontaneous post-marketing adverse event reports.

Deliberately absent: drug-drug interaction checking. RxNav's interaction API was
retired in 2024 and the source map is explicit that production-grade interaction
checking needs a Lexicomp or Micromedex license. See ``registry.TIER4``.
"""
from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import requests

RXNAV = "https://rxnav.nlm.nih.gov/REST"
OPENFDA = "https://api.fda.gov"
DAILYMED = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
DAILYMED_WEB = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="

# openFDA allows 240 requests/min without a key. Stay well under it.
_MIN_INTERVAL = 0.3
_lock = threading.Lock()
_last_call = 0.0


class DrugDataError(RuntimeError):
    """Raised when a drug-data request fails."""


def _throttle() -> None:
    global _last_call
    with _lock:
        wait = _MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _get_json(url: str, params: dict, timeout: int = 30) -> dict:
    _throttle()
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        # openFDA answers "nothing matched" with a 404 and a JSON error body.
        if resp.status_code == 404:
            return {}
        resp.raise_for_status()
        return resp.json()
    except ValueError as exc:
        raise DrugDataError(f"{url} returned a non-JSON response") from exc
    except requests.RequestException as exc:  # pragma: no cover - network
        raise DrugDataError(f"Request to {url} failed: {exc}") from exc


def _first(value: Any, default: str = "") -> str:
    """openFDA returns almost every field as a single-element list."""
    if isinstance(value, list):
        return str(value[0]) if value else default
    if value is None:
        return default
    return str(value)


def _quote(term: str) -> str:
    """Escape a term for an openFDA exact-phrase search."""
    return '"' + term.replace('"', "").strip() + '"'


# --------------------------------------------------------------------------- #
# RxNorm — name normalization
# --------------------------------------------------------------------------- #
@dataclass
class DrugConcept:
    rxcui: str = ""
    name: str = ""
    tty: str = ""                      # term type: IN, BN, SCD, ...
    ingredients: list[str] = field(default_factory=list)
    brands: list[str] = field(default_factory=list)
    dose_forms: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        if not self.rxcui:
            return ""
        return f"https://mor.nlm.nih.gov/RxNav/search?searchBy=RXCUI&searchTerm={self.rxcui}"


def _related_names(rxcui: str, tty: str) -> list[str]:
    # RxNav wants term types space-separated; requests encodes the space as "+",
    # which is what the API expects. Passing a literal "+" gets escaped and 400s.
    data = _get_json(f"{RXNAV}/rxcui/{rxcui}/related.json", {"tty": tty})
    groups = (data.get("relatedGroup") or {}).get("conceptGroup") or []
    names: list[str] = []
    for g in groups:
        for c in g.get("conceptProperties") or []:
            name = c.get("name", "")
            if name and name not in names:
                names.append(name)
    return names


def normalize_drug(name: str) -> DrugConcept:
    """Resolve a drug name to an RxNorm concept with its ingredients and brands.

    Falls back to RxNav's approximate matcher (which handles misspellings) when
    there is no exact hit, and to spelling suggestions when even that fails.
    """
    name = name.strip()
    if not name:
        return DrugConcept()

    data = _get_json(f"{RXNAV}/rxcui.json", {"name": name, "search": "2"})
    ids = (data.get("idGroup") or {}).get("rxnormId") or []
    rxcui = ids[0] if ids else ""

    if not rxcui:
        approx = _get_json(
            f"{RXNAV}/approximateTerm.json", {"term": name, "maxEntries": "1"}
        )
        candidates = (approx.get("approximateGroup") or {}).get("candidate") or []
        rxcui = candidates[0].get("rxcui", "") if candidates else ""

    if not rxcui:
        spell = _get_json(f"{RXNAV}/spellingsuggestions.json", {"name": name})
        suggestions = (
            (spell.get("suggestionGroup") or {}).get("suggestionList") or {}
        ).get("suggestion") or []
        return DrugConcept(suggestions=suggestions[:5])

    props = (
        _get_json(f"{RXNAV}/rxcui/{rxcui}/properties.json", {}).get("properties") or {}
    )
    concept = DrugConcept(
        rxcui=rxcui,
        name=props.get("name", name),
        tty=props.get("tty", ""),
    )
    concept.ingredients = _related_names(rxcui, "IN PIN")
    concept.brands = _related_names(rxcui, "BN")[:12]
    concept.dose_forms = _related_names(rxcui, "DF")[:12]
    return concept


# --------------------------------------------------------------------------- #
# DailyMed / openFDA — structured product labels
# --------------------------------------------------------------------------- #
# Ordered: the sections that drive a contraindication check come first.
LABEL_SECTIONS = [
    ("boxed_warning", "Boxed warning"),
    ("indications_and_usage", "Indications and usage"),
    ("contraindications", "Contraindications"),
    ("warnings_and_cautions", "Warnings and precautions"),
    ("warnings", "Warnings"),
    ("dosage_and_administration", "Dosage and administration"),
    ("dosage_forms_and_strengths", "Dosage forms and strengths"),
    ("drug_interactions", "Drug interactions (label section)"),
    ("use_in_specific_populations", "Use in specific populations"),
    ("pregnancy", "Pregnancy"),
    ("adverse_reactions", "Adverse reactions"),
]


@dataclass
class DrugLabel:
    set_id: str = ""
    brand_name: str = ""
    generic_name: str = ""
    manufacturer: str = ""
    route: str = ""
    effective_time: str = ""
    sections: list[tuple[str, str]] = field(default_factory=list)

    @property
    def title(self) -> str:
        if self.brand_name and self.generic_name:
            if self.brand_name.lower() == self.generic_name.lower():
                return self.brand_name
            return f"{self.brand_name} ({self.generic_name})"
        return self.brand_name or self.generic_name or "Drug label"

    @property
    def url(self) -> str:
        return f"{DAILYMED_WEB}{self.set_id}" if self.set_id else ""


def _label_from_result(rec: dict, sections: list[str], max_chars: int) -> DrugLabel:
    of = rec.get("openfda") or {}
    label = DrugLabel(
        set_id=rec.get("set_id", ""),
        brand_name=_first(of.get("brand_name")),
        generic_name=_first(of.get("generic_name")),
        manufacturer=_first(of.get("manufacturer_name")),
        route=_first(of.get("route")),
        effective_time=rec.get("effective_time", ""),
    )
    wanted = [(k, t) for k, t in LABEL_SECTIONS if not sections or k in sections]
    for key, title in wanted:
        text = " ".join(rec.get(key) or []).strip()
        if not text:
            continue
        # Labels repeat the section heading as the first words of the body.
        if text.lower().startswith(title.lower()):
            text = text[len(title):].lstrip(" :.")
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + " …[truncated]"
        label.sections.append((title, text))
    return label


def fetch_drug_label(
    name: str, sections: Optional[list[str]] = None, max_chars: int = 1500
) -> Optional[DrugLabel]:
    """Fetch the FDA structured product label for a drug.

    Prefers a generic-name match, then brand, then a broad text search. Prefers
    a label that carries a boxed warning when several match, since an unlabeled
    repackager SPL is less useful than the reference listed drug's.
    """
    name = name.strip()
    if not name:
        return None

    queries = [
        f"openfda.generic_name:{_quote(name)}",
        f"openfda.brand_name:{_quote(name)}",
        f"openfda.substance_name:{_quote(name)}",
    ]
    results: list[dict] = []
    for q in queries:
        # Pull a wider slate than we need: the first SPL openFDA returns is
        # often a repackager's, and the ranking below needs candidates.
        data = _get_json(
            f"{OPENFDA}/drug/label.json", {"search": q, "limit": "25"}
        )
        results = data.get("results") or []
        if results:
            break
    if not results:
        return None

    # Rank by how much of the clinically useful label is actually present.
    # Many SPLs are thin repackager or OTC filings carrying little more than
    # "take 2 gelcaps"; the fullest label for an ingredient is the one worth
    # answering a dosing or contraindication question from.
    wanted = name.strip().lower()

    def score(rec: dict) -> tuple:
        of = rec.get("openfda") or {}
        ingredients = [g.lower() for g in (of.get("generic_name") or [])]
        # A single-ingredient label answers a question about that ingredient;
        # a combination cold remedy that happens to contain it does not.
        single = 1 if len(ingredients) == 1 else 0
        exact = 1 if any(wanted == g for g in ingredients) else 0
        body = sum(
            len(" ".join(rec.get(key) or []))
            for key, _ in LABEL_SECTIONS
        )
        return (
            single and exact,
            bool(rec.get("contraindications")),
            bool(rec.get("dosage_and_administration")),
            bool(rec.get("boxed_warning")),
            body,
            rec.get("effective_time", ""),
        )

    best = max(results, key=score)
    return _label_from_result(best, sections or [], max_chars)


# --------------------------------------------------------------------------- #
# openFDA — Drugs@FDA approval status
# --------------------------------------------------------------------------- #
@dataclass
class Approval:
    application_number: str = ""
    sponsor: str = ""
    brand_names: list[str] = field(default_factory=list)
    ingredients: list[str] = field(default_factory=list)
    dosage_forms: list[str] = field(default_factory=list)
    marketing_status: list[str] = field(default_factory=list)
    first_approval: str = ""

    @property
    def is_generic(self) -> bool:
        return self.application_number.startswith("ANDA")

    @property
    def url(self) -> str:
        # Application numbers arrive prefixed: NDA021202, ANDA040123, BLA...
        digits = self.application_number.lstrip("ABDefgHILNS")
        if digits.isdigit():
            return (
                "https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm"
                f"?event=overview.process&ApplNo={digits}"
            )
        return "https://www.accessdata.fda.gov/scripts/cder/daf/"


def fetch_approvals(name: str, limit: int = 10) -> list[Approval]:
    """Drugs@FDA application records for a drug — approvals and generics."""
    name = name.strip()
    if not name:
        return []
    results: list[dict] = []
    for q in (
        f"openfda.generic_name:{_quote(name)}",
        f"openfda.brand_name:{_quote(name)}",
        f"products.active_ingredients.name:{_quote(name)}",
    ):
        data = _get_json(
            f"{OPENFDA}/drug/drugsfda.json", {"search": q, "limit": str(limit)}
        )
        results = data.get("results") or []
        if results:
            break

    approvals: list[Approval] = []
    for rec in results:
        products = rec.get("products") or []
        approval = Approval(
            application_number=rec.get("application_number", ""),
            sponsor=rec.get("sponsor_name", ""),
        )
        for p in products:
            for key, bucket in (
                ("brand_name", approval.brand_names),
                ("dosage_form", approval.dosage_forms),
                ("marketing_status", approval.marketing_status),
            ):
                val = p.get(key, "")
                if val and val not in bucket:
                    bucket.append(val)
            for ing in p.get("active_ingredients") or []:
                label = f"{ing.get('name', '')} {ing.get('strength', '')}".strip()
                # Strengths carry long Federal Register footnotes; drop them.
                label = label.split("**")[0].strip()
                if label and label not in approval.ingredients:
                    approval.ingredients.append(label)
        dates = [
            s.get("submission_status_date", "")
            for s in rec.get("submissions") or []
            if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP"
        ]
        approval.first_approval = min([d for d in dates if d], default="")
        approvals.append(approval)
    return approvals


# --------------------------------------------------------------------------- #
# openFDA — FAERS adverse events
# --------------------------------------------------------------------------- #
@dataclass
class AdverseEvents:
    drug: str = ""
    total_reports: int = 0
    reactions: list[tuple[str, int]] = field(default_factory=list)
    serious_reports: int = 0

    @property
    def url(self) -> str:
        return "https://open.fda.gov/data/faers/"


def fetch_adverse_events(name: str, limit: int = 15) -> AdverseEvents:
    """Most-reported reactions for a drug from FAERS.

    Counts are spontaneous report volumes, not incidence rates. They reflect
    reporting behaviour (notoriety bias, market size) as much as biology and
    establish no causal link. Always surface that caveat with the numbers.
    """
    name = name.strip()
    if not name:
        return AdverseEvents()

    events = AdverseEvents(drug=name)
    search = ""
    for field_name in (
        "patient.drug.openfda.generic_name",
        "patient.drug.openfda.brand_name",
        "patient.drug.medicinalproduct",
    ):
        candidate = f"{field_name}:{_quote(name)}"
        data = _get_json(
            f"{OPENFDA}/drug/event.json",
            {
                "search": candidate,
                "count": "patient.reaction.reactionmeddrapt.exact",
                "limit": str(limit),
            },
        )
        results = data.get("results") or []
        if results:
            search = candidate
            events.reactions = [
                (r.get("term", ""), int(r.get("count", 0))) for r in results
            ]
            break
    if not search:
        return events

    total = _get_json(f"{OPENFDA}/drug/event.json", {"search": search, "limit": "1"})
    events.total_reports = int(
        ((total.get("meta") or {}).get("results") or {}).get("total", 0)
    )
    serious = _get_json(
        f"{OPENFDA}/drug/event.json",
        {"search": f"{search} AND serious:1", "limit": "1"},
    )
    events.serious_reports = int(
        ((serious.get("meta") or {}).get("results") or {}).get("total", 0)
    )
    return events
