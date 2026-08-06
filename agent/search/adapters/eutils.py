"""
NCBI E-utilities adapter — Tier 1 primary literature (build step 3).

One class covers three logical sources, distinguished by ``journal_filter``:

* **PubMed/MEDLINE** — no filter, the whole index.
* **Cochrane** — scoped to ``"Cochrane Database Syst Rev"[ta]``; the full
  reviews are subscription-only but every review carries a free MEDLINE
  abstract, which is the licensed way to reach the highest evidence grade.
* **Landmark journals** — NEJM, Lancet, JAMA, BMJ, Annals. Paywalled, so
  abstract-level and cite-and-link only.

All three share one host and one API key, so all three set
``limiter_key = "ncbi_eutils"`` and contend for a single token bucket. Limiting
them separately would issue three times the permitted rate against one shared
key — the exact failure REQ-02 warns about.

The MEDLINE scoping fragments are imported from :mod:`agent.ncbi` rather than
restated. SEARCH_CLIENT_FINDINGS.md §2 records them as existing, reviewed data
(``COCHRANE_TA``, ``LANDMARK_TA``, ``GUIDELINE_PT``), and a second copy here
would be free to drift from the one the existing tools use. Note that importing
that module performs its own import-time environment read (findings §6,
constraint 6) — a side effect this package otherwise avoids, contained here by
the fact that nothing imports this adapter module unless it is being built.

**Retraction is filtered at ingest** (REQ-12.6). MEDLINE marks a withdrawn
paper two ways and this adapter checks both: a ``Retracted Publication``
publication type, and a ``CommentsCorrections`` entry with
``RefType="RetractionIn"``. A retracted trial that reaches a physician's
assessment is the single worst output this component could produce.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Optional
from xml.etree import ElementTree as ET

from ...ncbi import COCHRANE_TA, GUIDELINE_PT, LANDMARK_TA
from ...registry import CITE_ONLY, INGESTIBLE
from ..config import SOURCE_EUTILS
from ..contracts import QueryPlan
from ..errors import SchemaDriftError
from ..observability import get_logger, kv
from .base import AdapterResult, EvidenceCandidate, SourceAdapter

_log = get_logger("adapter.eutils")

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# MEDLINE marks a withdrawn paper with this publication type.
_RETRACTED_PUB_TYPES = frozenset(
    {"retracted publication", "retraction of publication"}
)

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _text(node: Optional[ET.Element]) -> str:
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def _parse_pubdate(article: ET.Element) -> Optional[date]:
    """Best-effort publication date from the several shapes MEDLINE uses."""
    year_text = _text(article.find(".//JournalIssue/PubDate/Year"))
    month_text = _text(article.find(".//JournalIssue/PubDate/Month"))
    if not year_text:
        medline = _text(article.find(".//JournalIssue/PubDate/MedlineDate"))
        match = re.search(r"(19|20)\d{2}", medline)
        if match:
            year_text = match.group(0)
            month_match = re.search(
                r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
                medline.lower(),
            )
            month_text = month_match.group(0) if month_match else ""
    if not year_text:
        return None
    try:
        year = int(year_text)
    except ValueError:
        return None
    month = 1
    if month_text:
        key = month_text.strip().lower()[:3]
        if key in _MONTHS:
            month = _MONTHS[key]
        elif month_text.strip().isdigit():
            month = max(1, min(12, int(month_text.strip())))
    return date(year, month, 1)


def _quote_term(term: str) -> str:
    return term.replace('"', "").strip()


def build_medline_query(plan: QueryPlan, journal_filter: str = "") -> str:
    """Compose a MEDLINE query from a :class:`QueryPlan`.

    Deterministic: the same plan always produces the same string, which is what
    makes a round-two query reproducible from an audit row (REQ-06, REQ-09a).
    Each clinical term is matched as both a MeSH heading and a title/abstract
    phrase, because MeSH indexing lags for recent literature and a
    MeSH-only query silently misses the newest evidence.
    """
    clauses: list[str] = []

    for term in plan.effective_terms():
        clean = _quote_term(term)
        if clean:
            clauses.append(
                f'("{clean}"[MeSH Terms] OR "{clean}"[Title/Abstract])'
            )

    for term in plan.intent.interventions:
        clean = _quote_term(term)
        if clean:
            clauses.append(
                f'("{clean}"[MeSH Terms] OR "{clean}"[Title/Abstract])'
            )

    # REQ-06 wrong_population: the qualifier is added as a MeSH filter.
    for term in plan.intent.population_qualifiers:
        clean = _quote_term(term)
        if clean:
            clauses.append(
                f'("{clean}"[MeSH Terms] OR "{clean}"[Title/Abstract])'
            )

    if journal_filter:
        clauses.append(journal_filter)

    if plan.publication_type_filter:
        clauses.append(plan.publication_type_filter)

    if plan.date_window_years:
        clauses.append(f'"last {int(plan.date_window_years)} years"[dp]')

    return " AND ".join(clauses)


class EutilsAdapter(SourceAdapter):
    """PubMed / Cochrane / landmark journals over NCBI E-utilities."""

    tier = 1
    limiter_key = SOURCE_EUTILS

    def __init__(
        self,
        *args,
        name: str = "pubmed",
        journal_filter: str = "",
        license_code: str = INGESTIBLE,
        api_key: Optional[str] = None,
        tool_name: str = "curie-search-client",
        email: Optional[str] = None,
        **kwargs,
    ) -> None:
        self.name = name
        self.default_license_code = license_code
        self.journal_filter = journal_filter
        self._api_key = api_key
        self._tool_name = tool_name
        self._email = email
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ #
    def _common_params(self) -> dict:
        params = {"tool": self._tool_name}
        if self._email:
            params["email"] = self._email
        if self._api_key:
            params["api_key"] = self._api_key
        return params

    async def fetch(
        self,
        intent: object,
        limit: int,
        deadline: Optional[float],
        round_index: int,
        result: AdapterResult,
    ) -> list[EvidenceCandidate]:
        plan: QueryPlan = intent  # type: ignore[assignment]
        query = build_medline_query(plan, self.journal_filter)
        if not query:
            return []

        retmax = min(self.limits.max_results_per_query, max(1, limit))

        # REQ-07: retrieve by RELEVANCE. Passing sort=date here would replace
        # the source's ranking with chronological order and let a 2026 case
        # report outrank a 2019 Cochrane review. Recency is applied later, as a
        # 0.3-weighted scoring component, never as the retrieval order.
        search_params = {
            **self._common_params(),
            "db": "pubmed",
            "term": query,
            "retmax": retmax,
            "retmode": "json",
            "sort": "relevance",
        }
        response = await self._request(
            f"{EUTILS_BASE}/esearch.fcgi",
            search_params,
            result,
            round_index=round_index,
            deadline=deadline,
        )

        try:
            payload = response.json()
            pmids = list(
                (payload.get("esearchresult") or {}).get("idlist") or []
            )
        except (ValueError, AttributeError) as exc:
            raise SchemaDriftError(
                self.name,
                f"esearch response was not the expected JSON shape: {exc}",
                payload=response.text[:2000],
            ) from exc

        if result.queries:
            result.queries[-1].result_count = len(pmids)
        if not pmids:
            return []

        fetch_params = {
            **self._common_params(),
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
        }
        fetch_response = await self._request(
            f"{EUTILS_BASE}/efetch.fcgi",
            fetch_params,
            result,
            round_index=round_index,
            deadline=deadline,
        )

        candidates = self._parse_articles(fetch_response.text)
        if result.queries:
            result.queries[-1].result_count = len(candidates)
        return candidates

    # ------------------------------------------------------------------ #
    def _parse_articles(self, xml_text: str) -> list[EvidenceCandidate]:
        """Parse efetch XML. Schema drift is quarantined, not swallowed."""
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise SchemaDriftError(
                self.name,
                f"efetch returned unparseable XML: {exc}",
                payload=xml_text[:2000],
            ) from exc

        candidates: list[EvidenceCandidate] = []
        for rank, article in enumerate(root.findall(".//PubmedArticle")):
            pmid = _text(article.find(".//PMID"))
            title = _text(article.find(".//ArticleTitle"))
            journal = _text(article.find(".//Journal/Title"))

            chunks = []
            for abstract_node in article.findall(".//Abstract/AbstractText"):
                label = abstract_node.get("Label")
                body = _text(abstract_node)
                if body:
                    chunks.append(f"{label}: {body}" if label else body)

            pub_types = [
                _text(node)
                for node in article.findall(
                    ".//PublicationTypeList/PublicationType"
                )
            ]
            pub_types = [p for p in pub_types if p]

            # REQ-12.6, filter one of two: retraction at ingest.
            retracted = any(
                p.strip().lower() in _RETRACTED_PUB_TYPES for p in pub_types
            )
            if not retracted:
                for correction in article.findall(".//CommentsCorrections"):
                    if (correction.get("RefType") or "").lower() == "retractionin":
                        retracted = True
                        break
            if retracted:
                _log.warning(
                    "retracted article filtered at ingest %s",
                    kv(source=self.name, pmid=pmid),
                )

            abstract = "\n".join(chunks)
            if not (title or abstract):
                continue

            content = f"{title}\n\n{abstract}".strip() if title else abstract
            candidates.append(
                EvidenceCandidate(
                    content=content,
                    source_id=pmid or f"{self.name}-{rank}",
                    publication_type=pub_types[0] if pub_types else None,
                    publication_date=_parse_pubdate(article),
                    url=(
                        f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None
                    ),
                    license_code=self.default_license_code,
                    is_retracted=retracted,
                    audience="physician_only",
                    source_version=journal or None,
                    rank=rank,
                )
            )
        return candidates


# --------------------------------------------------------------------------- #
# Factories for the three logical sources
# --------------------------------------------------------------------------- #
def make_pubmed_adapter(**kwargs) -> EutilsAdapter:
    return EutilsAdapter(name="pubmed", journal_filter="",
                         license_code=INGESTIBLE, **kwargs)


def make_cochrane_adapter(**kwargs) -> EutilsAdapter:
    # Abstracts only: the full reviews are subscription-only, so this is
    # cite-and-link, matching the access terms already recorded in
    # agent/registry.py for the Cochrane Library.
    return EutilsAdapter(name="cochrane", journal_filter=COCHRANE_TA,
                         license_code=CITE_ONLY, **kwargs)


def make_landmark_adapter(**kwargs) -> EutilsAdapter:
    return EutilsAdapter(name="landmark_journals", journal_filter=LANDMARK_TA,
                         license_code=CITE_ONLY, **kwargs)


def make_guideline_medline_adapter(**kwargs) -> EutilsAdapter:
    """Tier 3 fallback: guideline-type MEDLINE records.

    Guideline bodies publish PDFs with no common API. Until the local
    guideline corpus exists, MEDLINE scoped by guideline publication type is
    the only programmatic route to a recommendation statement.
    """
    adapter = EutilsAdapter(name="guidelines_medline", journal_filter=GUIDELINE_PT,
                            license_code=INGESTIBLE, **kwargs)
    adapter.tier = 3
    return adapter


__all__ = [
    "EutilsAdapter",
    "build_medline_query",
    "make_pubmed_adapter",
    "make_cochrane_adapter",
    "make_landmark_adapter",
    "make_guideline_medline_adapter",
    "EUTILS_BASE",
]
