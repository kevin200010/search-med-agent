"""
Low-level NCBI E-utilities client.

Pure functions (no LLM dependency) so they can be unit-tested against the
live API. Wrapped as LangChain tools in ``tools.py``.

Docs: https://www.ncbi.nlm.nih.gov/books/NBK25501/
Rate limits: 3 requests/sec without an API key, 10/sec with one.
"""
from __future__ import annotations

import os
import re
import time
import threading
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Optional
from xml.etree import ElementTree as ET

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# NCBI asks that all requests identify tool + email. Optional API key lifts the
# rate limit from 3/s to 10/s.
TOOL_NAME = os.getenv("NCBI_TOOL_NAME", "pubmed-faq-agent")
EMAIL = os.getenv("NCBI_EMAIL", "")
API_KEY = os.getenv("NCBI_API_KEY", "")

_HAS_KEY = bool(API_KEY)
_MIN_INTERVAL = 1.0 / (9 if _HAS_KEY else 2.5)  # stay safely under the limit
_lock = threading.Lock()
_last_call = 0.0


class NCBIError(RuntimeError):
    """Raised when an E-utilities request fails."""


def _throttle() -> None:
    global _last_call
    with _lock:
        wait = _MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _common_params() -> dict:
    params = {"tool": TOOL_NAME}
    if EMAIL:
        params["email"] = EMAIL
    if API_KEY:
        params["api_key"] = API_KEY
    return params


def _get(endpoint: str, params: dict, timeout: int = 30) -> requests.Response:
    _throttle()
    merged = _common_params()
    merged.update(params)
    url = f"{EUTILS}/{endpoint}"
    try:
        resp = requests.get(url, params=merged, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:  # pragma: no cover - network
        raise NCBIError(f"NCBI request to {endpoint} failed: {exc}") from exc
    return resp


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class Article:
    uid: str
    title: str
    source: str = ""          # journal / book
    pubdate: str = ""
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    url: str = ""
    db: str = "pubmed"
    # MEDLINE publication types ("Randomized Controlled Trial", "Review", …).
    # The evidence layer prices a review above a trial, so this has to be read
    # from the record rather than guessed from the title.
    pub_types: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        authors = ", ".join(self.authors[:6])
        if len(self.authors) > 6:
            authors += ", et al."
        header = f"**{self.title}**"
        meta = " · ".join(p for p in (authors, self.source, self.pubdate) if p)
        body = self.abstract.strip() or "_No abstract text available._"
        link = f"\n{self.url}" if self.url else ""
        return f"{header}\n{meta}\n\n{body}{link}"


# --------------------------------------------------------------------------- #
# Core operations
# --------------------------------------------------------------------------- #
def esearch(db: str, term: str, retmax: int = 5, sort: str = "relevance") -> list[str]:
    """Return a list of UIDs for ``term`` in database ``db``."""
    params = {
        "db": db,
        "term": term,
        "retmax": retmax,
        "retmode": "json",
        "sort": sort,
    }
    data = _get("esearch.fcgi", params).json()
    return data.get("esearchresult", {}).get("idlist", [])


def esummary(db: str, ids: list[str]) -> dict:
    """Return the esummary JSON ``result`` map keyed by UID."""
    if not ids:
        return {}
    params = {"db": db, "id": ",".join(ids), "retmode": "json"}
    data = _get("esummary.fcgi", params).json()
    return data.get("result", {})


def _pubmed_url(pmid: str) -> str:
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def _pmc_url(pmcid: str) -> str:
    pmcid = pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
    return f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/"


def _text(node: Optional[ET.Element]) -> str:
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def fetch_pubmed_abstracts(pmids: list[str]) -> list[Article]:
    """Fetch full records (incl. abstract) for a list of PubMed IDs."""
    if not pmids:
        return []
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}
    xml = _get("efetch.fcgi", params).text
    root = ET.fromstring(xml)
    articles: list[Article] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = _text(art.find(".//PMID"))
        title = _text(art.find(".//ArticleTitle"))
        journal = _text(art.find(".//Journal/Title"))
        # Assemble (possibly structured) abstract
        chunks = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            txt = _text(ab)
            chunks.append(f"{label}: {txt}" if label else txt)
        abstract = "\n".join(c for c in chunks if c)
        # Pub date
        year = _text(art.find(".//JournalIssue/PubDate/Year"))
        medline = _text(art.find(".//JournalIssue/PubDate/MedlineDate"))
        pubdate = year or medline
        # Authors
        authors = []
        for a in art.findall(".//AuthorList/Author"):
            last = _text(a.find("LastName"))
            initials = _text(a.find("Initials"))
            if last:
                authors.append(f"{last} {initials}".strip())
        pub_types = [
            _text(pt) for pt in art.findall(".//PublicationTypeList/PublicationType")
        ]
        articles.append(
            Article(
                uid=pmid,
                title=title,
                source=journal,
                pubdate=pubdate,
                authors=authors,
                abstract=abstract,
                url=_pubmed_url(pmid),
                db="pubmed",
                pub_types=[p for p in pub_types if p],
            )
        )
    return articles


def fetch_pmc_fulltext(pmcids: list[str], max_chars: int = 6000) -> list[Article]:
    """Fetch open-access full text for PMC article IDs (JATS XML)."""
    if not pmcids:
        return []
    clean = [c[3:] if c.upper().startswith("PMC") else c for c in pmcids]
    params = {"db": "pmc", "id": ",".join(clean), "retmode": "xml"}
    xml = _get("efetch.fcgi", params).text
    root = ET.fromstring(xml)
    articles: list[Article] = []
    for art in root.findall(".//article"):
        title = _text(art.find(".//title-group/article-title"))
        journal = _text(art.find(".//journal-title"))
        # PMC id
        pmcid = ""
        for aid in art.findall(".//article-id"):
            if aid.get("pub-id-type") == "pmc":
                pmcid = aid.text or ""
                break
        year = _text(art.find(".//pub-date/year"))
        authors = []
        for c in art.findall(".//contrib[@contrib-type='author']"):
            sn = _text(c.find(".//surname"))
            gn = _text(c.find(".//given-names"))
            if sn:
                authors.append(f"{sn} {gn}".strip())
        # Body text: prefer <body>, fall back to abstract
        body_node = art.find(".//body")
        if body_node is not None:
            paras = [_text(p) for p in body_node.findall(".//p")]
            body = "\n\n".join(p for p in paras if p)
        else:
            body = _text(art.find(".//abstract"))
        if len(body) > max_chars:
            body = body[:max_chars].rsplit(" ", 1)[0] + " …[truncated]"
        articles.append(
            Article(
                uid=pmcid,
                title=title,
                source=journal,
                pubdate=year,
                authors=authors,
                abstract=body,
                url=_pmc_url(pmcid) if pmcid else "",
                db="pmc",
            )
        )
    return articles


class _TextExtractor(HTMLParser):
    """Collect readable text from a Bookshelf chapter page.

    Bookshelf serves no full-text API, so the chapter itself has to be read
    from its (free, open-access) HTML page. Only the prose is kept: scripts,
    navigation, and the reference list carry no clinical content.
    """

    SKIP = {"script", "style", "nav", "header", "footer", "form", "button",
            "select", "noscript", "svg"}
    BREAK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br", "tr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._depth += 1
        elif tag in self.BREAK and self.parts and self.parts[-1] != "\n":
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._depth:
            self._depth -= 1
        elif tag in self.BREAK and self.parts and self.parts[-1] != "\n":
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._depth and data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        joined = " ".join(self.parts)
        joined = re.sub(r"\s*\n\s*", "\n", joined)
        return re.sub(r"[ \t]{2,}", " ", joined).strip()


# Boilerplate that appears on every Bookshelf page, and the tail sections that
# are citation apparatus rather than clinical content.
_BOOK_START = re.compile(
    r"(Continuing Education Activity|Introduction|Definition/Introduction|"
    r"Indications|Etiology|Background)", re.I
)
_BOOK_END = re.compile(
    r"\n(References|Disclosure|Publication Details|Copyright|"
    r"Bookshelf ID|Related information|Similar articles)\b", re.I
)

_book_page_cache: dict[str, tuple[str, str]] = {}

# Bookshelf reports book ids in lower case; these are the ones worth naming
# properly in a citation.
_BOOK_NAMES = {"statpearls": "StatPearls"}


def _book_name(book_id: str) -> str:
    key = (book_id or "").strip().lower()
    return _BOOK_NAMES.get(key) or (book_id.title() if book_id else "StatPearls")


def fetch_bookshelf_page(nbk: str, max_chars: int = 40000) -> tuple[str, str]:
    """Read a Bookshelf chapter as (chapter title, prose).

    Cached for the life of the process: a single question routinely matches
    several section headings of the same chapter, and there is no reason to
    fetch it more than once.
    """
    if not nbk:
        return "", ""
    if nbk in _book_page_cache:
        return _book_page_cache[nbk]

    _throttle()
    url = f"https://www.ncbi.nlm.nih.gov/books/{nbk}/"
    try:
        resp = requests.get(
            url,
            timeout=30,
            headers={"User-Agent": f"{TOOL_NAME} ({EMAIL or 'no-contact'})"},
        )
        resp.raise_for_status()
    except requests.RequestException:  # pragma: no cover - network
        _book_page_cache[nbk] = ("", "")
        return "", ""

    title_match = re.search(r"<title>(.*?)</title>", resp.text, re.S | re.I)
    title = ""
    if title_match:
        title = re.sub(r"\s+", " ", title_match.group(1)).strip()
        # "Acetaminophen - StatPearls - NCBI Bookshelf"
        title = re.split(r"\s+-\s+StatPearls|\s+-\s+NCBI\s+Bookshelf", title)[0].strip()

    parser = _TextExtractor()
    try:
        parser.feed(resp.text)
    except Exception:  # noqa: BLE001 - malformed markup must not break a turn
        pass
    text = parser.text()

    start = _BOOK_START.search(text)
    if start:
        text = text[start.start():]
    end = _BOOK_END.search(text)
    if end:
        text = text[: end.start()]
    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " …[truncated]"

    _book_page_cache[nbk] = (title, text)
    return title, text


def fetch_bookshelf_text(nbk: str, max_chars: int = 40000) -> str:
    return fetch_bookshelf_page(nbk, max_chars)[1]


def fetch_book_excerpts(uids: list[str], with_text: bool = True) -> list[Article]:
    """Fetch StatPearls / Bookshelf chapters with their full text.

    esummary gives the title and the NBK accession but no excerpt at all, so
    the chapter text is read from its Bookshelf page unless ``with_text`` is
    off (the tool wrappers use titles only for a fast listing).
    """
    if not uids:
        return []
    summ = esummary("books", uids)
    articles: list[Article] = []
    for uid in uids:
        rec = summ.get(uid)
        if not rec:
            continue
        title = rec.get("title", "")
        # The accession lives under different keys depending on record shape.
        nbk = (
            rec.get("accessionid")
            or rec.get("chapteraccessionid")
            or rec.get("rid")
            or ""
        )
        if not nbk:
            for aid in rec.get("articleids", []) or []:
                if aid.get("idtype") in ("bookaccession", "book"):
                    nbk = aid.get("value", "")
                    break

        excerpt = rec.get("excerpt") or rec.get("summary") or rec.get("text") or ""
        chapter = ""
        if with_text and not excerpt and nbk:
            chapter, excerpt = fetch_bookshelf_page(nbk)
        if not chapter:
            # Fall back to the citation blob on the record.
            main = re.search(
                r"<MainRecord>\s*<Title>(.*?)</Title>",
                rec.get("bookinfo", "") or "", re.S,
            )
            chapter = main.group(1).strip().rstrip(".") if main else ""

        # A search often matches a section heading ("Administration",
        # "Contraindications") rather than the chapter. The citable unit is the
        # chapter, so lead with its name and keep the section as context.
        if chapter and chapter.lower() != (title or "").lower():
            title = f"{chapter} — {title}" if title else chapter
        elif chapter:
            title = chapter

        # Contributors are embedded in a small XML blob on the record.
        authors: list[str] = []
        contributors = re.search(
            r"<Contributors>(.*?)</Contributors>", rec.get("bookinfo", "") or ""
        )
        if contributors:
            authors = [
                a.strip() for a in contributors.group(1).split(",") if a.strip()
            ][:6]

        articles.append(
            Article(
                uid=uid,
                title=title,
                source=_book_name(rec.get("book", "")),
                pubdate=(rec.get("pubdate", "") or "")[:4],
                authors=authors,
                abstract=excerpt,
                url=f"https://www.ncbi.nlm.nih.gov/books/{nbk}/" if nbk else "",
                db="books",
            )
        )
    return articles


# --------------------------------------------------------------------------- #
# High-level search helpers used by the tools
# --------------------------------------------------------------------------- #
def search_pubmed(query: str, max_results: int = 5) -> list[Article]:
    ids = esearch("pubmed", query, retmax=max_results)
    return fetch_pubmed_abstracts(ids)


def search_pmc(query: str, max_results: int = 3) -> list[Article]:
    # Restrict to the open-access subset so efetch returns real full text.
    term = f"({query}) AND open access[filter]"
    ids = esearch("pmc", term, retmax=max_results)
    return fetch_pmc_fulltext(ids)


def search_statpearls(query: str, max_results: int = 5) -> list[Article]:
    term = f"({query}) AND statpearls[book]"
    ids = esearch("books", term, retmax=max_results)
    return fetch_book_excerpts(ids)


# Cochrane full reviews are subscription-only, but every review is indexed in
# MEDLINE with a free abstract. Scoping PubMed to the journal is the licensed
# way to reach the highest-grade evidence tier.
COCHRANE_TA = '"Cochrane Database Syst Rev"[ta]'

# Paywalled journals from the source map. Abstract-level only, cite-and-link.
LANDMARK_TA = (
    '("N Engl J Med"[ta] OR "Lancet"[ta] OR "JAMA"[ta] OR "BMJ"[ta] '
    'OR "Ann Intern Med"[ta])'
)

# Publication types that mark a record as a guideline or consensus statement.
GUIDELINE_PT = (
    "(guideline[pt] OR practice guideline[pt] OR "
    "consensus development conference[pt])"
)


def search_cochrane(query: str, max_results: int = 5) -> list[Article]:
    """Cochrane systematic review abstracts, via their MEDLINE records."""
    term = f"({query}) AND {COCHRANE_TA}"
    ids = esearch("pubmed", term, retmax=max_results)
    return fetch_pubmed_abstracts(ids)


def search_landmark_journals(query: str, max_results: int = 5) -> list[Article]:
    """Abstracts from the major paywalled journals. Do not fetch full text."""
    term = f"({query}) AND {LANDMARK_TA}"
    ids = esearch("pubmed", term, retmax=max_results)
    return fetch_pubmed_abstracts(ids)


def search_guidelines(
    query: str, body_filter: str = "", years: int = 0, max_results: int = 5
) -> list[Article]:
    """Guideline-type PubMed records, optionally scoped to an issuing body.

    Args:
        query: clinical topic.
        body_filter: a PubMed fragment from ``registry.GuidelineBody.pubmed``.
        years: restrict to the last N years (0 = no limit). Guidelines go stale,
            so callers usually want a recency window.
    """
    parts = [f"({query})", GUIDELINE_PT]
    if body_filter:
        parts.append(body_filter)
    if years > 0:
        parts.append(f'"last {years} years"[dp]')
    ids = esearch("pubmed", " AND ".join(parts), retmax=max_results)
    return fetch_pubmed_abstracts(ids)


def search_body_publications(
    body_filter: str, query: str, years: int = 0, max_results: int = 5
) -> list[Article]:
    """Publications from an issuing body without the guideline-type filter.

    Recommendation statements are not always indexed with a guideline
    publication type. This is the fallback when :func:`search_guidelines`
    comes back empty.
    """
    parts = [f"({query})", body_filter]
    if years > 0:
        parts.append(f'"last {years} years"[dp]')
    ids = esearch("pubmed", " AND ".join(parts), retmax=max_results)
    return fetch_pubmed_abstracts(ids)
