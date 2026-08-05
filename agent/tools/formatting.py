"""
The shared result format every tool emits.

One wire format across all four tiers, because two consumers depend on it:
the model, which reads the text, and the web UI, which recovers structured
records from that same text via :func:`parse_result_blocks` to draw source
cards and citation chips. A tool that invents its own layout silently loses
its citations in the UI.

    ### Result 1
    **Title**
    meta line — authors, source, date, or whatever identifies the record
    <blank>
    body text
    https://url

The meta line is positional, so it must always be present even if thin.
"""
from __future__ import annotations

from dataclasses import dataclass

from .. import ncbi


RESULT_SEP = "\n\n---\n\n"
MAX_SNIPPET = 400

# Per-record ceiling on what goes back to the model. A StatPearls chapter is
# tens of thousands of characters of full text, and five of them in one result
# set exceeds the model's per-minute token limit outright — the request fails
# rather than degrades. Clipping here bounds every tier at once, since all
# tools render through these formatters.
MAX_RECORD_CHARS = 4000


def _clip(text: str, limit: int = MAX_RECORD_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …[truncated]"


@dataclass
class Record:
    """One retrievable result, tier-agnostic."""

    title: str
    meta: str = ""
    body: str = ""
    url: str = ""

    def to_markdown(self) -> str:
        header = f"**{self.title}**"
        meta = self.meta or "—"
        body = self.body.strip() or "_No text available._"
        link = f"\n{self.url}" if self.url else ""
        return f"{header}\n{meta}\n\n{body}{link}"


def format_records(records: list[Record], empty_msg: str) -> str:
    if not records:
        return empty_msg
    return RESULT_SEP.join(
        f"### Result {i}\n{_clip(r.to_markdown())}" for i, r in enumerate(records, 1)
    )


def format_articles(articles: list[ncbi.Article], empty_msg: str) -> str:
    """Format E-utilities articles, which already know how to render themselves."""
    if not articles:
        return empty_msg
    return RESULT_SEP.join(
        f"### Result {i}\n{_clip(a.to_markdown())}" for i, a in enumerate(articles, 1)
    )


def parse_result_blocks(text: str) -> list[dict]:
    """Inverse of the formatters — recover {title, meta, url, snippet} records.

    The tool output the model sees is the only place retrieved sources exist,
    so the web UI reconstructs its source cards from it. Kept next to the
    formatters so both directions of the format stay in one file.
    """
    records: list[dict] = []
    for block in (text or "").split(RESULT_SEP):
        lines = [ln.rstrip() for ln in block.strip().splitlines()]
        # Tools may prepend a preamble (an issuing body, a caveat) before the
        # first block, so find the marker rather than requiring it at line 0.
        start = next(
            (i for i, ln in enumerate(lines) if ln.startswith("### Result")), None
        )
        if start is None:
            continue
        lines = lines[start + 1:]
        title = lines[0].strip().strip("*") if lines else ""
        meta = lines[1].strip() if len(lines) > 1 else ""
        body = [ln for ln in lines[2:] if ln.strip()]
        url = ""
        if body and body[-1].startswith("http"):
            url = body.pop().strip()
        snippet = " ".join(body).strip()
        if len(snippet) > MAX_SNIPPET:
            snippet = snippet[: MAX_SNIPPET - 1].rstrip() + "…"
        if title:
            records.append(
                {"title": title, "meta": meta, "url": url, "snippet": snippet}
            )
    return records


def clamp(value, lo: int, hi: int, default: int) -> int:
    """Coerce a model-supplied count into range — LLMs pass strings and nulls."""
    try:
        return max(lo, min(int(value), hi))
    except (TypeError, ValueError):
        return default
