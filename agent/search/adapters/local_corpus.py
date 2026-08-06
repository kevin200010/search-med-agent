"""
Local guideline / PMC corpus adapter — Tier 3 (build step 8).

**This adapter is a seam, not an index.** SEARCH_CLIENT_FINDINGS.md §2 is
explicit: there is no vector store, no embedding model, no chunker, no chunk
schema and no local corpus anywhere in the repository — zero hits for
``chroma``, ``pgvector``, ``pinecone``, ``weaviate``, ``qdrant``, ``embedding``
or ``vector``. What the corpus *is* remains an open question (source, size,
update cadence, licensing, chunking strategy), so building a concrete store
here would be inventing an answer to a question a human has to settle.

What this module provides instead is the interface that store will implement
(:class:`CorpusBackend`), the mapping from its records onto
:class:`~agent.search.contracts.Evidence`, and an in-memory implementation good
enough to exercise Tier 3 routing and escalation end to end. When the real
index lands, it implements :class:`CorpusBackend` and nothing else changes.

Two fields matter more here than in the remote adapters, and both are required
rather than optional:

* ``source_version`` and ``revision_date`` — a guideline is a versioned
  document. "The 2023 ACC/AHA AF guideline" is a different clinical claim from
  the 2019 one, and an assessment citing the wrong version is wrong in a way
  that is invisible downstream.
* ``license_code`` — the corpus will hold a mix of open-access PMC full text
  and body-published PDFs whose terms differ per publisher. A chunk without a
  license code is dropped by admission control, which is the correct default.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from ..config import SOURCE_LOCAL_CORPUS
from ..contracts import QueryPlan
from ..observability import get_logger
from .base import AdapterResult, EvidenceCandidate, SourceAdapter

_log = get_logger("adapter.local_corpus")


@dataclass
class CorpusChunk:
    """One retrievable unit from the local index.

    This is the chunk schema the findings recorded as absent. Every field
    except ``similarity`` is required at ingest time; a chunk that cannot say
    which document version it came from cannot be cited in a medico-legal
    record.
    """

    chunk_id: str
    document_id: str
    content: str
    license_code: str
    source_version: str
    title: str = ""
    publication_type: str = "practice_guideline"
    revision_date: Optional[date] = None
    publication_date: Optional[date] = None
    url: Optional[str] = None
    vertical: Optional[str] = None
    issuing_body: Optional[str] = None
    is_retracted: bool = False
    is_superseded: bool = False
    similarity: Optional[float] = None
    keywords: list = field(default_factory=list)


class CorpusBackend(ABC):
    """The local index, whatever it turns out to be."""

    @abstractmethod
    async def search(
        self,
        terms: list,
        limit: int,
        vertical: Optional[str] = None,
    ) -> list:
        """Return :class:`CorpusChunk` objects ordered by relevance."""

    async def health(self) -> bool:
        return True


class InMemoryCorpus(CorpusBackend):
    """Deterministic keyword corpus, for tests and local development.

    Scores by how many query terms appear in the chunk, normalised — lexical
    and crude, deliberately. It exists to prove the wiring, not to be the
    retrieval strategy; the real backend will do something semantic.
    """

    def __init__(self, chunks: Optional[list] = None) -> None:
        self.chunks: list = list(chunks or [])

    def add(self, chunk: CorpusChunk) -> "InMemoryCorpus":
        self.chunks.append(chunk)
        return self

    async def search(
        self, terms: list, limit: int, vertical: Optional[str] = None
    ) -> list:
        needles = [t.strip().lower() for t in terms if t and t.strip()]
        if not needles:
            return []

        scored: list = []
        for chunk in self.chunks:
            if vertical and chunk.vertical and chunk.vertical != vertical:
                continue
            haystack = f"{chunk.title} {chunk.content} {' '.join(chunk.keywords)}".lower()
            hits = sum(1 for needle in needles if needle in haystack)
            if not hits:
                continue
            similarity = hits / float(len(needles))
            scored.append((similarity, chunk))

        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        results = []
        for similarity, chunk in scored[:limit]:
            copy = CorpusChunk(**{**chunk.__dict__})
            copy.similarity = similarity
            results.append(copy)
        return results


class LocalCorpusAdapter(SourceAdapter):
    """Tier 3 guidelines from the local index.

    Does no HTTP, so it never touches :meth:`SourceAdapter._request`. It still
    goes through the rate limiter — the backing store has a connection pool and
    an unbounded fan-out would exhaust it — but not the retry path, because a
    local index failing twice in a row fails for a reason that a retry will not
    fix.
    """

    name = "local_corpus"
    limiter_key = SOURCE_LOCAL_CORPUS
    tier = 3
    default_license_code = ""  # each chunk must carry its own

    def __init__(self, *args, backend: CorpusBackend, **kwargs) -> None:
        self.backend = backend
        super().__init__(*args, **kwargs)

    async def health(self) -> bool:
        if self.breaker.state == "open":
            return False
        try:
            return await self.backend.health()
        except Exception:  # noqa: BLE001 - health must never raise
            return False

    async def fetch(
        self,
        intent: object,
        limit: int,
        deadline: Optional[float],
        round_index: int,
        result: AdapterResult,
    ) -> list[EvidenceCandidate]:
        plan: QueryPlan = intent  # type: ignore[assignment]
        terms = (
            list(plan.effective_terms())
            + list(plan.intent.interventions)
            + list(plan.intent.population_qualifiers)
        )
        if not terms:
            return []

        from ..contracts import IssuedQuery  # noqa: PLC0415 - avoids a cycle

        issued = IssuedQuery(
            source_name=self.name,
            query_string=f"corpus:{'|'.join(terms)}"
            + (f"|vertical={plan.intent.vertical}" if plan.intent.vertical else ""),
            round_index=round_index,
            tier=self.tier,
        )
        result.queries.append(issued)

        self.breaker.allow()
        await self.limiter.acquire(self.limiter_key, deadline=deadline)

        import time  # noqa: PLC0415

        started = time.monotonic()
        try:
            chunks = await self.backend.search(
                terms,
                min(self.limits.max_results_per_query, max(1, limit)),
                plan.intent.vertical,
            )
        except Exception as exc:
            self.breaker.record_failure()
            issued.error = f"{type(exc).__name__}: {exc}"
            issued.latency_ms = int((time.monotonic() - started) * 1000)
            raise
        self.breaker.record_success()
        issued.latency_ms = int((time.monotonic() - started) * 1000)
        issued.result_count = len(chunks)

        candidates: list[EvidenceCandidate] = []
        for rank, chunk in enumerate(chunks):
            if chunk.is_superseded:
                # A superseded guideline is not retracted, but citing it in a
                # plan is a clinical error. Dropped here with its own reason
                # rather than folded into the retraction count.
                _log.warning(
                    "superseded guideline chunk skipped: %s (%s)",
                    chunk.chunk_id,
                    chunk.source_version,
                )
                continue
            candidates.append(
                EvidenceCandidate(
                    content=(
                        f"{chunk.title}\n\n{chunk.content}".strip()
                        if chunk.title
                        else chunk.content
                    ),
                    source_id=chunk.chunk_id,
                    publication_type=chunk.publication_type,
                    publication_date=chunk.publication_date,
                    revision_date=chunk.revision_date,
                    source_version=chunk.source_version,
                    url=chunk.url,
                    license_code=chunk.license_code,
                    is_retracted=chunk.is_retracted,
                    audience="physician_only",
                    rank=rank,
                    similarity=chunk.similarity,
                )
            )
        return candidates


__all__ = [
    "CorpusChunk",
    "CorpusBackend",
    "InMemoryCorpus",
    "LocalCorpusAdapter",
]
