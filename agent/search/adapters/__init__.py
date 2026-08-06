"""
Source adapters.

Each module here implements :class:`~agent.search.adapters.base.SourceAdapter`
for one API. Adding a source is a new module plus a
:meth:`~agent.search.adapters.base.AdapterRegistry.register` call at wiring
time — :class:`~agent.search.client.SearchClient` is never edited (REQ-01).

Imports are lazy. The E-utilities adapter reaches into :mod:`agent.ncbi` for
its MEDLINE scoping fragments, and that module reads the environment at import
time; keeping the import here deferred means ``import agent.search`` stays free
of that side effect.
"""
from __future__ import annotations

from .base import AdapterRegistry, AdapterResult, EvidenceCandidate, SourceAdapter

__all__ = [
    "SourceAdapter",
    "AdapterRegistry",
    "AdapterResult",
    "EvidenceCandidate",
]
