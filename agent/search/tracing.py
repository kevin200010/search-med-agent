"""
Tracing (REQ-09b) — and the PHI gate that guards it.

REQ-09b instructs: *check the findings doc for PHI redaction utilities before
wiring this; traces leave your system boundary; if no redaction layer exists,
flag it as blocking rather than shipping patient-derived terms to a third
party.*

SEARCH_CLIENT_FINDINGS.md §3 and §5 are unambiguous: there is no LangSmith
wiring anywhere in the repository (zero hits for ``LANGCHAIN_*`` /
``LANGSMITH*`` across every source and config file), and there is no redaction,
scrubbing or PHI-handling code of any kind. The requirement's own condition is
therefore met, and this module encodes the consequence rather than working
around it:

**Tracing is off by default, and turning it on without a redactor raises.**

A :class:`SearchIntent` is patient-derived. The terms are extracted from a
consult by an LLM, and while "Migraine Disorders" is a MeSH heading rather than
an identifier, the *set* of conditions, interventions and population qualifiers
attached to one session is a clinical profile. Sending that to a third-party
tracing service is a disclosure decision, not an engineering convenience, and
it is not this component's to make silently.

:class:`HashingRedactor` is offered as the smallest thing that could work — it
replaces each term with a stable truncated hash, so a debugger can still see
that two runs used the same term and how many terms there were, without the
term itself crossing the boundary. It is **not** the default; a human has to
choose it.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import Any, Optional

from .contracts import Evidence, SearchIntent
from .observability import get_logger, kv

_log = get_logger("tracing")


class PHIRedactionRequiredError(RuntimeError):
    """Tracing was enabled with no redactor. Refuses rather than leaks."""


# --------------------------------------------------------------------------- #
# Redaction
# --------------------------------------------------------------------------- #
class Redactor(ABC):
    """Turns patient-derived values into something safe to export."""

    @abstractmethod
    def redact_term(self, term: str) -> str:
        """Redact a single clinical term."""

    def redact_intent(self, intent: SearchIntent) -> dict:
        """Redact a whole intent into a traceable dict."""
        return {
            "conditions": [self.redact_term(c) for c in intent.conditions],
            "interventions": [self.redact_term(i) for i in intent.interventions],
            "population_qualifiers": [
                self.redact_term(p) for p in intent.population_qualifiers
            ],
            # Not patient-derived: these are routing facts.
            "question_type": intent.question_type,
            "vertical": intent.vertical,
            "layer": intent.layer,
            "max_results": intent.max_results,
        }


class HashingRedactor(Redactor):
    """Stable one-way hashes. Debuggable without disclosing.

    A salt is required and must be kept alongside other secrets: an unsalted
    hash of a short clinical vocabulary is trivially reversible by enumerating
    MeSH, which would make the redaction decorative.
    """

    def __init__(self, salt: str, length: int = 12) -> None:
        if not (salt or "").strip():
            raise ValueError(
                "HashingRedactor requires a non-empty salt; an unsalted hash of "
                "a clinical vocabulary is reversible by enumeration"
            )
        self._salt = salt.encode("utf-8")
        self._length = length

    def redact_term(self, term: str) -> str:
        digest = hashlib.sha256(self._salt + term.strip().lower().encode("utf-8"))
        return f"t_{digest.hexdigest()[: self._length]}"


class PassthroughRedactor(Redactor):
    """No redaction. Only legitimate when the trace sink is inside the
    compliance boundary, and the caller must say so explicitly."""

    def __init__(self, acknowledged_internal_sink: bool = False) -> None:
        if not acknowledged_internal_sink:
            raise PHIRedactionRequiredError(
                "PassthroughRedactor sends clinical terms verbatim. Construct it "
                "with acknowledged_internal_sink=True only if the trace sink is "
                "inside your compliance boundary."
            )

    def redact_term(self, term: str) -> str:
        return term


# --------------------------------------------------------------------------- #
# Tracers
# --------------------------------------------------------------------------- #
class Tracer(ABC):
    """Span emitter. Must never break a search."""

    @abstractmethod
    @asynccontextmanager
    async def span(self, name: str, **tags: Any):
        """Open a span. Yields a handle with ``.set_output(...)``."""

    async def aclose(self) -> None:
        """Flush."""


class _NullSpan:
    def set_output(self, **_: Any) -> None:
        return

    def set_tag(self, *_: Any, **__: Any) -> None:
        return


class NullTracer(Tracer):
    """Emits nothing. The default, and correct while REQ-09b is blocked."""

    @asynccontextmanager
    async def span(self, name: str, **tags: Any):
        yield _NullSpan()


class _LangSmithSpan:
    def __init__(self, run: Any) -> None:
        self._run = run
        self._outputs: dict = {}

    def set_output(self, **outputs: Any) -> None:
        self._outputs.update(outputs)

    def set_tag(self, key: str, value: Any) -> None:
        try:
            self._run.extra.setdefault("metadata", {})[key] = value
        except Exception:  # noqa: BLE001 - tracing must never break a search
            pass


class LangSmithTracer(Tracer):
    """Emits spans to LangSmith. Requires an explicit :class:`Redactor`.

    Nothing in the repository wires LangSmith today (findings §3), so this is
    new surface rather than an integration with an existing setup. Every call
    into the SDK is defensive: a tracing outage must degrade to no traces, never
    to a failed consult.
    """

    def __init__(
        self,
        project: str,
        redactor: Optional[Redactor] = None,
        client: Any = None,
    ) -> None:
        if redactor is None:
            raise PHIRedactionRequiredError(
                "LangSmith tracing requires a Redactor. SEARCH_CLIENT_FINDINGS.md "
                "§5 records that no PHI redaction layer exists in this codebase, "
                "and a SearchIntent is patient-derived. Supply a redactor "
                "(HashingRedactor is the minimal option) or leave tracing "
                "disabled. This is REQ-09b's blocking condition, not a default "
                "to be overridden casually."
            )
        self.project = project
        self.redactor = redactor
        self._client = client
        self._stack: list = []

    def _run_tree(self):
        if self._client is not None:
            return self._client
        try:
            from langsmith.run_trees import RunTree  # noqa: PLC0415

            return RunTree
        except Exception:  # noqa: BLE001
            return None

    @asynccontextmanager
    async def span(self, name: str, **tags: Any):
        factory = self._run_tree()
        if factory is None:
            yield _NullSpan()
            return

        run = None
        try:
            parent = self._stack[-1] if self._stack else None
            inputs = tags.pop("inputs", {}) or {}
            if parent is not None and hasattr(parent, "create_child"):
                run = parent.create_child(name=name, run_type="chain", inputs=inputs)
            else:
                run = factory(
                    name=name,
                    run_type="chain",
                    inputs=inputs,
                    project_name=self.project,
                )
            if hasattr(run, "extra"):
                run.extra.setdefault("metadata", {}).update(
                    {k: v for k, v in tags.items() if v is not None}
                )
            self._stack.append(run)
        except Exception as exc:  # noqa: BLE001
            _log.warning("tracing span failed to open %s", kv(error=str(exc)))
            yield _NullSpan()
            return

        handle = _LangSmithSpan(run)
        try:
            yield handle
        except Exception as exc:
            try:
                run.end(error=str(exc))
                run.post()
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            if self._stack and self._stack[-1] is run:
                self._stack.pop()

        try:
            run.end(outputs=handle._outputs)
            run.post()
        except Exception as exc:  # noqa: BLE001
            _log.warning("tracing span failed to close %s", kv(error=str(exc)))


def build_tracer(
    enabled: bool, project: str, redactor: Optional[Redactor] = None
) -> Tracer:
    """Construct the tracer the config asks for, refusing unsafe combinations."""
    if not enabled:
        return NullTracer()
    return LangSmithTracer(project=project, redactor=redactor)


def summarize_evidence_for_trace(evidence: list[Evidence]) -> list[dict]:
    """Trace-safe evidence summary.

    Published literature is not PHI, but full text is large and Tier 2 content
    is licensed, so a span carries identifiers and scores only — never the
    retrieved body.
    """
    return [
        {
            "source_id": e.source_id,
            "source_name": e.source_name,
            "tier": e.source_tier,
            "publication_type": e.publication_type,
            "credibility_score": e.credibility_score,
            "components": e.score_components,
        }
        for e in evidence
    ]


__all__ = [
    "Redactor",
    "HashingRedactor",
    "PassthroughRedactor",
    "Tracer",
    "NullTracer",
    "LangSmithTracer",
    "PHIRedactionRequiredError",
    "build_tracer",
    "summarize_evidence_for_trace",
]
