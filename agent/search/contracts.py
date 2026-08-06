"""
The data contracts every other module in this package depends on (REQ-01),
plus the raw-patient-text guardrail (REQ-08).

Two constraints from SEARCH_CLIENT_FINDINGS.md shape this file:

* **Python 3.9.6** (§8, constraint 3). The spec writes ``str | None``; PEP 604
  unions are a runtime ``TypeError`` under Pydantic v2 on 3.9 even with
  ``from __future__ import annotations``, because Pydantic evaluates the
  annotation string. Every optional is therefore ``Optional[...]``. PEP 585
  builtin generics (``list[str]``, ``dict[str, float]``) *are* valid on 3.9 and
  are used as written.
* **Pydantic v2** (§4, constraint 4) is present but is used in the existing
  repository only for FastAPI request bodies; all domain types there are
  stdlib dataclasses. These models are Pydantic by explicit instruction of the
  spec, which is a deviation from house style and is recorded as such.

The invariant worth stating up front: **a retracted or unlicensed
:class:`Evidence` cannot be constructed.** REQ-01 says to reject those at the
adapter boundary and drop them where they enter. Enforcing it in the model
makes it impossible for one to exist anywhere downstream, whatever an adapter
author does or forgets. Adapters call :func:`evidence_drop_reason` first so the
drop is counted and logged, then construct; the model validator is the backstop
underneath that, not a substitute for it.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from .errors import RawPatientTextError
from .observability import get_logger, kv

_log = get_logger("contracts")


# --------------------------------------------------------------------------- #
# REQ-08 — the raw patient text guardrail
# --------------------------------------------------------------------------- #
# A structured clinical term is short. Patient narrative is not.
MAX_TERM_CHARS = 120

# First-person pronouns. Matched case-insensitively on word boundaries, with
# two clinical carve-outs below, because a false positive here hard-fails a
# legitimate consult and a false negative ships patient prose to NCBI.
_PRONOUN_RE = re.compile(r"\b(i|me|my|mine|myself|we|us|our)\b", re.IGNORECASE)

# "I" is also a roman numeral, and these are real MeSH-preferred terms:
# "Diabetes Mellitus, Type I", "Anti-Arrhythmia Agents, Class I", "Mobitz I",
# "Arnold-Chiari Malformation Type I", "Histocompatibility Antigens Class I".
# A standalone "I" preceded by one of these classifiers is a numeral, not a
# pronoun.
_ROMAN_NUMERAL_CLASSIFIERS = frozenset(
    {
        "type", "class", "grade", "stage", "phase", "factor", "group", "level",
        "category", "tier", "mobitz", "chiari", "gaucher", "arnold", "mhc",
        "hla", "men", "cn", "nyha", "killip", "child", "salter", "gustilo",
        "angle", "degree", "division", "part", "step", "line", "generation",
    }
)

# "ME" in caps is myalgic encephalomyelitis (ME/CFS), a real condition. The
# lowercase pronoun "me" is not. Case is the discriminator, so this check runs
# against the original casing rather than the lowered copy.
_ME_DISEASE_RE = re.compile(r"\bME\b")

# Temporal narrative phrasing. Named in REQ-08; kept as a tunable list because
# this is the pattern set most likely to need extending once real intake text
# is observed in staging.
_NARRATIVE_PATTERNS = (
    (re.compile(r"\bfor the past\b", re.IGNORECASE), "temporal narrative 'for the past'"),
    (re.compile(r"\bsince last\b", re.IGNORECASE), "temporal narrative 'since last'"),
    (re.compile(r"\bstarted\b", re.IGNORECASE), "temporal narrative 'started'"),
)


def _pronoun_reason(term: str) -> Optional[str]:
    """Return a reason string if ``term`` carries a first-person pronoun."""
    tokens = re.findall(r"[A-Za-z']+", term)
    lowered = [t.lower() for t in tokens]

    for index, token in enumerate(lowered):
        if not _PRONOUN_RE.fullmatch(token):
            continue

        # Carve-out 1: roman numeral "I" after a classifier noun.
        if token == "i":
            previous = lowered[index - 1] if index > 0 else ""
            if previous in _ROMAN_NUMERAL_CLASSIFIERS:
                continue
            # A trailing bare "I" with a preceding word is almost always a
            # numeral ("Glycogen Storage Disease I"); a leading "I" is a
            # pronoun ("I have ...").
            if index > 0 and index == len(lowered) - 1:
                continue

        # Carve-out 2: "ME" in caps is myalgic encephalomyelitis.
        if token == "me" and _ME_DISEASE_RE.search(term):
            continue

        return f"first-person pronoun {tokens[index]!r}"
    return None


def assert_structured_term(field: str, term: str) -> None:
    """Raise :class:`RawPatientTextError` if ``term`` looks like patient prose.

    This is the highest-value guardrail in the component (REQ-08). It runs
    before any adapter is constructed, let alone called, and logs at CRITICAL
    on rejection so the upstream layer that leaked raw text is findable.
    """
    text = (term or "").strip()

    if not text:
        reason = "empty term"
    elif len(text) > MAX_TERM_CHARS:
        reason = f"length {len(text)} exceeds {MAX_TERM_CHARS} characters"
    else:
        reason = _pronoun_reason(text) or ""
        if not reason:
            for pattern, description in _NARRATIVE_PATTERNS:
                if pattern.search(text):
                    reason = description
                    break

    if not reason:
        return

    _log.critical(
        "raw patient text detected in SearchIntent — search refused %s",
        kv(field=field, reason=reason, term_len=len(text), term=text),
    )
    raise RawPatientTextError(field, text, reason)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
QuestionType = Literal["treatment", "diagnosis", "prognosis", "harm", "background"]
Layer = Literal["general_diagnostic", "assessment", "plan"]
Audience = Literal["patient", "physician_only"]
SourceTier = Literal[1, 2, 3, 4]


class SessionContext(BaseModel):
    """Who is asking, and under which consult.

    Not specified by the prompt, but ``search(intent, session_ctx)`` requires
    it and every audit row is keyed by ``session_id``. Deliberately carries no
    clinical payload: it is an identity and correlation object, so it can be
    attached to a trace (REQ-09b) without dragging PHI across a process
    boundary.
    """

    session_id: str
    encounter_id: Optional[str] = None
    actor: Optional[str] = None

    @field_validator("session_id")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not (value or "").strip():
            raise ValueError("session_id must be a non-empty string")
        return value.strip()


class SearchIntent(BaseModel):
    """A structured clinical question. Never patient language (REQ-08)."""

    conditions: list[str]
    interventions: list[str] = Field(default_factory=list)
    population_qualifiers: list[str] = Field(default_factory=list)
    question_type: QuestionType
    vertical: Optional[str] = None
    layer: Layer
    max_results: int = 10

    @field_validator("max_results")
    @classmethod
    def _sane_max_results(cls, value: int) -> int:
        if value < 1:
            raise ValueError("max_results must be >= 1")
        return min(value, 50)

    @model_validator(mode="after")
    def _validate_terms(self) -> "SearchIntent":
        # REQ-08 applies to every free-text term list, not only `conditions`.
        # The requirement names conditions; extending it to interventions and
        # population qualifiers is strictly safer and costs nothing, since the
        # same narrative leak lands in any of the three.
        for field_name in ("conditions", "interventions", "population_qualifiers"):
            for term in getattr(self, field_name):
                assert_structured_term(field_name, term)

        if not self.conditions and not self.interventions:
            raise ValueError(
                "a SearchIntent needs at least one condition or intervention; "
                "an empty intent cannot be routed to a tier"
            )
        return self

    def normalized_key(self) -> str:
        """Stable hash of the clinical question, for session dedup (REQ-08).

        ``max_results`` is excluded: asking for 5 or 15 results is the same
        question. ``layer`` is included, because REQ-08 wires two distinct call
        sites and the pre-plan search legitimately re-asks the same clinical
        question in a planning frame.
        """
        payload = {
            "conditions": sorted(c.strip().lower() for c in self.conditions),
            "interventions": sorted(i.strip().lower() for i in self.interventions),
            "population": sorted(
                p.strip().lower() for p in self.population_qualifiers
            ),
            "question_type": self.question_type,
            "vertical": (self.vertical or "general").strip().lower(),
            "layer": self.layer,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def summary(self) -> str:
        """One-line description safe for an application log."""
        return (
            f"{'+'.join(self.conditions) or '-'}"
            f"/{'+'.join(self.interventions) or '-'}"
            f" [{self.question_type},{self.layer},{self.vertical or 'general'}]"
        )


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
def evidence_drop_reason(
    is_retracted: bool, license_code: Optional[str]
) -> Optional[str]:
    """Why this candidate must not become :class:`Evidence`, or ``None``.

    Adapters call this *before* constructing, so the drop is counted and
    logged where it happens (REQ-01, REQ-12.6) rather than surfacing as an
    opaque validation error.
    """
    if is_retracted:
        return "retracted"
    if not (license_code or "").strip():
        return "missing license_code"
    return None


class Evidence(BaseModel):
    """One retrieved, scored, citable item.

    Construction enforces the REQ-01 rejection rule: a retracted item, or one
    with no ``license_code``, raises rather than materialising. ``is_retracted``
    remains on the model because the audit trail must show the check was
    performed, not merely that nothing retracted came back.
    """

    content: str
    source_id: str
    source_name: str
    source_tier: SourceTier
    publication_type: Optional[str] = None
    source_version: Optional[str] = None
    revision_date: Optional[date] = None
    publication_date: Optional[date] = None
    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    license_code: str
    audience: Audience = "physician_only"
    is_retracted: bool = False
    credibility_score: float = 0.0
    score_components: dict[str, float] = Field(default_factory=dict)
    url: Optional[str] = None

    @model_validator(mode="after")
    def _enforce_admissibility(self) -> "Evidence":
        reason = evidence_drop_reason(self.is_retracted, self.license_code)
        if reason:
            raise ValueError(
                f"inadmissible evidence from {self.source_name}"
                f" ({self.source_id}): {reason}"
            )
        if not 0.0 <= self.credibility_score <= 1.0:
            raise ValueError(
                f"credibility_score {self.credibility_score} outside [0,1]"
            )
        return self

    def age_years(self, as_of: Optional[date] = None) -> Optional[float]:
        """Years since publication, or ``None`` when the date is unknown."""
        if self.publication_date is None:
            return None
        reference = as_of or datetime.now(timezone.utc).date()
        return max(0.0, (reference - self.publication_date).days / 365.25)


class IssuedQuery(BaseModel):
    """One outbound query, recorded verbatim so it can be replayed (REQ-09a)."""

    source_name: str
    query_string: str
    http_status: Optional[int] = None
    result_count: int = 0
    latency_ms: int = 0
    rate_limited: bool = False
    retry_count: int = 0
    round_index: int = 0
    tier: Optional[int] = None
    error: Optional[str] = None


class SearchGap(BaseModel):
    """A named reason round N+1 is allowed to run (REQ-06)."""

    gap_type: Literal[
        "no_results",
        "wrong_population",
        "wrong_intervention",
        "insufficient_evidence_grade",
        "stale",
    ]
    refinement: str


class QueryPlan(BaseModel):
    """What a round asks an adapter to do.

    The contract between the router and the adapters. Round one carries a bare
    intent; round two carries the *same* intent plus the deterministic
    modifiers produced by a named :class:`SearchGap` (REQ-06). Keeping the
    refinements as explicit typed fields — rather than letting a model rewrite
    the query string — is what makes round two reproducible, and what stops it
    from silently returning worse results than round one.
    """

    intent: SearchIntent
    round_index: int = 0
    tier: int = 1
    # REQ-06 `insufficient_evidence_grade`: restrict to stronger designs.
    publication_type_filter: Optional[str] = None
    # REQ-06 `stale`: widen the date window one step, in years.
    date_window_years: Optional[int] = None
    # REQ-06 `no_results`: drop the most specific term and broaden to the
    # parent concept.
    broaden: bool = False
    # REQ-06 `wrong_population` / `wrong_intervention`: terms the router has
    # already folded into the intent, retained here for the audit trail.
    applied_gap: Optional[SearchGap] = None

    def effective_terms(self) -> list[str]:
        """Condition terms after broadening, most specific dropped first."""
        terms = list(self.intent.conditions)
        if self.broaden and len(terms) > 1:
            # "Most specific" is approximated by term length: a multi-word
            # qualified term ("Migraine with Aura, Chronic") is narrower than
            # its parent ("Migraine Disorders"). Deterministic and inspectable,
            # which beats an LLM judgement call here.
            terms = sorted(terms, key=len)[:-1]
        return terms


class SearchResult(BaseModel):
    """What the caller gets back. Always a value; never an exception for
    "retrieval went badly" — a consult is not blocked on evidence (REQ-02)."""

    evidence: list[Evidence] = Field(default_factory=list)
    tiers_searched: list[int] = Field(default_factory=list)
    rounds_executed: int = 0
    queries_issued: list[IssuedQuery] = Field(default_factory=list)
    degraded: bool = False
    degradation_reasons: list[str] = Field(default_factory=list)
    total_latency_ms: int = 0
    # Addition to the spec's model: without it the caller cannot tie a returned
    # result to its row in `search_calls`, which is the whole point of the
    # audit trail.
    search_call_id: Optional[str] = None
    cache_hit: bool = False

    def mark_degraded(self, reason: str) -> None:
        self.degraded = True
        if reason not in self.degradation_reasons:
            self.degradation_reasons.append(reason)


def utcnow() -> datetime:
    """Single source of truth for "now", so tests can reason about it."""
    return datetime.now(timezone.utc)


def to_jsonable(value: Any) -> Any:
    """Coerce models/dates into something ``json.dumps`` accepts."""
    if isinstance(value, BaseModel):
        return json.loads(value.model_dump_json())
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


__all__ = [
    "MAX_TERM_CHARS",
    "assert_structured_term",
    "SessionContext",
    "SearchIntent",
    "Evidence",
    "IssuedQuery",
    "SearchGap",
    "QueryPlan",
    "SearchResult",
    "QuestionType",
    "Layer",
    "Audience",
    "SourceTier",
    "evidence_drop_reason",
    "utcnow",
    "to_jsonable",
]
