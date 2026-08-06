"""
Configuration for the search client (REQ-02, REQ-04).

Everything tunable lives here as data: per-source limits, evidence weights,
per-vertical recency half-lives, session budgets, retry and breaker settings.
No module in this package reads an environment variable at import time.

That last point is a direct correction of an existing defect recorded in
SEARCH_CLIENT_FINDINGS.md §6 (constraint 6): :mod:`agent.ncbi` captures
``NCBI_API_KEY`` into a module-level constant and derives its rate limit from
it *at import*, which is why ``load_dotenv()`` has to run before the import and
why the rate limit cannot be changed at runtime. :meth:`SearchConfig.from_env`
is an explicit call the caller makes when it chooses to, so the same value is
read once, late, and can be overridden in tests without monkeypatching a
module global.
"""
from __future__ import annotations

import os
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

RateLimitBackend = Literal["memory", "redis"]

# Canonical source names. Adapters register under these keys and config is
# looked up by them, so a typo surfaces as a KeyError at construction rather
# than as a silently unlimited adapter.
SOURCE_EUTILS = "ncbi_eutils"
SOURCE_EUROPE_PMC = "europe_pmc"
SOURCE_DYNAMED = "dynamed"
SOURCE_LOCAL_CORPUS = "local_corpus"
SOURCE_DAILYMED = "dailymed"
SOURCE_RXNORM = "rxnorm"


# --------------------------------------------------------------------------- #
# Per-source limits (REQ-02)
# --------------------------------------------------------------------------- #
class SourceLimits(BaseModel):
    """Limits an adapter declares. Config, never code."""

    requests_per_second: float
    max_results_per_query: int
    timeout_ms: int
    daily_quota: Optional[int] = None
    burst_capacity: int = 1

    @model_validator(mode="after")
    def _sane(self) -> "SourceLimits":
        if self.requests_per_second <= 0:
            raise ValueError("requests_per_second must be > 0")
        if self.burst_capacity < 1:
            raise ValueError("burst_capacity must be >= 1")
        if self.timeout_ms < 1:
            raise ValueError("timeout_ms must be >= 1")
        return self


def default_source_limits(has_ncbi_key: bool = False) -> dict[str, SourceLimits]:
    """Seed limits from the REQ-02 table.

    ``has_ncbi_key`` is a parameter rather than an environment read so the
    limit is a function of explicit configuration.
    """
    return {
        # 3/sec without a key, 10/sec with one; NCBI answers 429 on exceed.
        # Seeded a touch under each ceiling — a token bucket that runs exactly
        # at the published rate will still trip it under clock skew.
        SOURCE_EUTILS: SourceLimits(
            requests_per_second=9.0 if has_ncbi_key else 2.8,
            max_results_per_query=50,
            timeout_ms=6000,
            daily_quota=None,
            burst_capacity=3 if has_ncbi_key else 1,
        ),
        # Unpublished limit. REQ-02 says start at 5/sec, measure, and back off
        # hard on any non-200.
        SOURCE_EUROPE_PMC: SourceLimits(
            requests_per_second=5.0,
            max_results_per_query=50,
            timeout_ms=6000,
            daily_quota=50_000,
            burst_capacity=2,
        ),
        # Per contract — unknown until the agreement is signed. Deliberately
        # pessimistic so an accidental enablement cannot flood a paid endpoint.
        # See the open questions in the final report.
        SOURCE_DYNAMED: SourceLimits(
            requests_per_second=1.0,
            max_results_per_query=10,
            timeout_ms=8000,
            daily_quota=1_000,
            burst_capacity=1,
        ),
        # openFDA permits 240 requests/minute without a key. Seeded well under
        # it, matching the interval the existing agent/drugs.py already uses.
        SOURCE_DAILYMED: SourceLimits(
            requests_per_second=3.0,
            max_results_per_query=25,
            timeout_ms=5000,
            daily_quota=None,
            burst_capacity=2,
        ),
        # Local index: bounded by the DB connection pool, not by courtesy.
        SOURCE_LOCAL_CORPUS: SourceLimits(
            requests_per_second=50.0,
            max_results_per_query=50,
            timeout_ms=2000,
            daily_quota=None,
            burst_capacity=10,
        ),
    }


# --------------------------------------------------------------------------- #
# Credibility scoring (REQ-04)
# --------------------------------------------------------------------------- #
class ScoringConfig(BaseModel):
    """Composite credibility scoring parameters."""

    evidence_component_weight: float = 0.5
    recency_component_weight: float = 0.3
    relevance_component_weight: float = 0.2

    # REQ-04 table, keyed by canonical publication type. Raw source strings are
    # normalised onto these keys in agent.search.scoring.
    evidence_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "practice_guideline": 1.00,
            "systematic_review": 0.90,
            "meta_analysis": 0.90,
            "point_of_care": 0.85,
            "rct": 0.70,
            "cohort": 0.50,
            "case_control": 0.50,
            "case_report": 0.20,
            "case_series": 0.20,
            "narrative_review": 0.15,
            "editorial": 0.15,
        }
    )
    # Not in the REQ-04 table: what an unrecognised publication type scores.
    # Chosen below case_control and above case_report, so an unlabelled record
    # can surface but never outranks a typed one of real weight.
    unknown_evidence_weight: float = 0.30

    # Exponential decay half-life in years, per vertical (REQ-04 seeds).
    # GLP-1 evidence from 2021 is nearly worthless; ICHD-3 criteria are not.
    half_life_years: dict[str, float] = Field(
        default_factory=lambda: {
            "headache": 7.0,
            "derm": 5.0,
            "glp1": 2.0,
            "hair_loss": 6.0,
            "general": 5.0,
        }
    )
    default_half_life_years: float = 5.0

    # Used by escalation predicate 3 (REQ-05): "no result's publication_date
    # falls within the vertical's recency window". Not specified numerically by
    # the spec; seeded here at roughly two half-lives and tunable.
    recency_window_years: dict[str, float] = Field(
        default_factory=lambda: {
            "headache": 12.0,
            "derm": 10.0,
            "glp1": 5.0,
            "hair_loss": 10.0,
            "general": 10.0,
        }
    )
    default_recency_window_years: float = 10.0

    # An item with no publication date at all. Neither fresh nor provably
    # stale; scored as a middling decay rather than zero, so an undated
    # guideline is not buried beneath a dated case report.
    missing_date_recency_score: float = 0.4

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> "ScoringConfig":
        total = (
            self.evidence_component_weight
            + self.recency_component_weight
            + self.relevance_component_weight
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                "composite component weights must sum to 1.0, got "
                f"{total:.4f} — a composite that does not normalise makes "
                "credibility_score incomparable across calls"
            )
        for name, weight in self.evidence_weights.items():
            if not 0.0 <= weight <= 1.0:
                raise ValueError(f"evidence weight for {name} outside [0,1]")
        return self

    def half_life_for(self, vertical: Optional[str]) -> float:
        return self.half_life_years.get(
            (vertical or "general").strip().lower(), self.default_half_life_years
        )

    def recency_window_for(self, vertical: Optional[str]) -> float:
        return self.recency_window_years.get(
            (vertical or "general").strip().lower(),
            self.default_recency_window_years,
        )

    def weight_for(self, publication_type: Optional[str]) -> float:
        if not publication_type:
            return self.unknown_evidence_weight
        return self.evidence_weights.get(
            publication_type, self.unknown_evidence_weight
        )


# --------------------------------------------------------------------------- #
# Budgets, escalation, resilience
# --------------------------------------------------------------------------- #
class SessionBudget(BaseModel):
    """Per-session ceilings (REQ-02, REQ-11).

    Exhaustion degrades; it never blocks a consult. The one exception is
    ``max_searches_per_session``, which refuses (REQ-11) because a consult
    needing a fifth distinct evidence search has an upstream routing problem
    that must be made visible rather than absorbed.
    """

    max_rounds: int = 2
    # Counted in *logical* searches — one per source per round — not HTTP round
    # trips. E-utilities spends two calls (esearch, then efetch) answering one
    # search, so a round-trip count would exhaust this on a single four-source
    # round and make escalation structurally unreachable.
    max_total_queries: int = 6
    max_total_latency_ms: int = 4000
    max_searches_per_session: int = 4


class EscalationConfig(BaseModel):
    """Thresholds for should_escalate() (REQ-05)."""

    min_results: int = 3
    escalation_threshold: float = 0.6


class RetryConfig(BaseModel):
    """Exponential backoff with jitter (REQ-12.1)."""

    max_retries: int = 3
    base_delay_ms: int = 200
    max_delay_ms: int = 2000
    jitter_ratio: float = 0.25
    # Statuses worth retrying. 429 and 5xx only — a 400 will fail identically
    # every time and retrying it just spends the latency budget.
    retry_statuses: tuple[int, ...] = (429, 500, 502, 503, 504)


class CircuitBreakerConfig(BaseModel):
    """Per-source breaker (REQ-12.7)."""

    failure_threshold: int = 5
    cooldown_seconds: float = 30.0
    half_open_max_calls: int = 1


class AuthConfig(BaseModel):
    """OAuth handling for licensed sources (REQ-10, REQ-12.2)."""

    # Refresh proactively at 80% of token TTL. Reactive refresh on 401 doubles
    # latency at every expiry boundary.
    refresh_at_ttl_fraction: float = 0.8
    min_ttl_seconds: float = 30.0


# --------------------------------------------------------------------------- #
# Root config
# --------------------------------------------------------------------------- #
class SearchConfig(BaseModel):
    """Root configuration object, injected into SearchClient (REQ-01)."""

    source_limits: dict[str, SourceLimits] = Field(
        default_factory=default_source_limits
    )
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    budget: SessionBudget = Field(default_factory=SessionBudget)
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)

    # Retrieval over-fetch multiplier (REQ-07): pull ~3x max_results by
    # relevance, score locally, then truncate.
    overfetch_multiplier: float = 3.0

    # Rate limiter topology (REQ-02).
    rate_limit_backend: RateLimitBackend = "memory"
    redis_url: Optional[str] = None
    worker_count: int = 1

    # Verticals that have a local guideline pack, which is what makes Tier 3
    # selectable (REQ-03). Empty means Tier 3 is never chosen and the router
    # falls through to Tier 1 — correct behaviour before the corpus is built.
    guideline_verticals: tuple[str, ...] = ()

    # REQ-03 routes a "novel or off-label intervention" straight to Tier 1.
    # That is a formulary fact, not something derivable from the code, so it is
    # configuration owned by the formulary layer. Empty means the clause never
    # fires, which is the safe default — it costs a round of escalation, not a
    # wrong answer.
    novel_interventions: tuple[str, ...] = ()

    # Source identification, per NCBI's usage policy.
    ncbi_api_key: Optional[str] = None
    ncbi_tool_name: str = "curie-search-client"
    ncbi_email: Optional[str] = None

    dynamed_enabled: bool = False
    dynamed_base_url: Optional[str] = None
    dynamed_client_id: Optional[str] = None
    dynamed_client_secret: Optional[str] = None

    # Audit database (REQ-09a). SQLite path or a DSN.
    audit_db_path: str = "curie_search_audit.db"

    # Tracing (REQ-09b). Off unless explicitly enabled *and* a redactor is
    # supplied — see agent.search.tracing.
    tracing_enabled: bool = False
    tracing_project: str = "curie-search"

    @model_validator(mode="after")
    def _validate_topology(self) -> "SearchConfig":
        # REQ-02: a per-process limiter across four workers is four times the
        # intended rate and will get the shared NCBI key throttled. This is a
        # hard failure rather than a warning, because the symptom in production
        # is a throttled key affecting every consult, and the fix is one
        # config line.
        if self.worker_count > 1 and self.rate_limit_backend != "redis":
            raise ValueError(
                f"worker_count={self.worker_count} with "
                f"rate_limit_backend={self.rate_limit_backend!r}: a per-process "
                "limiter across N workers issues N times the configured rate. "
                "Set rate_limit_backend='redis' and redis_url, or run a single "
                "worker."
            )
        if self.rate_limit_backend == "redis" and not self.redis_url:
            raise ValueError("rate_limit_backend='redis' requires redis_url")
        if self.dynamed_enabled and not self.dynamed_base_url:
            raise ValueError("dynamed_enabled=True requires dynamed_base_url")
        if self.overfetch_multiplier < 1.0:
            raise ValueError(
                "overfetch_multiplier must be >= 1.0; scoring cannot promote a "
                "record that was never retrieved"
            )
        return self

    def limits_for(self, source_name: str) -> SourceLimits:
        try:
            return self.source_limits[source_name]
        except KeyError:
            raise KeyError(
                f"no SourceLimits configured for {source_name!r}; "
                f"known sources: {sorted(self.source_limits)}"
            ) from None

    # ----------------------------------------------------------------- #
    @classmethod
    def from_env(cls, **overrides: object) -> "SearchConfig":
        """Build from environment variables. Called explicitly, never on import.

        Keyword overrides win over the environment, which is what makes this
        usable from a test without touching ``os.environ``.
        """

        def _int(name: str, default: int) -> int:
            raw = os.getenv(name)
            try:
                return int(raw) if raw not in (None, "") else default
            except ValueError:
                return default

        def _bool(name: str, default: bool) -> bool:
            raw = (os.getenv(name) or "").strip().lower()
            if not raw:
                return default
            return raw in ("1", "true", "yes", "on")

        api_key = os.getenv("NCBI_API_KEY") or None
        backend: RateLimitBackend = (
            "redis" if (os.getenv("CURIE_RATE_LIMIT_BACKEND") == "redis") else "memory"
        )
        verticals = tuple(
            v.strip().lower()
            for v in (os.getenv("CURIE_GUIDELINE_VERTICALS") or "").split(",")
            if v.strip()
        )

        base: dict[str, object] = {
            "source_limits": default_source_limits(has_ncbi_key=bool(api_key)),
            "ncbi_api_key": api_key,
            "ncbi_tool_name": os.getenv("NCBI_TOOL_NAME") or "curie-search-client",
            "ncbi_email": os.getenv("NCBI_EMAIL") or None,
            "rate_limit_backend": backend,
            "redis_url": os.getenv("CURIE_REDIS_URL") or None,
            "worker_count": _int("CURIE_WORKER_COUNT", 1),
            "guideline_verticals": verticals,
            "novel_interventions": tuple(
                n.strip().lower()
                for n in (os.getenv("CURIE_NOVEL_INTERVENTIONS") or "").split(",")
                if n.strip()
            ),
            "dynamed_enabled": _bool("CURIE_DYNAMED_ENABLED", False),
            "dynamed_base_url": os.getenv("CURIE_DYNAMED_BASE_URL") or None,
            "dynamed_client_id": os.getenv("CURIE_DYNAMED_CLIENT_ID") or None,
            "dynamed_client_secret": os.getenv("CURIE_DYNAMED_CLIENT_SECRET") or None,
            "audit_db_path": os.getenv("CURIE_AUDIT_DB")
            or "curie_search_audit.db",
            "tracing_enabled": _bool("CURIE_TRACING_ENABLED", False),
            "tracing_project": os.getenv("CURIE_TRACING_PROJECT") or "curie-search",
        }
        base.update(overrides)
        return cls(**base)  # type: ignore[arg-type]


__all__ = [
    "SourceLimits",
    "ScoringConfig",
    "SessionBudget",
    "EscalationConfig",
    "RetryConfig",
    "CircuitBreakerConfig",
    "AuthConfig",
    "SearchConfig",
    "default_source_limits",
    "SOURCE_EUTILS",
    "SOURCE_EUROPE_PMC",
    "SOURCE_DYNAMED",
    "SOURCE_LOCAL_CORPUS",
    "SOURCE_DAILYMED",
    "SOURCE_RXNORM",
]
