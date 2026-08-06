"""
Composition root — builds a registry and a client from config (REQ-01).

Kept separate from :mod:`agent.search.client` on purpose. ``SearchClient``
names no adapter and imports no adapter module; this is the only place that
knows which sources exist, so adding one edits this file and never that one.

The conditional registrations are the interesting part:

* **DynaMed** registers only when the contract is enabled. While disabled,
  Tier 2 is absent from the registry, so the router skips it entirely rather
  than selecting a tier that returns nothing — this is "ship tiers 1/3/4"
  expressed as code.
* **The local corpus** registers only when a backend is supplied. Until the
  index exists there is no Tier 3, and the router falls through to Tier 1.
* **MEDLINE guideline search** is offered as a Tier 3 stand-in, because
  guideline bodies publish PDFs with no common API and MEDLINE scoped by
  guideline publication type is the only programmatic route to a
  recommendation statement before the corpus is built.
"""
from __future__ import annotations

import logging
from typing import Optional

from .adapters.base import AdapterRegistry
from .adapters.drug_label import DrugLabelAdapter
from .adapters.europepmc import EuropePmcAdapter
from .adapters.eutils import (
    make_cochrane_adapter,
    make_guideline_medline_adapter,
    make_landmark_adapter,
    make_pubmed_adapter,
)
from .adapters.local_corpus import CorpusBackend, LocalCorpusAdapter
from .audit import AuditStore, SqliteAuditStore
from .breaker import BreakerRegistry
from .client import SearchClient
from .config import (
    SOURCE_DAILYMED,
    SOURCE_EUROPE_PMC,
    SOURCE_EUTILS,
    SOURCE_LOCAL_CORPUS,
    SearchConfig,
)
from .observability import get_logger, kv
from .ratelimit import BucketStore, MemoryBucketStore, RateLimiter
from .tracing import Redactor, Tracer, build_tracer
from .transport import RequestsThreadTransport, Transport

_log = get_logger("wiring")


def build_registry(
    config: SearchConfig,
    transport: Optional[Transport] = None,
    bucket_store: Optional[BucketStore] = None,
    corpus_backend: Optional[CorpusBackend] = None,
    include_medline_guidelines: bool = True,
) -> tuple:
    """Construct every adapter the config permits.

    Returns ``(registry, bucket_store, transport)`` so the caller can share the
    same limiter state and transport with the client.
    """
    transport = transport or RequestsThreadTransport(
        user_agent=f"{config.ncbi_tool_name} ({config.ncbi_email or 'no-contact'})"
    )
    bucket_store = bucket_store or MemoryBucketStore()
    limiter = RateLimiter(bucket_store, config.source_limits)
    breakers = BreakerRegistry(config.breaker)
    registry = AdapterRegistry()

    eutils_common = dict(
        limits=config.limits_for(SOURCE_EUTILS),
        transport=transport,
        limiter=limiter,
        # One breaker for the whole E-utilities host: PubMed, Cochrane and the
        # landmark journals fail together because they are one API.
        breaker=breakers.get(SOURCE_EUTILS),
        retry=config.retry,
        api_key=config.ncbi_api_key,
        tool_name=config.ncbi_tool_name,
        email=config.ncbi_email,
    )
    registry.register(make_pubmed_adapter(**eutils_common))
    registry.register(make_cochrane_adapter(**eutils_common))
    registry.register(make_landmark_adapter(**eutils_common))

    registry.register(
        EuropePmcAdapter(
            limits=config.limits_for(SOURCE_EUROPE_PMC),
            transport=transport,
            limiter=limiter,
            breaker=breakers.get(SOURCE_EUROPE_PMC),
            retry=config.retry,
        )
    )

    registry.register(
        DrugLabelAdapter(
            limits=config.limits_for(SOURCE_DAILYMED),
            transport=transport,
            limiter=limiter,
            breaker=breakers.get(SOURCE_DAILYMED),
            retry=config.retry,
        )
    )

    if corpus_backend is not None:
        registry.register(
            LocalCorpusAdapter(
                limits=config.limits_for(SOURCE_LOCAL_CORPUS),
                transport=transport,
                limiter=limiter,
                breaker=breakers.get(SOURCE_LOCAL_CORPUS),
                retry=config.retry,
                backend=corpus_backend,
            )
        )
    elif include_medline_guidelines:
        registry.register(make_guideline_medline_adapter(**eutils_common))
        _log.info(
            "no local corpus supplied; Tier 3 served by MEDLINE guideline search %s",
            kv(detail="guideline coverage is MEDLINE-mediated until the corpus exists"),
        )

    if config.dynamed_enabled:
        from .adapters.dynamed import DynamedAdapter  # noqa: PLC0415
        from .auth import TokenManager  # noqa: PLC0415

        async def _fetch_token() -> tuple:
            raise NotImplementedError(
                "DynaMed token endpoint is unspecified until the contract is "
                "signed; supply a TokenManager explicitly"
            )

        registry.register(
            DynamedAdapter(
                limits=config.limits_for("dynamed"),
                transport=transport,
                limiter=limiter,
                breaker=breakers.get("dynamed"),
                retry=config.retry,
                base_url=config.dynamed_base_url,
                token_manager=TokenManager("dynamed", _fetch_token, config.auth),
                enabled=True,
            )
        )
    else:
        _log.warning(
            "DynaMed not enabled; Tier 2 unavailable %s",
            kv(detail="shipping tiers 1/3/4 — routing will skip tier 2"),
        )

    return registry, bucket_store, transport


def build_default_client(
    config: Optional[SearchConfig] = None,
    logger: Optional[logging.Logger] = None,
    audit_store: Optional[AuditStore] = None,
    transport: Optional[Transport] = None,
    bucket_store: Optional[BucketStore] = None,
    corpus_backend: Optional[CorpusBackend] = None,
    tracer: Optional[Tracer] = None,
    redactor: Optional[Redactor] = None,
) -> SearchClient:
    """Build a fully wired :class:`SearchClient`.

    Every dependency is overridable; nothing is a module-level singleton and
    nothing is read from the environment unless ``config`` is omitted, in which
    case :meth:`SearchConfig.from_env` is called here — explicitly, once, at
    construction time rather than at import.
    """
    config = config or SearchConfig.from_env()
    registry, buckets, _ = build_registry(
        config,
        transport=transport,
        bucket_store=bucket_store,
        corpus_backend=corpus_backend,
    )
    return SearchClient(
        config,
        logger,
        audit_store or SqliteAuditStore(config.audit_db_path),
        registry=registry,
        bucket_store=buckets,
        tracer=tracer
        or build_tracer(config.tracing_enabled, config.tracing_project, redactor),
    )


__all__ = ["build_registry", "build_default_client"]
