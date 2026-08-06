"""
DynaMed adapter — Tier 2 point-of-care. **Stubbed: contract not signed.**

The build order is explicit: *if the DynaMed contract is not signed, stub it
behind the adapter interface and ship tiers 1/3/4. Do not build against an
endpoint you cannot test.* SEARCH_CLIENT_FINDINGS.md §2 and §6 confirm the
position — DynaMed is registered in ``agent/registry.py`` as ``LICENSED`` with
the note "License required. Not wired up", and every currently-wired API in the
repository is keyless, so there is not even an authenticated-client pattern to
copy.

So this module contains:

* the adapter class, with auth, limits and the guarded request path wired
  through :class:`~agent.search.adapters.base.SourceAdapter` exactly like a
  real source;
* :meth:`DynamedAdapter._parse` isolated as the single method that encodes
  assumptions about the response shape — the one place that will need editing
  once the API is observable;
* a hard refusal to construct while ``dynamed_enabled`` is false.

What it deliberately does **not** contain is a plausible-looking parser
asserted by tests written against an invented payload. That would produce green
tests that prove nothing and would read, to the next engineer, as a working
integration.

**Registration is conditional.** :func:`agent.search.wiring.build_registry`
registers this adapter only when the contract is enabled. While disabled, Tier
2 is absent from the registry entirely, so
:func:`~agent.search.router.select_initial_tier` skips it and routes to Tier 1
or 3 — which is what "ship tiers 1/3/4" means in code, rather than a Tier 2
that is selected and then returns nothing.
"""
from __future__ import annotations

from typing import Optional

from ..auth import TokenManager
from ..config import SOURCE_DYNAMED
from ..contracts import QueryPlan
from ..errors import AdapterError, SchemaDriftError
from ..observability import get_logger
from .base import AdapterResult, EvidenceCandidate, SourceAdapter

_log = get_logger("adapter.dynamed")

# Licensed point-of-care content. Never ingestible into an answer without the
# agreement in force, and the access vocabulary here matches the terms already
# recorded for DynaMed in agent/registry.py.
DYNAMED_LICENSE_CODE = "licensed-dynamed"


class DynamedNotLicensedError(AdapterError):
    """Raised when the adapter is constructed without an active contract."""


class DynamedAdapter(SourceAdapter):
    """EBSCO DynaMed point-of-care reference (Tier 2)."""

    name = "dynamed"
    limiter_key = SOURCE_DYNAMED
    tier = 2
    default_license_code = DYNAMED_LICENSE_CODE

    def __init__(
        self,
        *args,
        base_url: Optional[str],
        token_manager: Optional[TokenManager] = None,
        enabled: bool = False,
        **kwargs,
    ) -> None:
        if not enabled:
            raise DynamedNotLicensedError(
                self.name,
                "DynaMed requires a signed license. The adapter is stubbed and "
                "must not be registered until the contract is in force and the "
                "response shape has been observed against the real endpoint. "
                "Ship tiers 1/3/4 in the meantime.",
            )
        if not base_url:
            raise DynamedNotLicensedError(
                self.name, "dynamed_base_url is required when enabled"
            )
        self.base_url = base_url.rstrip("/")
        self.tokens = token_manager
        super().__init__(*args, **kwargs)

    async def fetch(
        self,
        intent: object,
        limit: int,
        deadline: Optional[float],
        round_index: int,
        result: AdapterResult,
    ) -> list[EvidenceCandidate]:
        plan: QueryPlan = intent  # type: ignore[assignment]
        terms = list(plan.effective_terms()) + list(plan.intent.interventions)
        if not terms:
            return []

        headers = {}
        if self.tokens is not None:
            # Proactive refresh at 80% TTL happens inside get_token (REQ-12.2).
            token = await self.tokens.get_token()
            headers.update(token.header())

        response = await self._request(
            f"{self.base_url}/content/search",
            {
                "query": " AND ".join(terms),
                "limit": min(self.limits.max_results_per_query, max(1, limit)),
            },
            result,
            round_index=round_index,
            deadline=deadline,
            headers=headers,
        )
        return self._parse(response.text, result)

    def _parse(self, payload: str, result: AdapterResult) -> list[EvidenceCandidate]:
        """Map a DynaMed response onto candidates.

        **Unverified.** Every assumption about the response shape lives in this
        method and nowhere else, so bringing the integration up once the
        contract is signed is a single-method change plus its cassette. Until
        the payload has been observed against the real endpoint, this refuses
        rather than guessing: a wrong parser that silently yields zero results
        looks identical to a source with no matching content, and that
        confusion in a Tier 2 point-of-care lookup is worth avoiding.
        """
        raise SchemaDriftError(
            self.name,
            "DynaMed response mapping is unimplemented pending a signed "
            "contract and an observed payload",
            payload=payload[:500],
        )


__all__ = ["DynamedAdapter", "DynamedNotLicensedError", "DYNAMED_LICENSE_CODE"]
