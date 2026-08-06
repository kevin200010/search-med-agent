"""
OAuth token management for licensed sources (REQ-10, REQ-12.2).

The rule REQ-10 states: refresh proactively at 80% of token TTL. Reactive
refresh on 401 doubles latency at every expiry boundary — the request goes out,
comes back unauthorised, a token call is made, and the request is replayed, all
inside a 4-second budget that was sized for one round trip.

:class:`TokenManager` also collapses concurrent refreshes. Under load, N
in-flight requests all observing an expired token would otherwise fire N token
requests, which is both wasteful and a good way to get rate-limited by the
identity provider. A single-flight lock means the first caller refreshes and
the rest await that same result.

No source in this repository currently uses OAuth — SEARCH_CLIENT_FINDINGS.md
§6 records that all four wired APIs are keyless, so there is no existing
authenticated-client pattern to follow. This module is that pattern, written
against an injected token-fetch callable so it can be exercised without a
signed DynaMed contract.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from .config import AuthConfig
from .errors import AuthError
from .observability import get_logger, kv

_log = get_logger("auth")


@dataclass
class Token:
    """An access token and when it stops being usable."""

    value: str
    expires_at: float          # monotonic seconds
    issued_at: float
    token_type: str = "Bearer"

    @property
    def ttl_seconds(self) -> float:
        return max(0.0, self.expires_at - self.issued_at)

    def header(self) -> dict:
        return {"Authorization": f"{self.token_type} {self.value}"}


# Given a source name, return (access_token, expires_in_seconds).
TokenFetcher = Callable[[], Awaitable[tuple]]


class TokenManager:
    """Caches a token and refreshes it before it expires."""

    def __init__(
        self,
        source: str,
        fetcher: TokenFetcher,
        config: Optional[AuthConfig] = None,
        clock: Optional[Any] = None,
    ) -> None:
        self.source = source
        self._fetch = fetcher
        self._config = config or AuthConfig()
        self._now = clock or time.monotonic
        self._token: Optional[Token] = None
        self._lock: Optional[asyncio.Lock] = None
        self.refresh_count = 0

    def _get_lock(self) -> asyncio.Lock:
        # Created lazily inside a coroutine so it binds to the running loop.
        # The sync facade can drive separate calls on separate loops, and a
        # lock created at __init__ would belong to whichever loop happened to
        # exist then — or to none at all.
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def _needs_refresh(self, token: Optional[Token]) -> bool:
        if token is None:
            return True
        ttl = token.ttl_seconds
        if ttl <= 0:
            return True
        # Refresh once 80% of the lifetime has elapsed.
        refresh_at = token.issued_at + (ttl * self._config.refresh_at_ttl_fraction)
        if self._now() >= refresh_at:
            return True
        # Never hand out a token about to expire mid-flight.
        return (token.expires_at - self._now()) < self._config.min_ttl_seconds

    async def get_token(self) -> Token:
        """Return a valid token, refreshing proactively if due."""
        token = self._token
        if not self._needs_refresh(token):
            return token  # type: ignore[return-value]

        async with self._get_lock():
            # Re-check: another caller may have refreshed while we waited.
            if not self._needs_refresh(self._token):
                return self._token  # type: ignore[return-value]

            try:
                value, expires_in = await self._fetch()
            except Exception as exc:  # noqa: BLE001
                _log.error(
                    "token refresh failed %s",
                    kv(source=self.source, error=str(exc)),
                )
                raise AuthError(
                    self.source, f"token refresh failed: {exc}"
                ) from exc

            if not value:
                raise AuthError(self.source, "token endpoint returned no token")

            issued = self._now()
            self._token = Token(
                value=str(value),
                issued_at=issued,
                expires_at=issued + float(expires_in),
            )
            self.refresh_count += 1
            _log.info(
                "access token refreshed %s",
                kv(
                    source=self.source,
                    ttl_s=float(expires_in),
                    refreshes=self.refresh_count,
                ),
            )
            return self._token

    def invalidate(self) -> None:
        """Drop the cached token — used after an unexpected 401."""
        self._token = None


__all__ = ["Token", "TokenManager", "TokenFetcher"]
