"""
Per-source circuit breaker (REQ-12.7).

After ``failure_threshold`` consecutive failures a source is presumed down. The
breaker opens, and further calls to that adapter are skipped outright rather
than each paying a full timeout — with a 6 s timeout and three adapters, a dead
source otherwise costs the entire 4 s latency budget on every consult while
returning nothing.

States::

    closed  --failures >= threshold-->  open
    open    --cooldown elapsed-------->  half_open
    half_open --probe succeeds------->  closed
    half_open --probe fails---------->  open (cooldown restarts)

Only *consecutive* failures count. One flaky response between successes is
noise, not an outage, so a success resets the counter.

Like :class:`~agent.search.ratelimit.MemoryBucketStore` this uses a
``threading.Lock``: the critical sections are pure state arithmetic, and the
sync facade may drive the client from more than one event loop over its
lifetime.

Scope note: breaker state is process-local. In a multi-worker deployment each
worker learns independently that a source is down, so the effective failure
budget is ``threshold × workers``. That is acceptable — the breaker exists to
bound latency, and each worker bounds its own — but it is not the same
guarantee as the Redis-backed rate limiter, and the distinction is recorded in
the final report rather than left to be discovered.
"""
from __future__ import annotations

import threading
import time
from typing import Literal, Optional

from .config import CircuitBreakerConfig
from .errors import CircuitOpenError
from .observability import get_logger, kv

_log = get_logger("breaker")

BreakerState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    """Breaker for one source."""

    def __init__(
        self,
        source: str,
        config: CircuitBreakerConfig,
        clock: Optional[object] = None,
    ) -> None:
        self.source = source
        self._config = config
        # Injected clock keeps the cooldown test deterministic instead of
        # sleeping through it.
        self._now = clock or time.monotonic
        self._lock = threading.Lock()

        self._state: BreakerState = "closed"
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._half_open_calls = 0

    @property
    def state(self) -> BreakerState:
        with self._lock:
            return self._observe_state()

    def _observe_state(self) -> BreakerState:
        """Resolve a lapsed cooldown. Caller must hold the lock."""
        if self._state == "open":
            elapsed = self._now() - self._opened_at  # type: ignore[operator]
            if elapsed >= self._config.cooldown_seconds:
                self._state = "half_open"
                self._half_open_calls = 0
                _log.warning(
                    "circuit half-open, probing %s",
                    kv(source=self.source, cooldown_s=self._config.cooldown_seconds),
                )
        return self._state

    def allow(self) -> None:
        """Raise :class:`CircuitOpenError` when the call must not be attempted."""
        with self._lock:
            state = self._observe_state()
            if state == "closed":
                return
            if state == "half_open":
                if self._half_open_calls < self._config.half_open_max_calls:
                    self._half_open_calls += 1
                    return
                raise CircuitOpenError(
                    self.source, "circuit half-open; probe already in flight"
                )
            remaining = self._config.cooldown_seconds - (
                self._now() - self._opened_at  # type: ignore[operator]
            )
            raise CircuitOpenError(
                self.source,
                f"circuit open for another {max(0.0, remaining):.1f}s after "
                f"{self._consecutive_failures} consecutive failures",
            )

    def record_success(self) -> None:
        with self._lock:
            if self._state != "closed":
                _log.warning("circuit closed %s", kv(source=self.source))
            self._state = "closed"
            self._consecutive_failures = 0
            self._half_open_calls = 0

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._state == "half_open":
                self._state = "open"
                self._opened_at = self._now()  # type: ignore[assignment]
                _log.error(
                    "circuit re-opened; probe failed %s",
                    kv(source=self.source, failures=self._consecutive_failures),
                )
                return
            if self._consecutive_failures >= self._config.failure_threshold:
                if self._state != "open":
                    _log.error(
                        "circuit opened %s",
                        kv(
                            source=self.source,
                            failures=self._consecutive_failures,
                            cooldown_s=self._config.cooldown_seconds,
                        ),
                    )
                self._state = "open"
                self._opened_at = self._now()  # type: ignore[assignment]


class BreakerRegistry:
    """One breaker per source, created on demand."""

    def __init__(
        self, config: CircuitBreakerConfig, clock: Optional[object] = None
    ) -> None:
        self._config = config
        self._clock = clock
        self._lock = threading.Lock()
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, source: str) -> CircuitBreaker:
        with self._lock:
            breaker = self._breakers.get(source)
            if breaker is None:
                breaker = CircuitBreaker(source, self._config, self._clock)
                self._breakers[source] = breaker
            return breaker

    def snapshot(self) -> dict[str, str]:
        """Current state per source, for ``health()`` (REQ-01)."""
        with self._lock:
            breakers = dict(self._breakers)
        return {name: b.state for name, b in breakers.items()}


__all__ = ["CircuitBreaker", "BreakerRegistry", "BreakerState"]
