"""
Token-bucket rate limiting and daily quotas (REQ-02).

REQ-02 asks for a token bucket rather than the sleep-based throttle the
existing code uses (SEARCH_CLIENT_FINDINGS.md §1 — ``_throttle()`` in both
``agent/ncbi.py`` and ``agent/drugs.py`` serialises every caller behind a
minimum interval). A bucket differs in two ways that matter: it permits a
configured burst, and concurrent callers contend for tokens instead of queuing
behind one global timestamp.

**Topology is the load-bearing decision.** A per-process bucket across N worker
processes issues N times the configured rate, which is how a shared NCBI key
gets throttled for every consult at once. :class:`RateLimiter` therefore takes
a *store*, and the store is what decides whether state is process-local or
shared:

* :class:`MemoryBucketStore` — single process only. Enforced in
  :class:`~agent.search.config.SearchConfig`, which refuses to construct with
  ``worker_count > 1`` unless the backend is Redis.
* :class:`RedisBucketStore` — refill and consume in one atomic Lua evaluation,
  so N workers share one bucket.

The store interface is deliberately tiny (two operations) so a test can supply
an in-process stand-in that is genuinely *shared* between simulated workers,
which is what makes the REQ-02 concurrency test meaningful rather than
decorative.

Locking note: :class:`MemoryBucketStore` uses ``threading.Lock``, not
``asyncio.Lock``. The critical section is pure arithmetic with no awaits, and a
``threading.Lock`` is loop-agnostic — the sync facade in
:mod:`agent.search.client` can run separate calls on different event loops, and
an ``asyncio.Lock`` constructed on one loop raises when awaited on another.
"""
from __future__ import annotations

import asyncio
import math
import random
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Optional

from .config import SourceLimits
from .errors import QuotaExhaustedError, RateLimitedError
from .observability import get_logger, kv

_log = get_logger("ratelimit")


def _utc_day_key(now_epoch: float) -> str:
    """Quota bucket identity: a fixed UTC calendar day (REQ-02)."""
    return datetime.fromtimestamp(now_epoch, tz=timezone.utc).strftime("%Y-%m-%d")


def _seconds_until_utc_midnight(now_epoch: float) -> float:
    moment = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
    tomorrow = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1.0, 86400.0 - (moment - tomorrow).total_seconds())


# --------------------------------------------------------------------------- #
# Store interface
# --------------------------------------------------------------------------- #
class BucketStore(ABC):
    """Where token-bucket and quota state lives."""

    @abstractmethod
    async def consume(
        self, key: str, rate: float, burst: int, now: float, tokens: float = 1.0
    ) -> float:
        """Atomically refill then try to take ``tokens``.

        Returns ``0.0`` when granted, otherwise the seconds to wait before a
        retry could succeed. Must never block for the wait itself — the caller
        owns the deadline.
        """

    @abstractmethod
    async def incr_quota(self, key: str, limit: int, now: float) -> bool:
        """Increment today's counter. ``False`` when the daily quota is spent."""


class MemoryBucketStore(BucketStore):
    """Process-local store. Correct only for a single-worker deployment."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, ts)
        self._quotas: dict[str, int] = {}                    # "key:day" -> count

    async def consume(
        self, key: str, rate: float, burst: int, now: float, tokens: float = 1.0
    ) -> float:
        with self._lock:
            available, last = self._buckets.get(key, (float(burst), now))
            elapsed = max(0.0, now - last)
            available = min(float(burst), available + elapsed * rate)
            if available >= tokens:
                self._buckets[key] = (available - tokens, now)
                return 0.0
            self._buckets[key] = (available, now)
            return (tokens - available) / rate

    async def incr_quota(self, key: str, limit: int, now: float) -> bool:
        day_key = f"{key}:{_utc_day_key(now)}"
        with self._lock:
            used = self._quotas.get(day_key, 0)
            if used >= limit:
                return False
            self._quotas[day_key] = used + 1
            return True

    def reset(self) -> None:
        """Test hook; not used in production paths."""
        with self._lock:
            self._buckets.clear()
            self._quotas.clear()


# Refill-and-consume in one round trip. Returning the wait rather than blocking
# keeps the deadline with the caller, where the latency budget lives.
_CONSUME_LUA = """
local key = KEYS[1]
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local want = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts = tonumber(data[2])
if tokens == nil then tokens = burst end
if ts == nil then ts = now end

local elapsed = now - ts
if elapsed < 0 then elapsed = 0 end
tokens = math.min(burst, tokens + elapsed * rate)

local wait = 0
if tokens >= want then
  tokens = tokens - want
else
  wait = (want - tokens) / rate
end

redis.call('HMSET', key, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', key, ttl)
return tostring(wait)
"""


class RedisBucketStore(BucketStore):
    """Shared store for multi-worker deployments.

    Takes an already-constructed async Redis client rather than a URL, so this
    module never imports ``redis`` and the dependency stays the caller's
    choice. The client needs ``eval``, ``incr``, ``expire`` and ``get``.
    """

    def __init__(self, redis_client: Any, namespace: str = "curie:search") -> None:
        self._redis = redis_client
        self._ns = namespace

    async def consume(
        self, key: str, rate: float, burst: int, now: float, tokens: float = 1.0
    ) -> float:
        ttl = int(max(60.0, (burst / rate) * 10))
        raw = await self._redis.eval(
            _CONSUME_LUA, 1, f"{self._ns}:bucket:{key}",
            str(rate), str(burst), str(now), str(tokens), str(ttl),
        )
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return float(raw)

    async def incr_quota(self, key: str, limit: int, now: float) -> bool:
        redis_key = f"{self._ns}:quota:{key}:{_utc_day_key(now)}"
        used = await self._redis.incr(redis_key)
        if int(used) == 1:
            await self._redis.expire(
                redis_key, int(_seconds_until_utc_midnight(now)) + 60
            )
        return int(used) <= limit


# --------------------------------------------------------------------------- #
# Limiter
# --------------------------------------------------------------------------- #
class RateLimiter:
    """Applies per-source limits before an adapter is allowed to call out."""

    def __init__(
        self, store: BucketStore, limits: dict[str, SourceLimits]
    ) -> None:
        self._store = store
        self._limits = limits

    async def acquire(
        self, source: str, deadline: Optional[float] = None, tokens: float = 1.0
    ) -> float:
        """Wait for a token. Returns seconds spent waiting.

        Args:
            source: canonical source name.
            deadline: ``time.monotonic()`` value past which waiting is
                pointless. Exceeding it raises :class:`RateLimitedError` rather
                than burning the remaining latency budget on a queue.

        Raises:
            QuotaExhaustedError: the daily quota for this source is spent.
            RateLimitedError: a token would not arrive before ``deadline``.
        """
        limits = self._limits[source]
        waited = 0.0

        if limits.daily_quota is not None:
            allowed = await self._store.incr_quota(
                source, limits.daily_quota, time.time()
            )
            if not allowed:
                _log.warning(
                    "daily quota exhausted %s",
                    kv(source=source, quota=limits.daily_quota),
                )
                raise QuotaExhaustedError(
                    source, f"daily quota of {limits.daily_quota} exhausted"
                )

        while True:
            wait = await self._store.consume(
                source,
                rate=limits.requests_per_second,
                burst=limits.burst_capacity,
                now=time.monotonic(),
                tokens=tokens,
            )
            if wait <= 0.0:
                return waited

            if deadline is not None and (time.monotonic() + wait) > deadline:
                _log.warning(
                    "rate limit wait exceeds latency budget %s",
                    kv(source=source, wait_ms=int(wait * 1000)),
                )
                raise RateLimitedError(
                    source,
                    f"token unavailable for {wait:.3f}s, past the latency budget",
                )

            await asyncio.sleep(wait)
            waited += wait


def backoff_delay(
    attempt: int,
    base_delay_ms: int,
    max_delay_ms: int,
    jitter_ratio: float,
    rng: Optional[random.Random] = None,
) -> float:
    """Exponential backoff with full-width jitter, in seconds (REQ-12.1).

    Jitter is not decoration: without it, N adapters that hit a 429 in the same
    millisecond retry in the same millisecond, and the second wave trips the
    limit exactly as the first did.
    """
    rand = rng or random
    exponential = min(max_delay_ms, base_delay_ms * (2 ** max(0, attempt)))
    jitter = exponential * jitter_ratio
    low = max(0.0, exponential - jitter)
    high = exponential + jitter
    return rand.uniform(low, high) / 1000.0


def expected_worst_case_ms(limits: SourceLimits) -> int:
    """Rough ceiling for one call to a source, used to decide whether another
    round can fit in the remaining budget (REQ-10)."""
    queue_ms = int(math.ceil(1000.0 / limits.requests_per_second))
    return limits.timeout_ms + queue_ms


__all__ = [
    "BucketStore",
    "MemoryBucketStore",
    "RedisBucketStore",
    "RateLimiter",
    "backoff_delay",
    "expected_worst_case_ms",
]
