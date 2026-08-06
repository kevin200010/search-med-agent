"""
Token bucket, daily quota, backoff and circuit breaker (REQ-02, REQ-12).

Run:  python tests/search/test_ratelimit.py

The load-bearing test here is :func:`test_rate_holds_across_simulated_workers`.
REQ-02 asks for a concurrency test proving the configured rate holds across
simulated workers, and the point it proves is the one the requirement warns
about: a per-process limiter across N workers issues N times the intended rate.
The test runs the same scenario twice — once with each worker holding its own
:class:`MemoryBucketStore`, once with all workers sharing one — and asserts the
first over-issues while the second does not. A test that only exercised the
shared path would pass without demonstrating anything.
"""
from __future__ import annotations

import asyncio
import sys
import time

from harness import check, check_eq, check_raises, quiet_logs, run, run_suite  # noqa: E402

from agent.search.breaker import CircuitBreaker  # noqa: E402
from agent.search.config import (  # noqa: E402
    CircuitBreakerConfig,
    SearchConfig,
    SourceLimits,
)
from agent.search.errors import (  # noqa: E402
    CircuitOpenError,
    QuotaExhaustedError,
    RateLimitedError,
)
from agent.search.ratelimit import (  # noqa: E402
    MemoryBucketStore,
    RateLimiter,
    backoff_delay,
)

SOURCE = "test_source"


def _limits(rps: float = 5.0, burst: int = 1, quota=None) -> dict:
    return {
        SOURCE: SourceLimits(
            requests_per_second=rps,
            max_results_per_query=10,
            timeout_ms=1000,
            daily_quota=quota,
            burst_capacity=burst,
        )
    }


def test_burst_then_throttle() -> None:
    """A bucket permits its burst immediately, then meters."""
    store = MemoryBucketStore()
    limiter = RateLimiter(store, _limits(rps=10.0, burst=3))

    async def scenario():
        started = time.monotonic()
        for _ in range(3):
            await limiter.acquire(SOURCE)
        burst_elapsed = time.monotonic() - started
        await limiter.acquire(SOURCE)      # 4th must wait ~0.1s
        return burst_elapsed, time.monotonic() - started

    burst_elapsed, total = run(scenario())
    check(burst_elapsed < 0.05, f"burst of 3 should be immediate, took {burst_elapsed:.3f}s")
    check(total >= 0.08, f"4th token should have waited ~0.1s, total was {total:.3f}s")
    print(f"  burst=3 immediate ({burst_elapsed*1000:.0f}ms), 4th metered")


def test_rate_holds_across_simulated_workers() -> None:
    """REQ-02: the shared store holds the rate; a per-process one does not.

    The claim under test is about *rate*, not about how many calls eventually
    complete — both topologies issue every call given enough time. What differs
    is how fast: four workers each holding their own bucket collectively emit
    roughly four times the configured rate, which is exactly how a shared NCBI
    key gets throttled.
    """
    rate = 20.0
    workers = 4
    calls_per_worker = 5

    async def drive(shared: bool):
        shared_store = MemoryBucketStore() if shared else None

        async def worker():
            store = shared_store if shared else MemoryBucketStore()
            limiter = RateLimiter(store, _limits(rps=rate, burst=1))
            for _ in range(calls_per_worker):
                await limiter.acquire(SOURCE)

        started = time.monotonic()
        await asyncio.gather(*(worker() for _ in range(workers)))
        elapsed = time.monotonic() - started
        total = workers * calls_per_worker
        return total / max(elapsed, 1e-6), elapsed

    per_process_rate, pp_elapsed = run(drive(shared=False))
    shared_rate, sh_elapsed = run(drive(shared=True))

    check(
        per_process_rate > rate * 2,
        "a per-process limiter across workers should demonstrably over-issue; "
        f"measured {per_process_rate:.1f}/s against a configured {rate}/s",
    )
    check(
        shared_rate <= rate * 1.5,
        f"shared store issued {shared_rate:.1f}/s, above the configured "
        f"{rate}/s (allowing 50% headroom for burst and scheduling)",
    )
    print(
        f"  {workers} workers @ {rate}/s configured: per-process measured "
        f"{per_process_rate:.0f}/s ({pp_elapsed:.2f}s), shared measured "
        f"{shared_rate:.0f}/s ({sh_elapsed:.2f}s)"
    )


def test_deadline_refuses_rather_than_queues() -> None:
    """A token that cannot arrive in budget raises instead of blocking."""
    store = MemoryBucketStore()
    limiter = RateLimiter(store, _limits(rps=1.0, burst=1))

    async def scenario():
        await limiter.acquire(SOURCE)                     # consume the burst
        deadline = time.monotonic() + 0.05                # far too short
        await limiter.acquire(SOURCE, deadline=deadline)

    check_raises(RateLimitedError, lambda: run(scenario()),
                 "limiter should refuse when the wait exceeds the deadline")
    print("  wait exceeding the latency budget raises rather than queuing")


def test_daily_quota_exhaustion() -> None:
    store = MemoryBucketStore()
    limiter = RateLimiter(store, _limits(rps=100.0, burst=10, quota=3))

    async def scenario():
        for _ in range(3):
            await limiter.acquire(SOURCE)
        await limiter.acquire(SOURCE)

    check_raises(QuotaExhaustedError, lambda: run(scenario()),
                 "the 4th call should exhaust a quota of 3")
    print("  daily quota exhaustion raises QuotaExhaustedError")


def test_backoff_is_exponential_and_jittered() -> None:
    delays = [backoff_delay(a, 200, 2000, 0.25) for a in range(4)]
    check(delays[0] < delays[1] < delays[2], f"backoff should grow: {delays}")
    check(all(d <= 2.6 for d in delays), f"backoff should be capped: {delays}")

    samples = {round(backoff_delay(1, 200, 2000, 0.25), 6) for _ in range(50)}
    check(len(samples) > 5,
          "jitter should spread retries; identical delays re-collide on retry")
    print(f"  backoff grows and jitters ({len(samples)} distinct samples)")


def test_multi_worker_config_refuses_memory_backend() -> None:
    """REQ-02: >1 worker with a per-process limiter is a config error."""
    exc = check_raises(
        Exception,
        lambda: SearchConfig(worker_count=4, rate_limit_backend="memory"),
        "worker_count>1 with a memory limiter must not construct",
    )
    check("redis" in str(exc).lower(),
          f"the error should name the fix, got: {exc}")
    # The valid combination still constructs.
    SearchConfig(worker_count=4, rate_limit_backend="redis",
                 redis_url="redis://localhost:6379/0")
    print("  config refuses multi-worker + memory limiter, accepts redis")


# --------------------------------------------------------------------------- #
# Circuit breaker (REQ-12.7)
# --------------------------------------------------------------------------- #
class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def test_breaker_opens_after_threshold() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(
        SOURCE, CircuitBreakerConfig(failure_threshold=3, cooldown_seconds=30.0),
        clock=clock,
    )
    for _ in range(2):
        breaker.record_failure()
    breaker.allow()                       # still closed at 2 failures
    check_eq(breaker.state, "closed")

    breaker.record_failure()              # third trips it
    check_eq(breaker.state, "open")
    check_raises(CircuitOpenError, breaker.allow,
                 "an open breaker must skip the call, not attempt it")
    print("  breaker opens on consecutive failures at threshold")


def test_breaker_resets_on_success() -> None:
    """Only *consecutive* failures count; one flake is noise."""
    clock = FakeClock()
    breaker = CircuitBreaker(
        SOURCE, CircuitBreakerConfig(failure_threshold=3), clock=clock
    )
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    breaker.record_failure()
    check_eq(breaker.state, "closed", "a success should have reset the counter")
    print("  a success resets the consecutive-failure counter")


def test_breaker_half_open_probe_and_recovery() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(
        SOURCE,
        CircuitBreakerConfig(failure_threshold=2, cooldown_seconds=30.0,
                             half_open_max_calls=1),
        clock=clock,
    )
    breaker.record_failure()
    breaker.record_failure()
    check_eq(breaker.state, "open")

    clock.advance(31.0)
    check_eq(breaker.state, "half_open", "cooldown elapsed should half-open")

    breaker.allow()                        # the one permitted probe
    check_raises(CircuitOpenError, breaker.allow,
                 "a second concurrent probe must be refused")

    breaker.record_success()
    check_eq(breaker.state, "closed", "a successful probe should close it")

    # And a failed probe re-opens, restarting the cooldown.
    breaker.record_failure()
    breaker.record_failure()
    clock.advance(31.0)
    check_eq(breaker.state, "half_open")
    breaker.allow()
    breaker.record_failure()
    check_eq(breaker.state, "open", "a failed probe must re-open the breaker")
    print("  half-open probe closes on success, re-opens on failure")


TESTS = [
    test_burst_then_throttle,
    test_rate_holds_across_simulated_workers,
    test_deadline_refuses_rather_than_queues,
    test_daily_quota_exhaustion,
    test_backoff_is_exponential_and_jittered,
    test_multi_worker_config_refuses_memory_backend,
    test_breaker_opens_after_threshold,
    test_breaker_resets_on_success,
    test_breaker_half_open_probe_and_recovery,
]

if __name__ == "__main__":
    quiet_logs()
    print("rate limiting, quota, backoff, circuit breaker (REQ-02, REQ-12)")
    sys.exit(run_suite("test_ratelimit", TESTS))
