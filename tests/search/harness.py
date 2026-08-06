"""
Shared test harness for the search client suite.

Follows the repository's existing test convention (SEARCH_CLIENT_FINDINGS.md
§7): plain Python scripts with a ``check()`` helper and a ``__main__`` block,
no pytest — pytest is not installed and is not a declared dependency, and the
five existing test files all run as ``python tests/<name>.py``. ``run_all.py``
adds the exit-code aggregation the findings noted was missing.

Cassettes are JSON fixtures replayed through
:class:`~agent.search.transport.CassetteTransport`, which is the recorded-file
form of the ``patch_get``/``FakeResp`` monkeypatch pattern already used by
``tests/test_parsing.py``. No test in this suite makes a live call.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import tempfile
import uuid

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

CASSETTE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cassettes")


class CheckFailure(AssertionError):
    """A test assertion failed."""


def check(condition: bool, message: str = "check failed") -> None:
    if not condition:
        raise CheckFailure(message)


def check_eq(actual, expected, message: str = "") -> None:
    if actual != expected:
        raise CheckFailure(
            f"{message or 'values differ'}: expected {expected!r}, got {actual!r}"
        )


def check_raises(exc_type, fn, message: str = ""):
    """Run ``fn`` and require it to raise ``exc_type``. Returns the exception."""
    try:
        fn()
    except exc_type as exc:
        return exc
    except Exception as exc:  # noqa: BLE001
        raise CheckFailure(
            f"{message or 'wrong exception'}: expected {exc_type.__name__}, "
            f"got {type(exc).__name__}: {exc}"
        ) from exc
    raise CheckFailure(f"{message or 'no exception'}: expected {exc_type.__name__}")


def run(coro):
    """Drive a coroutine to completion on a fresh event loop."""
    return asyncio.run(coro)


class CapturingHandler(logging.Handler):
    """Collects records so a test can assert on level and message."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def levels(self) -> list:
        return [r.levelname for r in self.records]

    def messages(self) -> list:
        return [r.getMessage() for r in self.records]

    def has(self, level: str, needle: str = "") -> bool:
        return any(
            r.levelname == level and (not needle or needle in r.getMessage())
            for r in self.records
        )


def capture_logs(logger_name: str = "curie.search"):
    """Context manager attaching a :class:`CapturingHandler` to a logger."""

    class _Ctx:
        def __enter__(self):
            self.logger = logging.getLogger(logger_name)
            self.handler = CapturingHandler()
            self.prior_level = self.logger.level
            self.prior_disabled = logging.root.manager.disable
            logging.disable(logging.NOTSET)
            self.logger.setLevel(logging.DEBUG)
            self.logger.addHandler(self.handler)
            return self.handler

        def __exit__(self, *exc):
            self.logger.removeHandler(self.handler)
            self.logger.setLevel(self.prior_level)
            logging.disable(self.prior_disabled)
            return False

    return _Ctx()


def temp_db_path() -> str:
    """A unique SQLite path under the system temp dir."""
    return os.path.join(
        tempfile.gettempdir(), f"curie_search_test_{uuid.uuid4().hex}.db"
    )


def quiet_logs() -> None:
    """Silence the package logger for tests not asserting on output."""
    logging.getLogger("curie.search").setLevel(logging.CRITICAL + 1)
    logging.getLogger("curie.search").propagate = False


def run_suite(name: str, tests: list) -> int:
    """Run a list of zero-arg test callables. Returns an exit code."""
    failures = []
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001 - reported below
            failures.append((test.__name__, exc))
            print(f"  FAIL {test.__name__}: {type(exc).__name__}: {exc}")
    if failures:
        print(f"\n{name}: {len(failures)} of {len(tests)} failed.")
        return 1
    print(f"\n{name}: all {len(tests)} passed.")
    return 0


__all__ = [
    "check",
    "check_eq",
    "check_raises",
    "run",
    "run_suite",
    "capture_logs",
    "CapturingHandler",
    "CheckFailure",
    "temp_db_path",
    "quiet_logs",
    "CASSETTE_DIR",
]
