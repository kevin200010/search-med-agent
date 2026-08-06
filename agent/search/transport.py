"""
HTTP transport for the search adapters.

SEARCH_CLIENT_FINDINGS.md §1 records that this repository has no shared HTTP
client — ``agent/ncbi.py`` and ``agent/drugs.py`` each carry their own private
``_get`` helper with duplicated throttle state and no retry. This module is the
single choke point the findings said was missing, and it is deliberately an
interface rather than a concrete client:

* :class:`RequestsThreadTransport` — the default. Uses ``requests``, which is
  already the repository's declared HTTP dependency (§1), driven through
  ``asyncio.to_thread`` so that :func:`asyncio.gather` over several adapters
  gets real I/O parallelism (REQ-10) without adding a dependency and without
  requiring an event-loop-bound client object. That last property matters: the
  sync facade in :mod:`agent.search.client` may run separate calls on separate
  event loops, and a persistent ``httpx.AsyncClient`` bound to a dead loop is a
  runtime error waiting to happen.
* :class:`CassetteTransport` — replays recorded JSON fixtures. This is how the
  adapter tests run with no live calls in CI, following the monkeypatch-a-choke-
  point pattern already used by ``tests/test_parsing.py`` (§7), but recorded to
  files rather than inlined as string constants.

Timeouts are enforced twice on purpose. ``requests`` gets a real socket timeout
so the worker thread actually dies, and the coroutine is additionally wrapped in
``asyncio.wait_for`` so a wedged thread cannot outlive the latency budget.
Cancelling an ``asyncio.to_thread`` call does not kill the underlying blocking
read; only the socket timeout does.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlencode

from .errors import TransportError
from .observability import get_logger, kv

_log = get_logger("transport")

# Python 3.9 has asyncio.to_thread; asyncio.timeout is 3.11+, so every timeout
# in this package goes through wait_for.
DEFAULT_CONNECT_TIMEOUT_S = 3.0


@dataclass
class HttpResponse:
    """Everything an adapter is allowed to see about a response."""

    status: int
    text: str
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self) -> Any:
        try:
            return json.loads(self.text)
        except ValueError as exc:
            raise ValueError(f"response from {self.url} is not JSON: {exc}") from exc


class Transport:
    """Async HTTP GET. The only outbound primitive adapters may use."""

    async def get(
        self,
        url: str,
        params: Optional[dict] = None,
        timeout_ms: int = 6000,
        headers: Optional[dict] = None,
    ) -> HttpResponse:
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release any pooled resources."""


def canonical_query(url: str, params: Optional[dict]) -> str:
    """The exact outbound query string, recorded verbatim for audit (REQ-09a).

    ``search_queries.query_string`` has to be replayable months later, so this
    renders the fully-resolved URL rather than a summary. Credentials are the
    one thing stripped — an audit row is not a place to persist an API key.
    """
    scrubbed = {
        k: v
        for k, v in (params or {}).items()
        if k.lower() not in ("api_key", "apikey", "token", "access_token", "key")
    }
    if not scrubbed:
        return url
    return f"{url}?{urlencode(sorted(scrubbed.items()), doseq=True)}"


class RequestsThreadTransport(Transport):
    """``requests`` on a worker thread. The default transport."""

    def __init__(self, user_agent: str = "curie-search-client") -> None:
        import requests  # noqa: PLC0415 - deferred so import stays cheap

        self._requests = requests
        self._local = threading.local()
        self._user_agent = user_agent

    def _session(self):
        # One Session per worker thread. Sessions are not documented as
        # thread-safe, and sharing one across to_thread workers is exactly the
        # kind of intermittent bug that never reproduces locally.
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._requests.Session()
            session.headers.update({"User-Agent": self._user_agent})
            self._local.session = session
        return session

    def _blocking_get(
        self, url: str, params: Optional[dict], timeout_s: float, headers: Optional[dict]
    ) -> HttpResponse:
        response = self._session().get(
            url,
            params=params or {},
            timeout=(min(DEFAULT_CONNECT_TIMEOUT_S, timeout_s), timeout_s),
            headers=headers or {},
        )
        return HttpResponse(
            status=response.status_code,
            text=response.text,
            url=str(response.url),
            headers={k.lower(): v for k, v in response.headers.items()},
        )

    async def get(
        self,
        url: str,
        params: Optional[dict] = None,
        timeout_ms: int = 6000,
        headers: Optional[dict] = None,
    ) -> HttpResponse:
        timeout_s = max(0.05, timeout_ms / 1000.0)
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    self._blocking_get, url, params, timeout_s, headers
                ),
                # Slack over the socket timeout so the socket wins the race and
                # the thread exits, rather than being abandoned.
                timeout=timeout_s + 0.5,
            )
        except asyncio.TimeoutError as exc:
            raise TransportError(
                url, f"timed out after {timeout_ms}ms"
            ) from exc
        except self._requests.RequestException as exc:
            raise TransportError(url, f"request failed: {exc}") from exc


class CassetteTransport(Transport):
    """Replays recorded responses. No network, ever.

    Cassettes are JSON files mapping a canonical request key to a response::

        {"https://host/path?a=1": {"status": 200, "text": "..."}}

    ``record_missing`` makes an unmatched request a loud failure rather than a
    silent empty response — a test that passes because it matched nothing is
    worse than one that fails.
    """

    def __init__(
        self, cassette: Optional[dict] = None, path: Optional[str] = None
    ) -> None:
        self._entries: dict[str, dict] = dict(cassette or {})
        if path:
            self.load(path)
        self.requests_made: list[str] = []

    def load(self, path: str) -> "CassetteTransport":
        with open(path, "r", encoding="utf-8") as handle:
            self._entries.update(json.load(handle))
        return self

    def load_dir(self, directory: str) -> "CassetteTransport":
        for name in sorted(os.listdir(directory)):
            if name.endswith(".json"):
                self.load(os.path.join(directory, name))
        return self

    def add(self, key: str, status: int = 200, text: str = "") -> "CassetteTransport":
        self._entries[key] = {"status": status, "text": text}
        return self

    async def get(
        self,
        url: str,
        params: Optional[dict] = None,
        timeout_ms: int = 6000,
        headers: Optional[dict] = None,
    ) -> HttpResponse:
        key = canonical_query(url, params)
        self.requests_made.append(key)
        entry = self._entries.get(key)
        if entry is None:
            # Fall back to a path-only match so a cassette need not pin every
            # incidental parameter (tool name, email, retmode).
            for candidate_key, candidate in self._entries.items():
                if candidate_key.split("?")[0] == url.split("?")[0]:
                    matched = candidate.get("match")
                    if matched and matched not in key:
                        continue
                    entry = candidate
                    break
        if entry is None:
            raise TransportError(url, f"no cassette entry for {key}")

        if entry.get("raise"):
            raise TransportError(url, str(entry["raise"]))

        delay_ms = entry.get("delay_ms")
        if delay_ms:
            await asyncio.sleep(float(delay_ms) / 1000.0)

        return HttpResponse(
            status=int(entry.get("status", 200)),
            text=str(entry.get("text", "")),
            url=key,
            headers=dict(entry.get("headers") or {}),
        )


class SequenceTransport(Transport):
    """Returns queued responses in order; used to script failure modes.

    Each queued item is an :class:`HttpResponse` or an exception instance to
    raise. Exhausting the queue repeats the final item, so a test can assert
    "every retry sees a 429" without enumerating attempts.
    """

    def __init__(self, items: list) -> None:
        self._items = list(items)
        self.calls = 0

    async def get(
        self,
        url: str,
        params: Optional[dict] = None,
        timeout_ms: int = 6000,
        headers: Optional[dict] = None,
    ) -> HttpResponse:
        self.calls += 1
        if not self._items:
            raise TransportError(url, "SequenceTransport exhausted")
        item = self._items.pop(0) if len(self._items) > 1 else self._items[0]
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item()
        return item


__all__ = [
    "HttpResponse",
    "Transport",
    "RequestsThreadTransport",
    "CassetteTransport",
    "SequenceTransport",
    "canonical_query",
]
