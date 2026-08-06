"""
The audit trail (REQ-09a) — the medico-legal record.

SEARCH_CLIENT_FINDINGS.md §5 records that this repository has no database, no
ORM, no migrations and no audit table of any kind: state lives in an in-process
``MemorySaver`` and in browser ``localStorage``. For a pipeline that terminates
in physician review that was the single largest gap, so this module introduces
the first durable store in the codebase.

**Backend choice.** ``sqlite3`` from the standard library. The findings record
no database dependency, no ORM and no migration tool, and adding SQLAlchemy +
Alembic to satisfy an audit requirement would be a far larger change than the
requirement warrants. SQLite is a real database with real transactions and a
real schema, it needs no service to run, and the DDL below is plain enough to
port to Postgres when Curie has one. :class:`AuditStore` is an interface, so
swapping the backend does not touch the client.

**Writes are synchronous.** REQ-09a is explicit: an audit log written on a
background task is not an audit log. Every row is committed before
:meth:`~agent.search.client.SearchClient.search` returns. The SQLite calls are
blocking, so they run through ``asyncio.to_thread`` — awaited, not
fire-and-forget, so the completion guarantee holds while the event loop stays
responsive.

Three tables, three questions:

* ``search_calls`` — what was asked, and did it degrade?
* ``search_queries`` — the exact string sent to each source, so a query can be
  replayed months later.
* ``search_evidence`` — what came back, how it scored, and critically
  ``used_in_output``: the difference between what was *retrieved* and what
  actually *informed the assessment*. That is the question an auditor asks.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import uuid
from abc import ABC, abstractmethod
from typing import Any, Optional

from .contracts import Evidence, IssuedQuery, SearchIntent, to_jsonable, utcnow
from .observability import get_logger, kv

_log = get_logger("audit")

SCHEMA_VERSION = 1

# Plain DDL, deliberately portable. `id` is a client-generated UUID rather than
# an autoincrement so a row can be referenced before the insert completes and
# so ids stay unique if this is ever sharded across workers.
_MIGRATIONS: tuple[tuple[int, str], ...] = (
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS search_calls (
            id                  TEXT PRIMARY KEY,
            session_id          TEXT NOT NULL,
            layer               TEXT NOT NULL,
            intent_json         TEXT NOT NULL,
            tiers_searched      TEXT NOT NULL,
            rounds_executed     INTEGER NOT NULL,
            degraded            INTEGER NOT NULL,
            degradation_reasons TEXT NOT NULL,
            total_latency_ms    INTEGER NOT NULL,
            created_at          TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS search_queries (
            id             TEXT PRIMARY KEY,
            search_call_id TEXT NOT NULL REFERENCES search_calls(id),
            source_name    TEXT NOT NULL,
            query_string   TEXT NOT NULL,
            http_status    INTEGER,
            result_count   INTEGER NOT NULL DEFAULT 0,
            latency_ms     INTEGER NOT NULL DEFAULT 0,
            rate_limited   INTEGER NOT NULL DEFAULT 0,
            retry_count    INTEGER NOT NULL DEFAULT 0,
            round_index    INTEGER NOT NULL DEFAULT 0,
            error          TEXT,
            created_at     TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS search_evidence (
            id                    TEXT PRIMARY KEY,
            search_call_id        TEXT NOT NULL REFERENCES search_calls(id),
            source_id             TEXT NOT NULL,
            source_name           TEXT NOT NULL,
            source_tier           INTEGER NOT NULL,
            source_version        TEXT,
            revision_date         TEXT,
            publication_date      TEXT,
            publication_type      TEXT,
            license_code          TEXT NOT NULL,
            credibility_score     REAL NOT NULL,
            score_components_json TEXT NOT NULL,
            url                   TEXT,
            used_in_output        INTEGER NOT NULL DEFAULT 0,
            created_at            TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS ix_calls_session
            ON search_calls(session_id);
        CREATE INDEX IF NOT EXISTS ix_queries_call
            ON search_queries(search_call_id);
        CREATE INDEX IF NOT EXISTS ix_evidence_call
            ON search_evidence(search_call_id);
        """,
    ),
)


class AuditStore(ABC):
    """Where the audit trail is written."""

    @abstractmethod
    async def record_call(
        self,
        search_call_id: str,
        session_id: str,
        layer: str,
        intent: SearchIntent,
        tiers_searched: list[int],
        rounds_executed: int,
        degraded: bool,
        degradation_reasons: list[str],
        total_latency_ms: int,
        queries: list[IssuedQuery],
        evidence: list[Evidence],
        used_source_ids: Optional[set] = None,
    ) -> None:
        """Persist one complete search, synchronously."""

    @abstractmethod
    async def mark_used_in_output(
        self, search_call_id: str, source_ids: list[str]
    ) -> int:
        """Flag which retrieved evidence actually informed the assessment."""

    async def health(self) -> bool:
        return True

    async def aclose(self) -> None:
        """Release resources."""


class SqliteAuditStore(AuditStore):
    """SQLite-backed audit store with an explicit migration ladder."""

    def __init__(self, path: str = "curie_search_audit.db") -> None:
        self.path = path
        # check_same_thread=False because asyncio.to_thread hands work to
        # arbitrary pool threads; the lock below provides the serialisation
        # SQLite would otherwise get from thread affinity.
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._migrate()

    # ------------------------------------------------------------------ #
    def _migrate(self) -> None:
        """Apply pending migrations. No Alembic; the ladder is explicit."""
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_version ("
                " version INTEGER NOT NULL, applied_at TEXT NOT NULL)"
            )
            row = self._conn.execute(
                "SELECT MAX(version) AS v FROM schema_version"
            ).fetchone()
            current = (row["v"] if row and row["v"] is not None else 0)

            for version, ddl in _MIGRATIONS:
                if version <= current:
                    continue
                self._conn.executescript(ddl)
                self._conn.execute(
                    "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                    (version, utcnow().isoformat()),
                )
                _log.info("audit schema migrated %s", kv(version=version))
            self._conn.commit()

    # ------------------------------------------------------------------ #
    def _write_call(self, **payload: Any) -> None:
        now = utcnow().isoformat()
        call_id = payload["search_call_id"]
        intent: SearchIntent = payload["intent"]
        queries: list[IssuedQuery] = payload["queries"]
        evidence: list[Evidence] = payload["evidence"]
        used: set = payload.get("used_source_ids") or set()

        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO search_calls (id, session_id, layer, intent_json,"
                    " tiers_searched, rounds_executed, degraded,"
                    " degradation_reasons, total_latency_ms, created_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        call_id,
                        payload["session_id"],
                        payload["layer"],
                        json.dumps(to_jsonable(intent), sort_keys=True),
                        json.dumps(payload["tiers_searched"]),
                        int(payload["rounds_executed"]),
                        1 if payload["degraded"] else 0,
                        json.dumps(payload["degradation_reasons"]),
                        int(payload["total_latency_ms"]),
                        now,
                    ),
                )

                self._conn.executemany(
                    "INSERT INTO search_queries (id, search_call_id, source_name,"
                    " query_string, http_status, result_count, latency_ms,"
                    " rate_limited, retry_count, round_index, error, created_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        (
                            uuid.uuid4().hex,
                            call_id,
                            q.source_name,
                            q.query_string,
                            q.http_status,
                            int(q.result_count),
                            int(q.latency_ms),
                            1 if q.rate_limited else 0,
                            int(q.retry_count),
                            int(q.round_index),
                            q.error,
                            now,
                        )
                        for q in queries
                    ],
                )

                self._conn.executemany(
                    "INSERT INTO search_evidence (id, search_call_id, source_id,"
                    " source_name, source_tier, source_version, revision_date,"
                    " publication_date, publication_type, license_code,"
                    " credibility_score, score_components_json, url,"
                    " used_in_output, created_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        (
                            uuid.uuid4().hex,
                            call_id,
                            e.source_id,
                            e.source_name,
                            int(e.source_tier),
                            e.source_version,
                            e.revision_date.isoformat() if e.revision_date else None,
                            (
                                e.publication_date.isoformat()
                                if e.publication_date
                                else None
                            ),
                            e.publication_type,
                            e.license_code,
                            float(e.credibility_score),
                            json.dumps(e.score_components, sort_keys=True),
                            e.url,
                            1 if e.source_id in used else 0,
                            now,
                        )
                        for e in evidence
                    ],
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    async def record_call(
        self,
        search_call_id: str,
        session_id: str,
        layer: str,
        intent: SearchIntent,
        tiers_searched: list[int],
        rounds_executed: int,
        degraded: bool,
        degradation_reasons: list[str],
        total_latency_ms: int,
        queries: list[IssuedQuery],
        evidence: list[Evidence],
        used_source_ids: Optional[set] = None,
    ) -> None:
        await asyncio.to_thread(
            self._write_call,
            search_call_id=search_call_id,
            session_id=session_id,
            layer=layer,
            intent=intent,
            tiers_searched=tiers_searched,
            rounds_executed=rounds_executed,
            degraded=degraded,
            degradation_reasons=degradation_reasons,
            total_latency_ms=total_latency_ms,
            queries=queries,
            evidence=evidence,
            used_source_ids=used_source_ids,
        )

    def _mark_used(self, search_call_id: str, source_ids: list[str]) -> int:
        if not source_ids:
            return 0
        placeholders = ",".join("?" for _ in source_ids)
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE search_evidence SET used_in_output = 1"
                f" WHERE search_call_id = ? AND source_id IN ({placeholders})",
                [search_call_id, *source_ids],
            )
            self._conn.commit()
            return cursor.rowcount

    async def mark_used_in_output(
        self, search_call_id: str, source_ids: list[str]
    ) -> int:
        return await asyncio.to_thread(self._mark_used, search_call_id, source_ids)

    # ------------------------------------------------------------------ #
    # Read side — for tests, replay, and physician-review tooling
    # ------------------------------------------------------------------ #
    def fetch_call(self, search_call_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM search_calls WHERE id = ?", (search_call_id,)
            ).fetchone()
        return dict(row) if row else None

    def fetch_queries(self, search_call_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM search_queries WHERE search_call_id = ?"
                " ORDER BY round_index, created_at",
                (search_call_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def fetch_evidence(self, search_call_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM search_evidence WHERE search_call_id = ?"
                " ORDER BY credibility_score DESC",
                (search_call_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    async def health(self) -> bool:
        def _probe() -> bool:
            with self._lock:
                self._conn.execute("SELECT 1").fetchone()
            return True

        try:
            return await asyncio.to_thread(_probe)
        except Exception as exc:  # noqa: BLE001 - health must not raise
            _log.error("audit store unhealthy %s", kv(error=str(exc)))
            return False

    async def aclose(self) -> None:
        with self._lock:
            self._conn.close()


class NullAuditStore(AuditStore):
    """Discards everything. **Never valid in production.**

    Exists so a unit test that is not exercising the audit trail need not stand
    up a database. :class:`~agent.search.client.SearchClient` logs a warning
    when it is constructed with one, because silently running a clinical
    pipeline with no medico-legal record is exactly the failure this store
    would otherwise hide.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def record_call(self, **kwargs: Any) -> None:  # type: ignore[override]
        self.calls.append(kwargs)

    async def mark_used_in_output(
        self, search_call_id: str, source_ids: list[str]
    ) -> int:
        return 0


__all__ = [
    "AuditStore",
    "SqliteAuditStore",
    "NullAuditStore",
    "SCHEMA_VERSION",
]
