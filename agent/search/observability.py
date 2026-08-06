"""
Application logging for the search client (REQ-09c).

SEARCH_CLIENT_FINDINGS.md §5 records that this repository contains no logging
whatsoever — zero ``import logging`` across every file. This module is
therefore the first logger in the codebase, which means two things:

* There is no house style to conform to, so this one is defined here: stdlib
  ``logging``, one namespaced logger tree under ``curie.search``, structured
  key=value tails on the message so the lines stay greppable without pulling in
  ``structlog``.
* Importing this module must not change logging behaviour for anything else.
  :func:`configure_logging` is opt-in and touches only the ``curie.search``
  logger, never the root. A library that reconfigures root logging on import is
  a menace to the application that embeds it.

The level policy is fixed by REQ-09c:

===========  ==============================================================
 INFO         search initiated / completed, cache hit
 WARNING      escalation predicate fired, rate limited, timeout, round two
 ERROR        adapter exception, auth failure, schema validation failure
 CRITICAL     raw patient text detected in a SearchIntent
===========  ==============================================================

Retrieved content is never logged at INFO. It is gigabytes at volume, and for
Tier 2 sources it is licensed text that must not be copied into a log store
(the access terms in :mod:`agent.registry` apply to logs too).
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

ROOT_LOGGER_NAME = "curie.search"

# Content fields that must never be written to the application log, at any
# level. Enforced by _kv() rather than by reviewer discipline.
_FORBIDDEN_KEYS = frozenset({"content", "abstract", "body", "full_text", "raw"})

# A log line is a summary, not a payload. Anything longer is truncated.
_MAX_VALUE_CHARS = 200


# The standard library pattern for a package that logs: attach a NullHandler
# to the package root so that an application which never calls
# configure_logging() gets silence, rather than logging's lastResort handler
# dumping WARNING-and-above to stderr. Callers opt in to output explicitly.
logging.getLogger(ROOT_LOGGER_NAME).addHandler(logging.NullHandler())


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a namespaced logger under ``curie.search``."""
    if not name:
        return logging.getLogger(ROOT_LOGGER_NAME)
    if name.startswith(ROOT_LOGGER_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def configure_logging(
    level: Optional[str] = None, stream: Any = None, force: bool = False
) -> logging.Logger:
    """Attach a handler to the ``curie.search`` logger only.

    Opt-in. Never called at import time, never touches the root logger.

    Args:
        level: level name; defaults to ``$CURIE_SEARCH_LOG_LEVEL`` or INFO.
        stream: destination stream; defaults to stderr.
        force: replace existing handlers instead of leaving them alone.
    """
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    resolved = (level or os.getenv("CURIE_SEARCH_LOG_LEVEL") or "INFO").upper()
    logger.setLevel(getattr(logging, resolved, logging.INFO))

    if logger.handlers and not force:
        return logger
    if force:
        for existing in list(logger.handlers):
            logger.removeHandler(existing)

    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-8s %(name)s %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    logger.addHandler(handler)
    # This logger owns its output; don't also bubble to whatever root does.
    logger.propagate = False
    return logger


def _clip(value: Any) -> str:
    text = str(value)
    if len(text) > _MAX_VALUE_CHARS:
        return text[: _MAX_VALUE_CHARS - 1] + "…"
    return text


def kv(**fields: Any) -> str:
    """Render structured fields as a greppable ``key=value`` tail.

    Drops the content-bearing keys outright rather than trusting the caller —
    the rule is easier to enforce here than to remember at ninety call sites.
    """
    parts = []
    for key, value in fields.items():
        if key in _FORBIDDEN_KEYS:
            continue
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            value = ",".join(str(v) for v in value) or "-"
        if isinstance(value, bool):
            value = "true" if value else "false"
        parts.append(f"{key}={_clip(value)}")
    return " ".join(parts)


__all__ = ["ROOT_LOGGER_NAME", "get_logger", "configure_logging", "kv"]
