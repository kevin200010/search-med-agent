"""
Translate the ReAct agent's LangGraph stream into the UI event vocabulary.

Both front ends (the CLI console and the web SSE stream) render the same event
shapes: ``tool_call``, ``tool_result``, and ``token``. The agent itself streams
LangGraph's native forms — message chunks from the model, tool calls on AI
messages, ToolMessages from the tool node. This module is the one place that
mapping lives, so the CLI and the server cannot drift apart.

Two stream modes are combined:

* ``messages`` — model output token by token, for live answer streaming;
* ``updates``  — per-node state updates, which is where complete tool calls
  and tool results appear.

If the model produced no streamed tokens (a non-streaming provider), the final
answer from the last update is emitted as a single ``token`` event instead, so
the UIs always receive the answer exactly once.
"""
from __future__ import annotations

import time
from typing import Any, Iterator

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from .cli_ui import summarize_tool_result, text_of
from .tools import TOOL_LABELS, TOOL_TIERS, parse_result_blocks


def stream_events(agent: Any, payload: dict, config: dict) -> Iterator[dict]:
    """Run one turn and yield UI events. Synchronous, like the tools it wraps."""
    pending: dict[str, float] = {}   # tool_call_id -> start time
    streamed_tokens = False
    final_text = ""

    for mode, data in agent.stream(
        payload, config=config, stream_mode=["updates", "messages"]
    ):
        if mode == "messages":
            chunk, _meta = data
            if isinstance(chunk, AIMessageChunk):
                text = text_of(chunk.content)
                if text:
                    streamed_tokens = True
                    yield {"type": "token", "text": text}
            continue

        for update in (data or {}).values():
            if not isinstance(update, dict):
                continue
            for message in update.get("messages") or []:
                if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
                    for call in message.tool_calls:
                        name = call.get("name", "")
                        pending[call.get("id", "")] = time.monotonic()
                        yield {
                            "type": "tool_call",
                            "id": call.get("id", ""),
                            "name": name,
                            "label": TOOL_LABELS.get(name, name),
                            "tier": TOOL_TIERS.get(name),
                            "args": call.get("args") or {},
                        }
                elif isinstance(message, ToolMessage):
                    content = text_of(message.content) or str(message.content or "")
                    summary, ok = summarize_tool_result(content)
                    started = pending.pop(message.tool_call_id, None)
                    yield {
                        "type": "tool_result",
                        "id": message.tool_call_id,
                        "name": message.name or "",
                        "label": TOOL_LABELS.get(message.name or "", message.name or ""),
                        "summary": summary,
                        "ok": ok,
                        "elapsed": (
                            round(time.monotonic() - started, 2)
                            if started is not None else None
                        ),
                        # Structured records for the web UI's source cards and
                        # citation chips, recovered from the shared wire format.
                        "results": parse_result_blocks(content),
                        "raw": content,
                    }
                elif isinstance(message, AIMessage):
                    # The finished answer. Remembered, not emitted: the token
                    # stream above already carried it when streaming works.
                    text = text_of(message.content)
                    if text:
                        final_text = text

    if not streamed_tokens and final_text:
        yield {"type": "token", "text": final_text}
