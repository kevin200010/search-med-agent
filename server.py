"""
Web backend for the PubMed FAQ agent — a ChatGPT-style chat over the same graph.

Run:  python server.py            (then open http://127.0.0.1:8000)
      uvicorn server:app --reload

The browser POSTs to ``/api/chat`` and gets back a Server-Sent Events stream of
exactly the things the CLI prints: tool calls, tool results, answer tokens, and
a done/error terminator. One event type per line of JSON, so the frontend can
render the agent's work while it happens instead of after it finishes.

Conversation memory lives in a process-wide LangGraph checkpointer keyed by
``thread_id``. The browser also keeps its own transcript, so if this process
restarts the client replays its history once (see ``history`` below) and the
conversation continues instead of silently losing context.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from typing import Any, AsyncIterator

from dotenv import load_dotenv

load_dotenv()  # OPENAI_API_KEY etc. before the graph is imported

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from agent.graph import build_agent  # noqa: E402
from agent.streaming import stream_events  # noqa: E402
from agent.tools import TOOL_LABELS  # noqa: E402

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_TOOL_PREVIEW = 4000  # chars of raw tool output sent to the browser

app = FastAPI(title="PubMed FAQ Agent")

_checkpointer = MemorySaver()
_agent: Any = None
_startup_error: str | None = None


def get_agent() -> Any:
    """Build the graph once, lazily, so a missing API key is a clean 503."""
    global _agent, _startup_error
    if _agent is None and _startup_error is None:
        try:
            _agent = build_agent(checkpointer=_checkpointer)
        except RuntimeError as exc:
            _startup_error = str(exc)
    return _agent


# --------------------------------------------------------------------------- #
# Wire format
# --------------------------------------------------------------------------- #
class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    thread_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    # Replayed by the client when this server has never seen the thread — e.g.
    # after a restart — so the model regains the earlier context.
    history: list[Turn] = Field(default_factory=list)


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _thread_is_empty(agent: Any, config: dict) -> bool:
    try:
        state = agent.get_state(config)
    except Exception:
        return True
    return not (state.values or {}).get("messages")


def _seed(history: list[Turn]) -> list[Any]:
    """Convert a replayed client transcript into graph messages."""
    seeded: list[Any] = []
    for turn in history[-20:]:  # bound the replay
        if not turn.content.strip():
            continue
        if turn.role == "user":
            seeded.append(HumanMessage(content=turn.content))
        elif turn.role == "assistant":
            seeded.append(AIMessage(content=turn.content))
    return seeded


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #
_DONE = object()


async def _agent_events(agent, payload: dict, config: dict) -> AsyncIterator[Any]:
    """Yield the agent's UI events from an async context.

    The tools do blocking HTTP against the source APIs, so the sync stream is
    run on a worker thread and bridged into the event loop through a queue —
    one proven execution path for both front ends.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def produce() -> None:
        try:
            for event in stream_events(agent, payload, config):
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:  # noqa: BLE001 - surfaced to the client below
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, _DONE)

    threading.Thread(target=produce, name="agent-turn", daemon=True).start()
    while True:
        item = await queue.get()
        if item is _DONE:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


async def stream_turn(req: ChatRequest) -> AsyncIterator[str]:
    agent = get_agent()
    if agent is None:
        yield sse({"type": "error", "message": _startup_error or "agent unavailable"})
        return

    config = {"configurable": {"thread_id": req.thread_id}}
    messages: list[Any] = []
    if req.history and _thread_is_empty(agent, config):
        messages.extend(_seed(req.history))
    messages.append(HumanMessage(content=req.message))

    started = time.monotonic()
    tool_calls = 0

    yield sse({"type": "start", "thread_id": req.thread_id})
    try:
        async for event in _agent_events(agent, {"messages": messages}, config):
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "tool_call":
                tool_calls += 1
            if kind == "tool_result":
                event = {**event, "raw": (event.get("raw") or "")[:MAX_TOOL_PREVIEW]}
            yield sse(event)

        yield sse(
            {
                "type": "done",
                "elapsed": round(time.monotonic() - started, 2),
                "tool_calls": tool_calls,
            }
        )
    except asyncio.CancelledError:  # the browser hit Stop / navigated away
        raise
    except Exception as exc:
        yield sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        stream_turn(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",  # don't let a proxy swallow the stream
            "Connection": "keep-alive",
        },
    )


@app.get("/api/health")
async def health() -> dict:
    agent = get_agent()
    return {
        "ok": agent is not None,
        "error": _startup_error,
        "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
        "tools": list(TOOL_LABELS.values()),
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def main() -> int:
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"PubMed FAQ Agent — open http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
