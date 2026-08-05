"""
Offline tests for the web layer — no network, no OpenAI key.

Run:  python tests/test_web.py

Covers the SSE contract (`/api/chat` event sequence), the stream translator
that turns LangGraph messages into UI events, the result-block parser the
source cards depend on, and thread reseeding after a server restart. The agent
is replaced with a fake that yields the same stream shapes LangGraph does.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage  # noqa: E402

import server  # noqa: E402
from agent.streaming import stream_events  # noqa: E402
from agent.tools import parse_result_blocks  # noqa: E402

RESULT_TEXT = (
    "### Result 1\n"
    "**Community-Acquired Pneumonia**\n"
    "Jain S, Self WH · StatPearls · 2024\n\n"
    "CAP is an acute infection of the pulmonary parenchyma.\n"
    "https://www.ncbi.nlm.nih.gov/books/NBK430749/"
    "\n\n---\n\n"
    "### Result 2\n"
    "**Antibiotic therapy for CAP**\n"
    "Lee RA · Ann Intern Med · 2021\n\n"
    "Amoxicillin remains first line for healthy outpatients.\n"
    "https://pubmed.ncbi.nlm.nih.gov/33227213/"
)

ANSWER = "For healthy outpatients, **amoxicillin** is first line.\n\nSources\n- see above\n"


class FakeAgent:
    """Mimics the ReAct agent's stream(stream_mode=["updates", "messages"]).

    Tool calls and tool results arrive as complete messages in ``updates``
    node payloads; the answer arrives token by token in ``messages``. The
    finished answer also appears once more as a plain AIMessage update, which
    the translator must remember but not re-emit.

    It is deliberately synchronous: the real tools block on HTTP, so the
    server runs the stream on a worker thread and bridges the events into the
    event loop.
    """

    def __init__(self, with_tools: bool = True) -> None:
        self.with_tools = with_tools
        self.seen_inputs: list = []
        self.state_messages: list = []

    def get_state(self, config):
        class S:
            values = {"messages": []}

        S.values = {"messages": self.state_messages}
        return S()

    def stream(self, inputs, config=None, stream_mode=None):
        self.seen_inputs.append(inputs["messages"])
        if self.with_tools:
            call = {"name": "search_statpearls", "args": {"query": "CAP treatment"}, "id": "call-0"}
            yield ("updates", {"agent": {"messages": [AIMessage(content="", tool_calls=[call])]}})
            yield ("updates", {"tools": {"messages": [
                ToolMessage(content=RESULT_TEXT, name="search_statpearls", tool_call_id="call-0")
            ]}})
        body = ANSWER if self.with_tools else "Which population — adults or children?"
        half = len(body) // 2
        for piece in (body[:half], body[half:]):
            yield ("messages", (AIMessageChunk(content=piece), {}))
        yield ("updates", {"agent": {"messages": [AIMessage(content=body)]}})


class NonStreamingAgent(FakeAgent):
    """A provider that emits no token chunks — only the final message update."""

    def stream(self, inputs, config=None, stream_mode=None):
        self.seen_inputs.append(inputs["messages"])
        yield ("updates", {"agent": {"messages": [AIMessage(content=ANSWER)]}})


def collect(fake: FakeAgent, message: str = "hi", **kwargs) -> list[dict]:
    """Drive stream_turn to completion and return the decoded SSE events."""
    import asyncio

    server._agent = fake
    server._startup_error = None
    req = server.ChatRequest(message=message, thread_id="t-test", **kwargs)

    async def run() -> list[dict]:
        events = []
        async for frame in server.stream_turn(req):
            assert frame.startswith("data: ") and frame.endswith("\n\n"), frame
            events.append(json.loads(frame[6:].strip()))
        return events

    return asyncio.get_event_loop().run_until_complete(run())


def test_parse_result_blocks() -> None:
    records = parse_result_blocks(RESULT_TEXT)
    assert len(records) == 2, records
    assert records[0]["title"] == "Community-Acquired Pneumonia"
    assert records[0]["url"] == "https://www.ncbi.nlm.nih.gov/books/NBK430749/"
    assert "acute infection" in records[0]["snippet"]
    assert "StatPearls" in records[0]["meta"]
    assert parse_result_blocks("No PubMed results found for: 'zzz'") == []
    print("result blocks parsed into source cards OK")


def test_event_sequence() -> None:
    events = collect(FakeAgent())
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start", kinds
    assert kinds[-1] == "done", kinds
    assert kinds.count("tool_call") == 1 and kinds.count("tool_result") == 1
    assert kinds.index("tool_call") < kinds.index("tool_result") < kinds.index("token")
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert text == ANSWER, "streamed tokens did not reassemble into the answer"
    done = events[-1]
    assert done["tool_calls"] == 1 and isinstance(done["elapsed"], float)
    print("SSE event order and token reassembly OK")


def test_tool_result_payload() -> None:
    result = next(e for e in collect(FakeAgent()) if e["type"] == "tool_result")
    assert result["label"] == "StatPearls", result["label"]
    assert result["ok"] is True
    assert result["summary"].startswith("2 results")
    assert len(result["results"]) == 2
    assert result["results"][1]["url"].startswith("https://pubmed")
    assert result["raw"].startswith("### Result 1")
    print("tool_result carries labels, summary and parsed sources OK")


def test_nonstreaming_model_still_delivers_answer() -> None:
    """With no token chunks, the final message is emitted as one token event."""
    events = list(stream_events(NonStreamingAgent(), {"messages": []}, {}))
    tokens = [e for e in events if e["type"] == "token"]
    assert len(tokens) == 1 and tokens[0]["text"] == ANSWER, events
    print("non-streaming fallback emits the answer exactly once OK")


def test_clarifying_turn_has_no_tools() -> None:
    events = collect(FakeAgent(with_tools=False))
    assert not [e for e in events if e["type"] == "tool_call"]
    assert events[-1]["tool_calls"] == 0, "clarifying turn reported tool calls"
    print("clarifying turn reports zero tool calls OK")


def test_history_replay_seeds_empty_thread() -> None:
    fake = FakeAgent()
    history = [
        {"role": "user", "content": "what is CAP?"},
        {"role": "assistant", "content": "An acute lung infection."},
    ]
    collect(fake, message="and the treatment?", history=history)
    sent = fake.seen_inputs[-1]
    assert len(sent) == 3, f"expected replayed history + new turn, got {len(sent)}"
    assert sent[0].content == "what is CAP?"
    assert sent[-1].content == "and the treatment?"
    print("history replay seeds a thread the server has not seen OK")


def test_history_ignored_when_thread_known() -> None:
    fake = FakeAgent()
    fake.state_messages = [AIMessage(content="earlier turn")]  # server already has it
    collect(fake, message="follow-up", history=[{"role": "user", "content": "old"}])
    sent = fake.seen_inputs[-1]
    assert len(sent) == 1, "history was replayed into a thread that already had state"
    print("history not replayed when the thread already has memory OK")


def test_error_is_reported_as_event() -> None:
    class Boom(FakeAgent):
        def stream(self, inputs, config=None, stream_mode=None):
            yield ("messages", (AIMessageChunk(content="working"), {}))
            raise RuntimeError("openai exploded")

    events = collect(Boom())
    assert events[-1]["type"] == "error"
    assert "openai exploded" in events[-1]["message"]
    print("runtime errors surface as an error event OK")


if __name__ == "__main__":
    test_parse_result_blocks()
    test_event_sequence()
    test_tool_result_payload()
    test_nonstreaming_model_still_delivers_answer()
    test_clarifying_turn_has_no_tools()
    test_history_replay_seeds_empty_thread()
    test_history_ignored_when_thread_known()
    test_error_is_reported_as_event()
    print("\nAll web tests passed.")
