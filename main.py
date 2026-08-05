"""
CLI chat interface for the PubMed FAQ agent.

Run:  python main.py

Type your medical question. The agent may ask a clarifying question before it
searches its tiered sources (guidelines, FDA labels, StatPearls, Cochrane,
PubMed), then answers with citations. It remembers the conversation within a
session.

The transcript shows the work as it happens: a live status line while the model
thinks, each tool call with its arguments, what that tool returned, and the
answer streamed token by token.

Commands: /new (reset), /colors (color legend), /verbose (raw tool output),
          /exit (quit).
Flags:    --verbose, --no-color
"""
from __future__ import annotations

import sys
import uuid

from dotenv import load_dotenv

load_dotenv()  # read OPENAI_API_KEY etc. from .env before importing the graph

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

from agent.cli_ui import Console  # noqa: E402
from agent.graph import build_agent  # noqa: E402
from agent.streaming import stream_events  # noqa: E402

BANNER = """\
┌────────────────────────────────────────────────────────────┐
│  Medical Evidence Agent — tiered source retrieval           │
│  Guidelines · FDA labels · StatPearls · Cochrane · PubMed   │
│  Commands: /new · /colors · /verbose · /exit                │
└────────────────────────────────────────────────────────────┘
Answers are synthesized from retrieved sources and cited inline.
Not medical advice. For clinical decisions, consult a clinician.
"""


def run_turn(agent, console: Console, user_text: str, thread_id: str) -> None:
    """Stream one agent turn, narrating each tool call and the answer."""
    config = {"configurable": {"thread_id": thread_id}}
    console.start_turn()

    payload = {"messages": [HumanMessage(content=user_text)]}
    for event in stream_events(agent, payload, config):
        kind = event.get("type")
        if kind == "tool_call":
            console.tool_call(
                event.get("id", ""),
                event.get("label") or event.get("name", "tool"),
                event.get("args", {}),
            )
        elif kind == "tool_result":
            console.tool_result(
                event.get("id", ""),
                event.get("label") or event.get("name", "tool"),
                event.get("raw", "") or event.get("summary", ""),
            )
        elif kind == "token":
            console.token(event.get("text", ""))

    console.end_turn()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    color = False if "--no-color" in argv else None
    console = Console(color=color, verbose="--verbose" in argv or "-v" in argv)

    try:
        agent = build_agent(checkpointer=MemorySaver())
    except RuntimeError as exc:
        console.error(f"Startup error: {exc}")
        return 1

    console.print(BANNER)
    thread_id = uuid.uuid4().hex

    try:
        while True:
            try:
                user_text = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\nGoodbye.")
                return 0
            if not user_text:
                continue
            if user_text in ("/exit", "/quit"):
                console.print("Goodbye.")
                return 0
            if user_text == "/new":
                thread_id = uuid.uuid4().hex
                console.note("(started a new conversation)")
                continue
            if user_text in ("/colors", "/legend"):
                console.legend()
                continue
            if user_text == "/verbose":
                console.verbose = not console.verbose
                state = "on" if console.verbose else "off"
                console.note(f"(verbose tool output {state})")
                continue
            try:
                run_turn(agent, console, user_text, thread_id)
            except KeyboardInterrupt:
                console.interrupted()  # abandon this turn, keep the REPL alive
            except Exception as exc:  # keep the REPL alive on any runtime error
                console.error(str(exc))
    finally:
        console.close()  # always restore the cursor


if __name__ == "__main__":
    raise SystemExit(main())
