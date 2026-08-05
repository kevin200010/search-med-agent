"""
Graph entry points.

The answering path is a ReAct agent: the model reads the tiered tool surface
(:mod:`agent.tools`), decides which sources to search, and synthesizes an
answer under the routing and citation rules in :mod:`agent.prompts`.
``build_agent`` returns it so the CLI, the server and LangGraph Studio all
drive the same graph.
"""
from __future__ import annotations

import os

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from .prompts import SYSTEM_PROMPT
from .tools import ALL_TOOLS


def build_model() -> ChatOpenAI:
    """Construct the chat model from environment configuration."""
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0"))
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return ChatOpenAI(model=model_name, temperature=temperature)


def build_agent(checkpointer: MemorySaver | None = None):
    """The answering agent: the model picks tools from the tiered surface.

    Args:
        checkpointer: optional checkpointer for conversation memory. When
            supplied, pass ``configurable={"thread_id": ...}`` at call time.
    """
    return create_react_agent(
        build_model(), tools=ALL_TOOLS, prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )


def _default_graph():
    """Module-level graph for `langgraph dev` / Studio."""
    return build_agent(checkpointer=MemorySaver())


__all__ = ["build_agent", "build_model", "_default_graph"]
