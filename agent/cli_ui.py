"""
Terminal UI for the CLI chat: live spinner, tool-call trace, streamed answer.

The goal is a Claude-Code / ChatGPT-style transcript where you can see what the
agent is doing *while* it does it:

    ⏺ search_statpearls(query="community acquired pneumonia treatment")
      ⎿  5 results · 1.2s

    Agent> For outpatient CAP in previously healthy adults …   ← streamed live

Pure stdlib + ANSI escapes — no extra dependency. Colors and the spinner turn
themselves off when stdout is not a TTY (pipes, CI, ``| less``) or when
``NO_COLOR`` / ``--no-color`` is set, so redirected output stays clean.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
from typing import Any, TextIO

SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
SPINNER_INTERVAL = 0.08


# --------------------------------------------------------------------------- #
# Color handling
# --------------------------------------------------------------------------- #
def supports_color(stream: TextIO) -> bool:
    """True when it is safe to emit ANSI escapes on ``stream``."""
    if os.getenv("NO_COLOR"):
        return False
    if os.getenv("FORCE_COLOR"):
        return True
    if os.getenv("TERM", "") == "dumb":
        return False
    try:
        return bool(stream.isatty())
    except Exception:
        return False


class Theme:
    """ANSI codes, or empty strings when color is disabled."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        codes = {
            "reset": "\033[0m",
            "bold": "\033[1m",
            "dim": "\033[2m",
            "italic": "\033[3m",
            "underline": "\033[4m",
            "red": "\033[31m",
            "green": "\033[32m",
            "yellow": "\033[33m",
            "blue": "\033[34m",
            "magenta": "\033[35m",
            "cyan": "\033[36m",
            "grey": "\033[90m",
        }
        for name, code in codes.items():
            setattr(self, name, code if enabled else "")

    def paint(self, text: str, *styles: str) -> str:
        if not self.enabled or not styles:
            return text
        return "".join(styles) + text + self.reset


# --------------------------------------------------------------------------- #
# Spinner
# --------------------------------------------------------------------------- #
class Spinner:
    """A single-line status indicator with an elapsed-seconds counter."""

    def __init__(self, stream: TextIO, theme: Theme, enabled: bool = True) -> None:
        self._stream = stream
        self._theme = theme
        self._enabled = enabled
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._label = ""
        self._started_at = 0.0

    # -- public API --------------------------------------------------------- #
    @property
    def active(self) -> bool:
        return self._thread is not None

    def start(self, label: str) -> None:
        if not self._enabled or self._thread is not None:
            self._label = label
            return
        self._label = label
        self._started_at = time.monotonic()
        self._stop.clear()
        self._stream.write("\033[?25l")  # hide cursor
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_label(self, label: str) -> None:
        with self._lock:
            self._label = label

    def stop(self) -> None:
        """Stop the animation and erase its line.

        A no-op when nothing is spinning — otherwise the erase sequence would
        wipe the line that streamed answer tokens are being written to.
        """
        thread, self._thread = self._thread, None
        if thread is None:
            return
        self._stop.set()
        thread.join(timeout=1.0)
        with self._lock:
            self._stream.write("\r\033[2K\033[?25h")  # clear line, show cursor
            self._stream.flush()

    def restore_cursor(self) -> None:
        """Unconditionally re-show the cursor (safety net on exit)."""
        if self._enabled:
            self._stream.write("\033[?25h")
            self._stream.flush()

    # -- internals ---------------------------------------------------------- #
    def _run(self) -> None:
        t = self._theme
        for i in range(0, 1 << 30):
            if self._stop.is_set():
                return
            frame = SPINNER_FRAMES[i % len(SPINNER_FRAMES)]
            elapsed = time.monotonic() - self._started_at
            with self._lock:
                label = self._label
                line = (
                    f"\r\033[2K{t.paint(frame, t.cyan)} {label} "
                    f"{t.paint(f'({elapsed:.0f}s · ctrl-c to interrupt)', t.grey)}"
                )
                try:
                    self._stream.write(_fit(line, _width()))
                    self._stream.flush()
                except Exception:
                    return
            self._stop.wait(SPINNER_INTERVAL)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def terminal_width() -> int:
    try:
        return max(40, shutil.get_terminal_size((100, 24)).columns)
    except Exception:
        return 100


_width = terminal_width  # short internal alias


def _fit(text: str, width: int) -> str:
    """Truncate a styled line so it never wraps (escape codes are not counted)."""
    visible = 0
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == "\033":
            j = text.find("m", i)
            if j == -1:
                break
            out.append(text[i : j + 1])
            i = j + 1
            continue
        if visible >= width - 1:
            out.append("…")
            break
        out.append(text[i])
        visible += 1
        i += 1
    return "".join(out)


def _strip_ansi(text: str) -> str:
    return re.sub(r"\033\[[0-9;?]*[a-zA-Z]", "", text)


def text_of(content: Any) -> str:
    """Flatten LangChain message content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""


def format_args(args: dict[str, Any], limit: int = 90) -> str:
    """Render tool arguments the way a function call reads in source."""
    if not args:
        return ""
    parts = []
    for key, value in args.items():
        if isinstance(value, str):
            shown = value if len(value) <= limit else value[: limit - 1] + "…"
            parts.append(f'{key}="{shown}"')
        else:
            parts.append(f"{key}={value!r}")
    return ", ".join(parts)


def summarize_tool_result(content: str) -> tuple[str, bool]:
    """Condense a tool's output into one status line. Returns (summary, ok)."""
    text = (content or "").strip()
    if not text:
        return "empty response", False
    hits = text.count("### Result ")
    if hits:
        return f"{hits} result{'' if hits == 1 else 's'} · {len(text):,} chars", True
    first = text.splitlines()[0].strip()
    lowered = first.lower()
    # A tool that found nothing, or refused to compute, is not a success — the
    # card should read yellow rather than green in both front ends.
    ok = not (
        any(m in lowered for m in ("failed", "error", "cannot", "unknown"))
        or lowered.startswith("no ")
    )
    if len(first) > 120:
        first = first[:119] + "…"
    return first, ok


# --------------------------------------------------------------------------- #
# Renderer
# --------------------------------------------------------------------------- #
class Console:
    """Draws one agent turn: status, tool trace, streamed answer, footer."""

    def __init__(
        self,
        stream: TextIO | None = None,
        color: bool | None = None,
        verbose: bool = False,
    ) -> None:
        self.stream = stream or sys.stdout
        self.interactive = bool(getattr(self.stream, "isatty", lambda: False)())
        enabled = supports_color(self.stream) if color is None else color
        self.theme = Theme(enabled)
        self.verbose = verbose
        self._spinner = Spinner(self.stream, self.theme, enabled=self.interactive)
        self._pending: dict[str, tuple[str, float]] = {}  # call_id -> (name, t0)
        self._answer_open = False
        self._markdown: Any = None  # MarkdownStream for the current answer
        self._tool_count = 0
        self._turn_started = 0.0

    # -- plumbing ----------------------------------------------------------- #
    def _write(self, text: str) -> None:
        self._spinner.stop()
        self.stream.write(text)
        self.stream.flush()

    def print(self, text: str = "") -> None:
        self._write(text + "\n")

    def status(self, label: str) -> None:
        """Show/refresh the background-work indicator."""
        if self._answer_open:
            return
        if self._spinner.active:
            self._spinner.set_label(label)
        else:
            self._spinner.start(label)

    # -- turn lifecycle ----------------------------------------------------- #
    def start_turn(self) -> None:
        self._pending.clear()
        self._answer_open = False
        self._tool_count = 0
        self._turn_started = time.monotonic()
        self.status("Thinking")

    def tool_call(self, call_id: str, name: str, args: dict[str, Any]) -> None:
        """Announce a tool the model just decided to run."""
        t = self.theme
        self._pending[call_id or name] = (name, time.monotonic())
        self._tool_count += 1
        self._close_answer()
        rendered = format_args(args)
        self._write(
            f"{t.paint('⏺', t.cyan)} {t.paint(name, t.bold)}"
            f"({t.paint(rendered, t.grey)})\n"
        )
        self.status(f"Running {name}")

    def tool_result(self, call_id: str, name: str, content: str) -> None:
        """Report what the tool came back with."""
        t = self.theme
        entry = self._pending.pop(call_id or name, None)
        elapsed = time.monotonic() - entry[1] if entry else None
        summary, ok = summarize_tool_result(content)
        marker = t.paint("⎿", t.grey)
        body = t.paint(summary, t.green if ok else t.yellow)
        timing = t.paint(f" · {elapsed:.1f}s", t.grey) if elapsed is not None else ""
        self._write(f"  {marker}  {body}{timing}\n")
        if self.verbose:
            self._write(self._preview(content))
        self.status("Thinking")

    def _preview(self, content: str, lines: int = 12) -> str:
        t = self.theme
        body = (content or "").strip().splitlines()
        shown = body[:lines]
        width = _width() - 8
        out = [
            "     " + t.paint(line[:width] if line else "", t.grey) for line in shown
        ]
        if len(body) > lines:
            out.append("     " + t.paint(f"… +{len(body) - lines} more lines", t.grey))
        return "\n".join(out) + "\n"

    def token(self, text: str) -> None:
        """Stream a piece of the final answer through the markdown renderer."""
        if not text:
            return
        if not self._answer_open:
            self._open_answer()
        self._markdown.write(text)
        self.stream.flush()

    def answer(self, text: str) -> None:
        """Print a whole answer at once (fallback when tokens didn't stream)."""
        if self._answer_open or not text:
            return
        self.token(text)

    def _open_answer(self) -> None:
        # Imported here: render.py imports this module for Theme/terminal_width.
        from .render import MarkdownStream

        t = self.theme
        # A turn with no tool calls is the agent asking for more detail, not an
        # evidence-backed answer — label it differently so the two never blur.
        if self._tool_count:
            head = f"{t.paint('⏺', t.green)} {t.paint('Answer', t.bold, t.green)}"
        else:
            head = (
                f"{t.paint('⏺', t.yellow)} "
                f"{t.paint('Needs more detail', t.bold, t.yellow)}"
            )
        self._write("\n" + head + "\n")
        self._markdown = MarkdownStream(self._write_raw, self.theme)
        self._answer_open = True

    def _write_raw(self, text: str) -> None:
        """Writer handed to MarkdownStream (spinner is already stopped by then)."""
        self.stream.write(text)

    def _close_answer(self) -> None:
        if self._answer_open:
            self._markdown.close()
            self._markdown = None
            self._answer_open = False

    def end_turn(self) -> None:
        t = self.theme
        self._close_answer()
        self._spinner.stop()
        elapsed = time.monotonic() - self._turn_started
        if self._tool_count:
            note = (
                f"({self._tool_count} tool call"
                f"{'' if self._tool_count == 1 else 's'} · {elapsed:.1f}s)"
            )
        else:
            note = f"({elapsed:.1f}s)"
        self._write("\n" + t.paint(note, t.grey) + "\n\n")

    # -- misc --------------------------------------------------------------- #
    def legend(self) -> None:
        """Explain what each color in the transcript means."""
        t = self.theme
        rows = [
            (f"{t.paint('⏺', t.cyan)} {t.paint('tool_name', t.bold)}(args)", "tool call the model made"),
            (f"  {t.paint('⎿', t.grey)}  {t.paint('5 results', t.green)}", "tool returned data"),
            (f"  {t.paint('⎿', t.grey)}  {t.paint('search failed', t.yellow)}", "tool returned nothing / errored"),
            (f"{t.paint('⏺', t.green)} {t.paint('Answer', t.bold, t.green)}", "evidence-backed answer follows"),
            (f"{t.paint('⏺', t.yellow)} {t.paint('Needs more detail', t.bold, t.yellow)}", "agent is asking you a question"),
            (t.paint("Heading", t.bold, t.cyan), "markdown section heading"),
            (f"{t.paint('•', t.cyan)} item", "list item"),
            (t.paint("[Title (source, 2024)]", t.magenta), "inline citation"),
            (t.paint("https://…", t.blue, t.underline), "source link"),
            (t.paint("42%  p<0.01", t.green), "statistic / effect size"),
            (t.paint("consult a clinician", t.yellow, t.italic), "safety language"),
            (t.paint("`code`", t.yellow), "code or query syntax"),
            (t.paint("(2 tool calls · 7.8s)", t.grey), "turn timing footer"),
        ]
        self._write("\n")
        for sample, meaning in rows:
            pad = " " * max(1, 34 - len(_strip_ansi(sample)))
            self._write(f"  {sample}{pad}{t.paint(meaning, t.grey)}\n")
        self._write("\n")

    def note(self, text: str) -> None:
        self._write(self.theme.paint(text, self.theme.grey) + "\n")

    def error(self, text: str) -> None:
        self._close_answer()
        self._spinner.stop()
        self._write(self.theme.paint(f"✗ {text}", self.theme.red) + "\n\n")

    def interrupted(self) -> None:
        self._close_answer()
        self._spinner.stop()
        self._write(self.theme.paint("⎿  interrupted", self.theme.yellow) + "\n\n")

    def close(self) -> None:
        self._spinner.stop()
        self._spinner.restore_cursor()


__all__ = ["Console", "Spinner", "Theme", "supports_color", "text_of"]
