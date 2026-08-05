"""
Streaming markdown renderer for the answer body.

The model writes markdown, and it arrives one token at a time. This renders it
*as it streams* — headings, lists, citations, URLs, statistics and safety
language each get their own color — instead of dumping raw ``**asterisks**``
and then styling after the fact.

The trick is deciding how much to hold back:

* **Line starts** are buffered only until the block type is knowable (``##``,
  ``- ``, ``1. ``, ``> ``, ```` ``` ````) — a few characters at most.
* **Words** are buffered to their next space, so a marker that only makes sense
  once complete (``**``, a bare URL, ``[a citation]``) is styled correctly.
* **Safety phrases** ("consult a qualified clinician") buffer a few words while
  a candidate match is open, then release either way.

So the visible latency is one word, and every emphasis/link/citation span still
comes out styled. Emphasis state resets at end of line, so an unmatched ``*``
can never bleed color into the rest of the answer.
"""
from __future__ import annotations

import re
from typing import Callable

from .cli_ui import Theme, terminal_width

BULLET = "•"
MAX_WRAP = 96

# Line-start patterns. Ordered: first match wins.
_BLOCK_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^(\s*)(#{1,6})\s+"), "heading"),
    (re.compile(r"^(\s*)([-*+])\s+"), "bullet"),
    (re.compile(r"^(\s*)(\d{1,3})[.)]\s+"), "ordered"),
    (re.compile(r"^(\s*)(>)\s"), "quote"),
    (re.compile(r"^(\s*)(>)(?=\S)"), "quote"),
    (re.compile(r"^(\s*)(```|~~~)"), "fence"),
]
# A prefix that might still grow into one of the above.
_UNDECIDED = re.compile(r"^\s*(#{1,6}|[-*+]|\d{1,3}[.)]?|>|`{1,3}|~{1,3})?$")

_URL = re.compile(r"^<?(https?://|www\.)[^\s>]+>?$", re.I)
# Numbers that carry clinical weight: percentages, p-values, CIs, PMIDs.
_STAT = re.compile(
    r"^[(\[]?(\d+(?:\.\d+)?%|p\s?[=<>]\s?0?\.\d+|PMID:?\d+|\d+(?:\.\d+)?-fold)[)\].,;:]?$",
    re.I,
)
# Section headers that switch the renderer into "sources" mode.
_SOURCE_HEADS = {"sources", "source", "references", "reference", "citations"}
# Phrases the safety rule in the system prompt is supposed to produce.
_SAFETY_PHRASES = [
    "not medical advice",
    "not a substitute for",
    "consult a qualified clinician",
    "consult a clinician",
    "consult a healthcare professional",
    "consult your doctor",
    "consult a physician",
    "seek immediate medical attention",
    "seek emergency care",
]


def _plain(word: str) -> str:
    """Lowercase, marker- and punctuation-free form used for phrase matching."""
    return word.strip("*_`[]().,;:!?\"'").lower()


class MarkdownStream:
    """Feed it model tokens with :meth:`write`; it emits styled terminal text."""

    def __init__(
        self,
        write: Callable[[str], None],
        theme: Theme,
        indent: int = 2,
        width: int | None = None,
    ) -> None:
        self._out = write
        self.t = theme
        self.base_indent = " " * indent
        self.width = width or min(terminal_width() - 2, MAX_WRAP)
        self.section = "body"

        self._prefix = ""          # line-start buffer, until the block is known
        self._classifying = True
        self._word = ""            # current word, until whitespace
        self._phrase: list[str] = []  # words held while a safety phrase may match
        self._spans: list[str] = []   # open inline styles
        self._block = "paragraph"
        self._indent = self.base_indent
        self._line_open = False
        self._line_plain = ""
        self._col = 0
        self._pending_space = False
        self._in_fence = False
        self._skip_line = False
        self._blank_run = 0

    # -- public API --------------------------------------------------------- #
    def write(self, text: str) -> None:
        for ch in text:
            if self._skip_line and ch != "\n":
                continue  # rest of a ``` fence line (e.g. a language tag)
            if ch == "\n":
                self._flush_word()
                self._end_line()
            elif ch in " \t":
                if self._classifying:
                    self._prefix += ch
                    self._try_classify()
                else:
                    self._flush_word()
                    self._pending_space = True
            elif self._classifying:
                self._prefix += ch
                self._try_classify()
            else:
                self._word += ch

    def close(self) -> None:
        """Flush everything held back and finish the current line."""
        if self._classifying and self._prefix.strip():
            self._decide("paragraph", self._prefix)
        self._flush_word()
        self._release_phrase()
        if self._line_open:
            self._out("\n")
        self._line_open = False
        self._col = 0

    # -- block classification ----------------------------------------------- #
    def _try_classify(self) -> None:
        buf = self._prefix
        for pattern, kind in _BLOCK_PATTERNS:
            m = pattern.match(buf)
            if m:
                self._decide(kind, buf[m.end() :], m)
                return
        if _UNDECIDED.match(buf) and len(buf) <= 12:
            return  # might still become a block marker — keep buffering
        self._decide("paragraph", buf)

    def _decide(self, kind: str, rest: str, match: re.Match | None = None) -> None:
        """Commit to a block type, draw its marker, then stream the remainder."""
        self._classifying = False
        self._prefix = ""
        self._block = kind
        lead = len((match.group(1) if match else "") or "")
        depth = min(lead // 2, 4)
        t = self.t

        if self._in_fence and kind != "fence":
            self._block = "code"
            self._indent = self.base_indent
            self._open_line()
            self._out(t.paint("│ ", t.grey))
            self._col += 2
            self._indent = self.base_indent + "  "
            if rest:
                self.write(rest)  # styled verbatim by _segments' code branch
            return

        if kind == "fence":
            self._in_fence = not self._in_fence
            self._block = "fence"
            self._skip_line = True  # drop the fence and any language tag
            return

        pad = self.base_indent + "  " * depth
        if kind == "bullet":
            self._open_line(pad)
            self._out(t.paint(BULLET + " ", t.cyan))
            self._col += 2
            self._indent = pad + "  "
        elif kind == "ordered":
            marker = f"{match.group(2)}. " if match else "- "
            self._open_line(pad)
            self._out(t.paint(marker, t.cyan))
            self._col += len(marker)
            self._indent = pad + " " * len(marker)
        elif kind == "quote":
            self._open_line(pad)
            self._out(t.paint("│ ", t.grey))
            self._col += 2
            self._indent = pad + "  "
        elif kind == "heading":
            self._indent = self.base_indent
        else:
            self._indent = pad

        if rest:
            self.write(rest)

    # -- inline rendering ---------------------------------------------------- #
    def _flush_word(self) -> None:
        word, self._word = self._word, ""
        if not word:
            return
        # Hold words while a safety phrase is still a possible match.
        candidate = self._phrase + [word]
        joined = " ".join(_plain(w) for w in candidate)
        if any(p == joined for p in _SAFETY_PHRASES):
            self._emit_words(candidate, force=(self.t.yellow, self.t.italic))
            self._phrase = []
            return
        if any(p.startswith(joined + " ") for p in _SAFETY_PHRASES):
            self._phrase = candidate
            return
        # The whitespace that followed the held words was consumed when they
        # were buffered, so releasing them has to put the separator back — or
        # "not considered" comes out as "notconsidered".
        if self._release_phrase():
            self._pending_space = True
        if any(p.startswith(_plain(word) + " ") for p in _SAFETY_PHRASES):
            self._phrase = [word]
            return
        self._emit_words([word])

    def _release_phrase(self) -> bool:
        """Emit any held words. Returns whether anything was released."""
        held, self._phrase = self._phrase, []
        if held:
            self._emit_words(held)
        return bool(held)

    def _emit_words(self, words: list[str], force: tuple[str, ...] = ()) -> None:
        for i, word in enumerate(words):
            if i:
                self._pending_space = True
            self._emit_segments(self._segments(word, force))

    _CHUNK_OPEN = re.compile(r"\[C\d+\]")

    def _is_chunk_marker(self, word: str, i: int) -> bool:
        """True when word[i] opens a `[C12]` evidence marker."""
        return bool(self._CHUNK_OPEN.match(word, i))

    def _closes_chunk_marker(self, word: str, i: int) -> bool:
        """True when word[i] closes a `[C12]` evidence marker."""
        start = word.rfind("[", 0, i)
        return start != -1 and bool(self._CHUNK_OPEN.match(word, start))

    def _segments(self, word: str, force: tuple[str, ...] = ()) -> list[tuple[str, tuple]]:
        """Split one word into (text, styles) pairs, updating the span stack."""
        t = self.t
        if force:
            return [(word, force)]
        if self._block == "code":
            return [(word, (t.yellow,))]  # fenced code is never re-interpreted
        if _URL.match(word):
            return [(word, (t.blue, t.underline))]
        if self.section != "sources" and _STAT.match(word):
            return [(word, (t.green,))]

        out: list[tuple[str, tuple]] = []
        buf = ""
        i, n = 0, len(word)

        def flush() -> None:
            nonlocal buf
            if buf:
                out.append((buf, self._style()))
                buf = ""

        while i < n:
            ch = word[i]
            if "code" in self._spans:
                if ch == "`":
                    flush()
                    self._spans.remove("code")
                else:
                    buf += ch
                i += 1
                continue
            if ch == "`":
                flush()
                self._spans.append("code")
                i += 1
                continue
            if ch in "*_" and self._marker_pos(word, i):
                double = word[i : i + 2] in ("**", "__")
                flush()
                self._toggle("bold" if double else "italic")
                i += 2 if double else 1
                continue
            if ch == "[":
                flush()
                self._spans.append("cite")
                # Chunk markers ([C1], [C12]) are the answer's link back to its
                # evidence, so the brackets stay — "C1C2" reads as noise, while
                # "[C1][C2]" reads as two citations. Prose citations of the
                # form [Title (source, year)] still drop theirs.
                if self._is_chunk_marker(word, i):
                    out.append(("[", tuple(self._spans)))
                i += 1
                continue
            if ch == "]" and "cite" in self._spans:
                flush()
                self._spans.remove("cite")
                if word[i + 1 : i + 2] == "(":  # a [label](url) link
                    self._spans.append("link")
                    out.append((" ", ()))  # keep the label off the URL
                    i += 2
                    continue
                if self._closes_chunk_marker(word, i):
                    out.append(("]", ("cite",)))
                i += 1
                continue
            if ch == ")" and "link" in self._spans:
                flush()
                self._spans.remove("link")
                i += 1
                continue
            buf += ch
            i += 1
        flush()
        return out

    @staticmethod
    def _marker_pos(word: str, i: int) -> bool:
        """True when ``*``/``_`` here is emphasis, not part of a word or URL."""
        if i == 0:
            return True
        return all(c in "*_.,;:!?)\"'" for c in word[i:])

    def _toggle(self, name: str) -> None:
        if name in self._spans:
            self._spans.remove(name)
        else:
            self._spans.append(name)

    def _style(self) -> tuple:
        t = self.t
        if "code" in self._spans:
            return (t.yellow,)
        if "link" in self._spans:
            return (t.blue, t.underline)
        if "cite" in self._spans:
            return (t.magenta,)
        styles = []
        if "bold" in self._spans:
            styles.append(t.bold)
        if "italic" in self._spans:
            styles.append(t.italic)
        if self._block == "heading":
            return (t.bold, t.cyan)
        if self._block == "quote":
            return (t.grey, t.italic)
        return tuple(styles)

    # -- layout -------------------------------------------------------------- #
    def _open_line(self, indent: str | None = None) -> None:
        if self._line_open:
            return
        self._indent = indent if indent is not None else self.base_indent
        self._out(self._indent)
        self._col = len(self._indent)
        self._line_open = True

    def _emit_segments(self, segments: list[tuple[str, tuple]]) -> None:
        if not segments:
            return
        total = sum(len(s) for s, _ in segments)
        self._open_line(self._indent)
        at_line_start = self._col <= len(self._indent)
        space = 1 if self._pending_space and not at_line_start else 0
        if self._col + space + total > self.width and not at_line_start:
            self._out("\n" + self._indent)  # soft wrap, keeping the block's indent
            self._col = len(self._indent)
        elif space:
            self._out(" ")
            self._col += 1
        self._pending_space = False
        for text, styles in segments:
            self._out(self.t.paint(text, *styles) if styles else text)
            self._col += len(text)
            self._line_plain += text

    def _end_line(self) -> None:
        self._release_phrase()
        if self._classifying and self._prefix.strip():
            self._decide("paragraph", self._prefix)
            self._flush_word()
        plain = self._line_plain.strip()

        if self._line_open:
            self._out("\n")
            self._blank_run = 0
        elif not self._in_fence:
            # Collapse runs of blank lines to a single one.
            if self._blank_run == 0 and self._col == 0 and plain == "":
                self._out("\n")
            self._blank_run += 1

        if plain.strip("#*_: ").lower() in _SOURCE_HEADS and plain:
            self.section = "sources"
            rule = "─" * min(28, self.width - len(self.base_indent))
            self._out(self.base_indent + self.t.paint(rule, self.t.grey) + "\n")

        self._spans.clear()
        self._skip_line = False
        self._prefix = ""
        self._classifying = True
        self._word = ""
        self._line_open = False
        self._line_plain = ""
        self._col = 0
        self._pending_space = False
        self._indent = self.base_indent
        self._block = "paragraph"


__all__ = ["MarkdownStream"]
