"""
Offline tests for the streaming markdown renderer (no network, no API key).

Run:  python tests/test_render.py

The important property is *chunk independence*: the model delivers text in
arbitrary token boundaries, so feeding the same answer one character at a time
must produce byte-identical output to feeding it all at once.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.cli_ui import Theme, _strip_ansi  # noqa: E402
from agent.render import MarkdownStream  # noqa: E402

SAMPLE = """\
## Recommended regimens

For previously healthy outpatients, guidelines recommend **amoxicillin 1 g TID**
or doxycycline [Community-Acquired Pneumonia (StatPearls, 2024)].

- Amoxicillin: cure rate 93% (p<0.01)
- Doxycycline: an alternative when `macrolide` resistance exceeds 25%

1. Confirm the diagnosis radiographically
2. Assess severity with CURB-65

> Local resistance patterns should guide the final choice.

This is not medical advice; consult a qualified clinician for care decisions.

**Sources**
- Community-Acquired Pneumonia — https://www.ncbi.nlm.nih.gov/books/NBK430749/
- [IDSA/ATS guideline](https://pubmed.ncbi.nlm.nih.gov/31573350/)
"""


def render(text: str, chunk: int, color: bool = True) -> str:
    out: list[str] = []
    md = MarkdownStream(out.append, Theme(color), width=78)
    for i in range(0, len(text), chunk):
        md.write(text[i : i + chunk])
    md.close()
    return "".join(out)



def render_plain(text: str) -> str:
    """Render through the streaming renderer with color off, char by char."""
    buf: list[str] = []
    stream = MarkdownStream(buf.append, Theme(enabled=False), indent=0, width=200)
    for ch in text:
        stream.write(ch)
    stream.close()
    return "".join(buf).strip()

def test_chunk_independence() -> None:
    baseline = render(SAMPLE, len(SAMPLE))
    for chunk in (1, 2, 3, 5, 7, 13, 40):
        got = render(SAMPLE, chunk)
        assert got == baseline, f"chunk size {chunk} rendered differently"
    print("chunk independence OK (1,2,3,5,7,13,40 chars vs whole)")


def test_text_is_preserved() -> None:
    """Every word survives; only markdown markers are consumed."""
    plain = _strip_ansi(render(SAMPLE, 3, color=True))
    for word in (
        "amoxicillin",
        "doxycycline",
        "CURB-65",
        "93%",
        "p<0.01",
        "macrolide",
        "https://www.ncbi.nlm.nih.gov/books/NBK430749/",
        "https://pubmed.ncbi.nlm.nih.gov/31573350/",
        "IDSA/ATS",
    ):
        assert word in plain, f"lost {word!r} in rendering"
    assert "**" not in plain, "bold markers leaked into output"
    assert "##" not in plain, "heading markers leaked into output"
    print("content preserved, markers consumed OK")


def test_styles_applied() -> None:
    styled = render(SAMPLE, 4)
    checks = {
        "\033[1m\033[36m": "heading bold+cyan",
        "\033[36m•": "bullet marker cyan",
        "\033[35m": "citation magenta",
        "\033[34m\033[4m": "url blue+underline",
        "\033[32m": "statistic green",
        "\033[33m\033[3m": "safety phrase yellow+italic",
    }
    for code, label in checks.items():
        assert code in styled, f"missing style: {label}"
    print("all section styles applied OK")


def test_no_color_is_plain() -> None:
    plain = render(SAMPLE, 4, color=False)
    assert "\033[" not in plain, "escape codes emitted with color disabled"
    assert "amoxicillin" in plain
    print("no-color mode is escape-free OK")


def test_sources_section_detected() -> None:
    out: list[str] = []
    md = MarkdownStream(out.append, Theme(False), width=78)
    md.write(SAMPLE)
    md.close()
    assert md.section == "sources", "did not switch into sources mode"
    assert "─" in "".join(out), "no rule drawn under the Sources header"
    print("sources section detected OK")


def test_wrapping_respects_width() -> None:
    long_text = "word " * 80
    plain = _strip_ansi(render(long_text, 6, color=False))
    for line in plain.splitlines():
        assert len(line) <= 78, f"line exceeded width: {len(line)}"
    assert plain.count("\n") >= 4, "long paragraph was not wrapped"
    print("soft wrapping respects width OK")


def test_unmatched_marker_does_not_bleed() -> None:
    plain = _strip_ansi(render("a * b\nplain line\n", 1, color=False))
    assert "plain line" in plain
    styled = render("a * b\nplain line\n", 1)
    assert styled.rstrip().endswith("plain line"), "styling leaked past the line"
    print("unmatched emphasis contained to its line OK")


def test_code_fence() -> None:
    text = (
        'Dosing:\n\n```python\namox = "1 g TID"\n```\n\nAfter the fence **holds**.\n'
    )
    plain = _strip_ansi(render(text, 3, color=False))
    assert 'amox = "1 g TID"' in plain, "code block content lost"
    assert "```" not in plain and "python" not in plain, "fence markers leaked"
    assert "After the fence holds." in plain, "content after the fence was swallowed"
    print("code fence rendered and closed OK")


def test_inline_sources_word_is_not_a_section() -> None:
    out: list[str] = []
    md = MarkdownStream(out.append, Theme(False), width=78)
    md.write("See the **Sources** listed below for details.\n")
    md.close()
    assert md.section == "body", "a mid-sentence 'Sources' switched sections"
    print("section switch requires a real header OK")


def test_abandoned_safety_phrase_keeps_its_spacing() -> None:
    """"not considered" must not collapse to "notconsidered".

    "not" opens a candidate match for "not medical advice", so it is buffered
    along with the space that followed it. When the next word kills the match,
    the separator has to come back.
    """
    for text in (
        "Ibuprofen is not considered safe during pregnancy [C1].",
        "The dose is not exceeded [C2].",
        "This is not medical advice; consult a clinician.",
        "It is not a substitute for proper care.",
    ):
        assert render_plain(text) == text, render_plain(text)
    print("abandoned safety phrases keep their spacing OK")


def test_chunk_citation_markers_keep_their_brackets() -> None:
    """[C1] is the reader's link back to the evidence; [C1][C2] must not
    render as C1C2, while prose citations still drop their brackets."""
    assert render_plain("Dose is 4 g [C1][C2].") == "Dose is 4 g [C1][C2]."
    assert "[" not in render_plain("As shown [Smith et al. (NEJM, 2021)].")
    print("chunk citation markers keep their brackets OK")


if __name__ == "__main__":
    test_abandoned_safety_phrase_keeps_its_spacing()
    test_chunk_citation_markers_keep_their_brackets()
    test_chunk_independence()
    test_text_is_preserved()
    test_styles_applied()
    test_no_color_is_plain()
    test_sources_section_detected()
    test_wrapping_respects_width()
    test_unmatched_marker_does_not_bleed()
    test_code_fence()
    test_inline_sources_word_is_not_a_section()
    print("\nAll renderer tests passed.")
