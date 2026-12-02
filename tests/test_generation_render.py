"""Phase 5, Step 6 (B2): the presentation, pure (no model, no index).

The guard must give the same output for any split of a text (streaming and ``Answer.text``
agree), agree with the verdict on what an abstention is, neutralize images and link
reference definitions outside fenced code only, and stay linear on hostile input.
"""

from __future__ import annotations

import re
import time

import pytest

from src.generation.render import (
    ABSTAIN_NOTICE,
    NO_RESULTS_TEXT,
    WARNING_TEXTS,
    MarkdownGuard,
    code_span,
    footer,
    guard_markdown,
    source_legend,
    warning_text,
)
from src.generation.types import AnswerMode, Completion, Prompt, SnippetRef
from src.generation.verdict import Source, VerdictWarning, detect_abstention, judge

TEXTS = (
    "INSUFFICIENT_CONTEXT: the snippets do not show it.",
    "  **INSUFFICIENT_CONTEXT**\nFaltan datos [1].",
    "> _INSUFFICIENT_CONTEXT_ — nothing here.",
    "INSUFFICIENT_CONTEXT_FLAG is a constant [1].",
    "Insufficient_context: none here.",
    "**insufficient context** - no.",
    "INSUFFICIENT CONTEXT",
    "There is insufficient context here [1].",
    "INSUFFICIENT  CONTEXT x",
    "INSUFFICIENT_CONTEXTUAL",
    "INSUFFICIENT_CONT",
    "It works [1]. INSUFFICIENT_CONTEXT is not needed.",
    "See ![logo](https://example.invalid/a.png) and !important [2]!",
    "[1]: https://example.invalid/steal\nThe answer [1].",
    "> [1]: https://x\n- [2]: https://y\n12. [3]: https://z\n   [4]: https://w",
    "Code:\n```python\nx = ![1]\n[2]: kept\n```\nafter ![a](b)",
    "~~~~\n![a](b)\n~~~\n~~~~~\n![c](d)",
    "    ```\n![a](b)\n```",
    "```a``` inline\n![a](b)",
    "Cut inside code:\n```py\ndef f():\n    return ![",
    "Windows\r\n![x](y)\r\n",
    "ünïcødé ✓ ![é](ü) [1]",
    "!",
    "[",
    "[1]\n```py\nx\n```\n[2] tail",
    "[1\n]: https://e",
    "[a\\]b]: x\n[1][2]: y",
    "",
    "\n\n",
)


def _whole(text: str) -> str:
    return guard_markdown(text)[0]


def _pieces(text: str, cuts: list[int]) -> str:
    guard = MarkdownGuard()
    out, previous = [], 0
    for cut in [*cuts, len(text)]:
        out.append(guard.feed(text[previous:cut]))
        previous = cut
    return "".join(out) + guard.finish() + guard.closing_fence()


@pytest.mark.parametrize("text", TEXTS)
def test_any_split_gives_the_same_output(text: str) -> None:
    expected = _whole(text)

    for cut in range(len(text) + 1):
        assert _pieces(text, [cut]) == expected, cut
    assert _pieces(text, list(range(1, len(text)))) == expected  # one character at a time
    for step in (2, 3, 5):
        assert _pieces(text, list(range(step, len(text), step))) == expected


@pytest.mark.parametrize("text", TEXTS)
def test_the_guard_and_the_verdict_agree_on_abstention(text: str) -> None:
    assert guard_markdown(text)[1] is detect_abstention(text)[0]


def test_the_marker_becomes_the_notice_and_the_explanation_stays() -> None:
    assert _whole("INSUFFICIENT_CONTEXT: none here.") == f"{ABSTAIN_NOTICE} none here."
    assert _whole("**INSUFFICIENT_CONTEXT**\nWhy.") == f"{ABSTAIN_NOTICE}\nWhy."
    assert _whole("INSUFFICIENT_CONTEXT") == ABSTAIN_NOTICE
    assert _whole("Answer [1]. INSUFFICIENT_CONTEXT") == "Answer [1]. INSUFFICIENT_CONTEXT"
    # Candidate 2: any case, "_" or a space between the words (the verdict's rule).
    assert _whole("Insufficient_context: none.") == f"{ABSTAIN_NOTICE} none."
    assert _whole("INSUFFICIENT CONTEXT\nWhy.") == f"{ABSTAIN_NOTICE}\nWhy."
    assert _whole("There is insufficient context [1].") == "There is insufficient context [1]."


def test_images_are_neutralized_outside_fenced_code_only() -> None:
    assert _whole("See ![x](https://e/a.png)") == "See !\\[x](https://e/a.png)"
    assert _whole("Wow! [1]") == "Wow! [1]"
    assert _whole("`![x](y)`") == "`!\\[x](y)`"  # inline code is escaped too (conservative)
    fenced = "```md\n![x](y)\n```\nafter ![z](w)"
    assert _whole(fenced) == "```md\n![x](y)\n```\nafter !\\[z](w)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[1]: https://e\nText", "\\[1]: https://e\nText"),
        ("   [a]: x", "   \\[a]: x"),
        ("> [1]: x", "> \\[1]: x"),
        ("- [1]: x", "- \\[1]: x"),
        ("12) [1]: x", "12) \\[1]: x"),
        ("Text [1]: inline is fine", "Text [1]: inline is fine"),
        ("```\n[1]: x\n```", "```\n[1]: x\n```"),
        ("[1\n]: https://e", "\\[1\n]: https://e"),  # a label may span lines
        ("[a\\]b]: x", "\\[a\\]b]: x"),  # an escaped bracket does not close it
    ],
)
def test_link_reference_definitions_are_neutralized(text: str, expected: str) -> None:
    assert _whole(text) == expected


@pytest.mark.parametrize(
    "text",
    ["[1]", "[1] It adds 273.15.", "Like this:\n```py\nx = 1\n```\n[1]", "[1][2]: x", "> [3]"],
)
def test_a_citation_opening_a_line_is_left_untouched(text: str) -> None:
    assert _whole(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("    ```\n![a](b)", "    ```\n!\\[a](b)"),  # indented 4: not a fence, escaped
        ("```a``` x\n![a](b)", "```a``` x\n!\\[a](b)"),  # backtick in the info: not a fence
        ("~~~~\n![a](b)\n~~~\n![c](d)", "~~~~\n![a](b)\n~~~\n![c](d)\n~~~~\n"),  # short closer
        ("```py\nx = 1", "```py\nx = 1\n```\n"),  # cut inside a fence: closed
    ],
)
def test_fences_follow_commonmark_and_an_open_one_is_closed(text: str, expected: str) -> None:
    assert _whole(text) == expected


def test_no_results_text_is_an_abstention_notice() -> None:
    assert NO_RESULTS_TEXT.startswith(ABSTAIN_NOTICE)
    assert NO_RESULTS_TEXT.endswith("\n")


@pytest.mark.parametrize("prefix", ["-" * 50_000, "[" * 50_000, "!" * 50_000, "> " * 25_000])
def test_the_guard_is_linear_on_hostile_input(prefix: str) -> None:
    started = time.monotonic()

    _pieces(prefix + "x", list(range(997, len(prefix), 997)))

    assert time.monotonic() - started < 2.0


# --- the footer --------------------------------------------------------------------------------


def _prompt(k: int = 2, mode: AnswerMode = AnswerMode.EXPLAIN) -> Prompt:
    snippets = tuple(
        SnippetRef(n, f"id{n}", f"src/m{n}.py", None, 10 * n, 10 * n + 4, None, 40)
        for n in range(1, k + 1)
    )
    return Prompt("rules", "data", mode, snippets, (), 40 * k)


def _completion(text: str, done_reason: str = "stop") -> Completion:
    return Completion(text, done_reason, "m", None, None, None, None, None, None, None, None, None)


def test_every_warning_has_a_visible_text() -> None:
    assert set(WARNING_TEXTS) == set(VerdictWarning)
    for warning in VerdictWarning:
        assert warning_text(warning, (7,)).strip()
    assert warning_text(VerdictWarning.INVALID_CITATIONS, (7, 0)).endswith("[7], [0].")


def test_the_footer_lists_warnings_the_legend_and_the_omitted() -> None:
    verdict = judge(_prompt(), _completion("Partial [1] and [9]", "length"))

    text = footer(verdict, omitted=2)

    assert text.startswith("\n\n---\n\nWarnings:\n")
    assert f"- {WARNING_TEXTS[VerdictWarning.CUT]}" in text
    assert "- The answer cites snippet numbers the model was not shown: [9]." in text
    assert "- [1] `src/m1.py:10-14` (cited)\n- [2] `src/m2.py:20-24` (not cited)" in text
    assert text.endswith("Omitted by the context budget: 2 retrieved snippets.\n")
    assert "1 retrieved snippet." in footer(verdict, omitted=1)
    assert "Omitted" not in footer(verdict, omitted=0)


def test_an_answer_without_sources_says_so() -> None:
    verdict = judge(_prompt(0), _completion("INSUFFICIENT_CONTEXT nothing."))

    assert footer(verdict, 0).endswith("Sources: none.\n")


def test_no_footer_line_is_a_link_reference_definition() -> None:
    verdict = judge(_prompt(3), _completion("A [1] [2] [3] [8]"))
    definition = re.compile(r"^ {0,3}\[[^\]]+\]:", re.MULTILINE)

    assert not definition.search(footer(verdict, 1))


@pytest.mark.parametrize(
    ("text", "span"),
    [
        ("src/a.py:1-2", "`src/a.py:1-2`"),
        ("we`ird.py:1-2", "`` we`ird.py:1-2 ``"),
        ("``x``", "``` ``x`` ```"),
        (" lead", "`  lead `"),
    ],
)
def test_code_spans_survive_backticks(text: str, span: str) -> None:
    assert code_span(text) == span


def test_legend_paths_stay_on_one_line() -> None:
    source = Source(
        file_path="src/a\nb\x1b.py",
        symbol=None,
        start_line=1,
        end_line=2,
        score=None,
        n=1,
        cited=True,
    )

    (line,) = source_legend([source])

    assert line == "- [1] `src/a\\x0ab\\x1b.py:1-2` (cited)"
