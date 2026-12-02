"""Phase 5, Steps 3-5 (B4): abstention, citations, sources, the Python check and the
verdict, as pure functions over synthetic answers (no model, no corpus)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest

from src.generation.types import AnswerMode, Completion, Prompt, SnippetRef
from src.generation.verdict import (
    AnswerStatus,
    Citations,
    VerdictWarning,
    check_python,
    detect_abstention,
    judge,
    parse_citations,
    split_code,
)

SENTINEL = "zqsentinelverdict5404"


def _prompt(k: int = 3, mode: AnswerMode = AnswerMode.EXPLAIN) -> Prompt:
    snippets = tuple(
        SnippetRef(
            n=n,
            node_id=f"id{n}",
            file_path=f"src/{SENTINEL}/m{n}.py",
            symbol=None if n == 2 else f"f{n}",
            start_line=10 * n,
            end_line=10 * n + 5,
            score=0.123456 if n == 1 else None,
            estimated_tokens=50,
        )
        for n in range(1, k + 1)
    )
    return Prompt("rules", "data", mode, snippets, (), 50 * k)


def _completion(text: str, done_reason: str = "stop") -> Completion:
    return Completion(text, done_reason, "m", None, None, None, None, None, None, None, None, None)


# --- abstention ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "INSUFFICIENT_CONTEXT: the snippets do not show it.",
        "  **INSUFFICIENT_CONTEXT** Faltan datos.",
        "# INSUFFICIENT_CONTEXT\nNothing about it.",
        "> _INSUFFICIENT_CONTEXT_ nothing.",
        "\n\n- INSUFFICIENT_CONTEXT",
        "`INSUFFICIENT_CONTEXT`",
        "Insufficient_context: none.",  # candidate 2: any case
        "INSUFFICIENT CONTEXT - nothing.",  # and a space between the words
        "**insufficient context**",
    ],
)
def test_the_marker_at_the_start_is_an_abstention(text: str) -> None:
    assert detect_abstention(text) == (True, False)


@pytest.mark.parametrize(
    ("text", "misplaced"),
    [
        ("It is in f [1]. INSUFFICIENT_CONTEXT is not needed.", True),
        ("Lo siento: INSUFFICIENT_CONTEXT", True),
        ("INSUFFICIENT_CONTEXTUAL reasons", True),
        ("INSUFFICIENT_CONTEXT_FLAG is a constant [1]", True),
        ("The answer [1].", False),
        ("There is insufficient context for X [1].", False),  # strict away from the start
        ("INSUFFICIENT  CONTEXT x", False),  # two spaces: not the marker
    ],
)
def test_the_marker_elsewhere_is_not_an_abstention(text: str, misplaced: bool) -> None:
    assert detect_abstention(text) == (False, misplaced)


@pytest.mark.parametrize("prefix", ["-" * 50_000, "#" * 50_000, "- " * 25_000, "*_" * 25_000])
def test_marker_detection_is_linear_on_hostile_prefixes(prefix: str) -> None:
    started = time.monotonic()

    assert detect_abstention(prefix + "x") == (False, False)
    assert time.monotonic() - started < 1.0


# --- citations ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "valid", "invalid"),
    [
        ("A [1]. B [2][3]. C [1, 3].", (1, 2, 3), ()),
        ("[2] first, then [1], again [2]", (2, 1), ()),
        ("**[1]** (see [2])", (1, 2), ()),
        ("x [4] and [0]", (), (4, 0)),
        ("`items[1]` and items[2] and f()[3] and d['k'][2] and x.y[1][2]", (), ()),
        ("```python\nx = a[1]  # [2]\n```\nprose [3]", (3,), ()),
        ("see [1]\n```python\nx = [2]\n", (1,), ()),  # an unclosed fence runs to the end
        ("1. step\n    ```python\n    a = [1]\n    ```\n   done [2]", (2,), ()),
        ("Use ```x[1]``` inline [2]", (2,), ()),
        ("~~~\n[1]\n~~~\nafter [3]", (3,), ()),
    ],
)
def test_citations_are_read_from_the_prose_only(
    text: str, valid: tuple[int, ...], invalid: tuple[int, ...]
) -> None:
    assert parse_citations(text, 3) == Citations(valid, invalid)


# --- code blocks and the Python check ----------------------------------------------------------


def test_fences_nest_by_length_and_inline_backticks_are_not_fences() -> None:
    prose, blocks = split_code("intro\n````md\n```python\nx\n```\n````\nend")
    assert prose == "intro\n\nend"
    assert [(b.label, b.closed) for b in blocks] == [("md", True)]
    assert "```python" in blocks[0].body

    assert split_code("```a``` b [1]")[1] == ()


def test_python_blocks_are_parsed_and_others_are_counted_as_unchecked() -> None:
    text = (
        "```python\ndef f():\n    return 1\n```\n"
        "```py\n    x = 1\n    y = 2\n```\n"  # indented: dedented before parsing
        "```python3\ndef broken(:\n```\n"
        "```js\nconst a = 1;\n```\n"
        "```\nplain\n```"
    )

    result = check_python(split_code(text)[1])

    assert (result.checked, result.failed, result.unchecked) == (3, 1, 2)


@pytest.mark.parametrize("body", ["x = '\x00'", "(" * 1000, "def f(:\n  pass"])
def test_hostile_python_is_a_failure_never_a_crash(body: str) -> None:
    result = check_python(split_code(f"```python\n{body}\n```")[1])

    assert (result.checked, result.failed) == (1, 1)


def test_python_is_parsed_never_executed_or_imported(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    code = (
        f"open({str(marker)!r}, 'w').write('x')\n"
        "import module_that_does_not_exist_5404\n"
        "raise SystemExit(7)\n"
    )

    result = check_python(split_code(f"```python\n{code}```")[1])

    assert (result.checked, result.failed) == (1, 0)
    assert not marker.exists()


# --- the verdict --------------------------------------------------------------------------------


def test_an_answer_with_citations_lists_every_seen_source_and_marks_the_cited() -> None:
    verdict = judge(_prompt(), _completion("It does X [1] and Y [3]."))

    assert verdict.status is AnswerStatus.ANSWERED
    assert verdict.warnings == ()
    assert verdict.complete is True
    assert [(s["n"], s["cited"]) for s in verdict.sources] == [(1, True), (2, False), (3, True)]
    first, second, _ = verdict.sources
    assert list(first) == [
        "file_path",
        "symbol",
        "start_line",
        "end_line",
        "score",
        "n",
        "cited",
    ]
    assert (first["score"], first["start_line"], first["end_line"]) == (0.123, 10, 15)
    assert (second["symbol"], second["score"]) == (None, None)


@pytest.mark.parametrize(
    "text",
    ["INSUFFICIENT_CONTEXT\nThe snippets do not show it.", "INSUFFICIENT_CONTEXT, though [1]."],
)
def test_an_abstention_needs_no_citations_and_cites_nothing(text: str) -> None:
    verdict = judge(_prompt(), _completion(text))

    assert verdict.status is AnswerStatus.ABSTAINED
    assert verdict.warnings == ()
    assert not any(s["cited"] for s in verdict.sources)


@pytest.mark.parametrize(
    ("text", "done_reason", "mode", "k", "warnings"),
    [
        ("A partial answer", "length", AnswerMode.EXPLAIN, 3, ("cut", "no_citations")),
        ("Answer [1]. INSUFFICIENT_CONTEXT", "stop", AnswerMode.EXPLAIN, 3, ("misplaced_marker",)),
        ("See [7].", "stop", AnswerMode.EXPLAIN, 3, ("no_citations", "invalid_citations")),
        ("Nothing retrieved.", "stop", AnswerMode.EXPLAIN, 0, ("no_citations",)),
        ("Use f [1].", "stop", AnswerMode.CODE, 3, ("no_code_block",)),
        (
            "Like f [1]:\n```python\ndef g(:\n```",
            "stop",
            AnswerMode.CODE,
            3,
            ("python_unparsable",),
        ),
        ("Like f [1]:\n```python\ndef g():\n    return 1\n```", "stop", AnswerMode.CODE, 3, ()),
        ("INSUFFICIENT_CONTEXT cut", "length", AnswerMode.CODE, 3, ("cut",)),
    ],
)
def test_warnings_are_typed_and_ordered(
    text: str, done_reason: str, mode: AnswerMode, k: int, warnings: tuple[str, ...]
) -> None:
    verdict = judge(_prompt(k, mode), _completion(text, done_reason))

    assert verdict.warnings == tuple(VerdictWarning(w) for w in warnings)
    assert verdict.complete is (done_reason == "stop")


def test_the_verdict_is_pure_silent_and_safe_to_repr(caplog: pytest.LogCaptureFixture) -> None:
    text = f"It uses {SENTINEL} [1].\n```python\nprint('{SENTINEL}')\n```"
    caplog.set_level(logging.DEBUG)

    verdict = judge(_prompt(), _completion(text))
    again = judge(_prompt(), _completion(text))

    assert verdict == again
    assert caplog.records == []
    assert SENTINEL not in repr(verdict)
    assert SENTINEL not in repr(split_code(text)[1])
