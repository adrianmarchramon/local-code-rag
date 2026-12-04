"""Phase 6, B4: honest labels, plain-text sources and fixed texts (pure functions)."""

from __future__ import annotations

import pytest
from api_client import Result, Source, parse_result
from chat_render import (
    ABSTAINED,
    EXPERIMENTAL,
    INCOMPLETE,
    UNKNOWN_ERROR,
    UNVERIFIED,
    error_text,
    labels,
    progress_text,
    source_lines,
    status_lines,
    warning_texts,
)
from ui_support import result, source


def _result(**kwargs: object) -> Result:
    return parse_result(result(**kwargs))  # type: ignore[arg-type]  # test payload builder


def _kinds(mode: str, res: Result | None, cut: bool = False) -> list[str]:
    return [label.kind for label in labels(mode, res, cut=cut)]


def test_a_clean_explain_answer_has_no_label() -> None:
    assert _kinds("explain", _result()) == []


def test_code_mode_is_always_experimental() -> None:
    assert _kinds("code", _result(mode="code")) == ["experimental"]
    assert labels("code", _result(), cut=False)[0].text == EXPERIMENTAL


def test_any_warning_makes_it_unverified_and_cut_incomplete() -> None:
    assert _kinds("explain", _result(warnings=["no_citations"])) == ["unverified"]
    assert _kinds("explain", _result(warnings=["cut"], complete=False)) == [
        "unverified",
        "incomplete",
    ]
    assert _kinds("explain", _result(), cut=True) == ["incomplete"]
    assert _kinds("explain", None, cut=True) == ["incomplete"]


def test_an_abstention_is_information() -> None:
    found = labels("explain", _result(status="abstained", sources=[]), cut=False)
    assert [(label.kind, label.text) for label in found] == [("abstained", ABSTAINED)]


def test_label_texts_are_fixed() -> None:
    texts = {
        label.text for label in labels("code", _result(warnings=["cut"], complete=False), cut=True)
    }
    assert texts == {EXPERIMENTAL, UNVERIFIED, INCOMPLETE}


@pytest.mark.parametrize(
    ("path", "symbol"),
    [
        ("pkg/`code` span.py", "x`y"),
        ("pkg/![img](http://203.0.113.10/x.png).py", "![a](http://203.0.113.10/b)"),
        ("pkg/<script>alert(1)</script>.py", "<b>bold</b>"),
        ("pkg/line\nbreak.py", "sym\x1b[31m"),
        ("pkg/[1]: http://203.0.113.10.py", None),
    ],
)
def test_hostile_paths_and_symbols_stay_literal_on_one_line(path: str, symbol: str | None) -> None:
    (line,) = source_lines([Source(1, path, symbol, 3, 9, 0.5, False)])

    assert "\n" not in line
    assert "\x1b" not in line
    assert line.startswith("[1] not cited  ")
    assert line.endswith("lines 3-9")
    assert path.replace("\n", "\\x0a") in line


def test_sources_come_from_the_structured_list_in_order() -> None:
    lines = source_lines(_result(sources=[source(1), source(2, cited=False, symbol=None)]).sources)
    assert [line.split()[0] for line in lines] == ["[1]", "[2]"]
    assert "not cited" in lines[1]


def test_warning_and_error_texts_never_echo_unknown_values() -> None:
    assert warning_texts(_result(warnings=["cut", "SENTINEL_w"])) == [
        "The answer hit the output limit.",
        "The checks raised a warning.",
    ]
    assert error_text("SENTINEL_e") == UNKNOWN_ERROR
    assert "SENTINEL" not in error_text("QUEUE_FULL")


def test_progress_and_status_texts() -> None:
    assert progress_text("starting", 3.7, 2) == "Waiting: 2 questions ahead (3 s)."
    assert progress_text("retrieving", 0, 0).startswith("Searching")
    assert progress_text("generating", 75.2, 0).endswith("(75 s).")
    assert status_lines("m", "vector", "abcd1234", 5, False)[2].endswith("OUT OF DATE)")


def test_a_snippet_without_a_symbol_shows_a_fixed_label_never_none_or_blank() -> None:
    (line,) = source_lines([Source(2, "config/app.toml", None, 1, 4, None, False)])

    assert line == "[2] not cited  config/app.toml  (no symbol)  lines 1-4"
    assert "None" not in line
    assert "null" not in line


def test_the_panel_title_says_seen_and_cited_never_verified() -> None:
    from chat_render import CITED_NOTE, sources_title

    seen = [Source(1, "a.py", "f", 1, 2, None, False), Source(2, "b.py", None, 3, 4, None, False)]
    title = sources_title(seen)

    assert title == "What the model saw: 2 snippets, 0 cited"
    for text in (title, CITED_NOTE):
        assert not any(
            w in text.lower() for w in ("verified", "proof", "proves", "source of truth")
        )
    assert "does not prove" in CITED_NOTE


def test_a_ten_thousand_character_path_and_symbol_stay_inert() -> None:
    path, symbol = "p/" + "`![x](http://203.0.113.10/a)<img src=x>" * 250, "s" * 10_000
    (line,) = source_lines([Source(1, path, symbol, 1, 1, None, True)])

    assert "\n" not in line
    assert line.startswith("[1] cited")
    assert path in line
    assert symbol in line
