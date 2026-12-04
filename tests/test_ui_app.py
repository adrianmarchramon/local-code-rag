"""Phase 6, B4: the chat script under Streamlit's AppTest with a fake API (no network)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import api_client
import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from ui_support import answered, api, ndjson, source

APP = Path(__file__).resolve().parents[1] / "ui" / "app.py"
SENTINEL = "SENTINEL_app_3a8"


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Point the app's client at a MockTransport chosen by each test."""
    transport: dict[str, httpx.BaseTransport] = {"value": api()}

    class Client(api_client.ApiClient):
        def __init__(self, base_url: str, *, transport_: object = None) -> None:
            super().__init__(base_url, transport=transport["value"])

    monkeypatch.setattr(api_client, "ApiClient", Client)
    st.cache_resource.clear()
    yield transport
    st.cache_resource.clear()


def _run(question: str | None = None, *, mode: str | None = None) -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()
    if mode is not None:
        app.sidebar.radio[0].set_value(mode).run()
    if question is not None:
        app.chat_input[0].set_value(question).run()
    assert not app.exception
    return app


def _values(elements: Any) -> list[str]:
    return [str(e.value) for e in elements]


def test_the_page_states_its_limits_and_offers_the_modes(fake_api: Any) -> None:
    app = _run()

    assert _values(app.title) == ["Code assistant (local)"]
    assert any("does not remember" in c for c in _values(app.caption))
    assert app.sidebar.radio[0].options == ["Explain", "Code (experimental)"]
    assert app.sidebar.selectbox[0].options == ["(any)", "markdown", "python"]
    assert "Index: abcd1234 (5 chunks, current)" in _values(app.sidebar.text)


def test_an_answer_shows_its_text_and_its_structured_sources(fake_api: Any) -> None:
    app = _run(SENTINEL)

    assert SENTINEL in _values(app.text)  # the question, as plain text
    assert SENTINEL not in " ".join(_values(app.markdown))  # never as Markdown
    assert "It adds 273.15 [1]." in _values(app.markdown)
    assert [e.label for e in app.expander] == ["What the model saw: 1 snippet, 1 cited"]
    assert any(
        c.startswith("Listed: every snippet the model was shown.") for c in _values(app.caption)
    )
    assert any(v.startswith("[1] cited") for v in _values(app.text))
    assert _values(app.warning) == []


def test_code_mode_answers_are_labelled_experimental(fake_api: Any) -> None:
    fake_api["value"] = api(answered(mode="code"))
    app = _run("write it", mode="Code (experimental)")

    assert any(w.startswith("Experimental") for w in _values(app.warning))


def test_warnings_make_the_answer_unverified_and_incomplete(fake_api: Any) -> None:
    fake_api["value"] = api(answered(warnings=["cut", "no_citations"], complete=False))
    app = _run("q")

    warnings = _values(app.warning)
    assert any(w.startswith("Unverified") for w in warnings)
    assert any(w.startswith("Incomplete") for w in warnings)
    assert "The answer hit the output limit." in _values(app.caption)


def test_an_abstention_is_shown_as_information(fake_api: Any) -> None:
    fake_api["value"] = api(
        answered("**Not found in the indexed code.** x", status="abstained", sources=[])
    )
    app = _run("q")

    assert any(i.startswith("Not found") for i in _values(app.info))
    assert _values(app.error) == []


def test_a_cut_stream_is_marked_incomplete(fake_api: Any) -> None:
    fake_api["value"] = api(
        ndjson({"event": "queued", "position": 0}, {"event": "token", "text": "It"})
    )
    app = _run("q")

    assert any(w.startswith("Incomplete") for w in _values(app.warning))
    assert "The connection ended before the answer was complete." in _values(app.caption)


@pytest.mark.parametrize(
    ("status", "code", "text"),
    [
        (429, "QUEUE_FULL", "The assistant is busy and its queue is full. Try again in a moment."),
        (503, "INDEXING", "The index is being rebuilt. Try again in a moment."),
        (
            422,
            "CONTEXT_BUDGET",
            "The question is too long, or the snippets do not fit the context.",
        ),
        (500, "SOMETHING_NEW", "The assistant could not answer this question."),
    ],
)
def test_refusals_show_a_fixed_text_never_the_body(
    fake_api: Any, status: int, code: str, text: str
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"code": code, "exit_code": None, "message": SENTINEL})

    fake_api["value"] = api(refuse)
    app = _run("q")

    assert _values(app.error) == [text]
    assert SENTINEL not in str(app)


def test_an_api_that_is_down_is_said_plainly(fake_api: Any) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    fake_api["value"] = httpx.MockTransport(down)
    app = _run()

    assert _values(app.error) == ["The API is not reachable. Start it with `make api`."]


def test_hostile_paths_in_sources_are_plain_text(fake_api: Any) -> None:
    hostile = "pkg/![x](http://203.0.113.10/a.png)`.py"
    fake_api["value"] = api(answered(sources=[source(path=hostile, symbol="`s`")]))
    app = _run("q")

    assert any(hostile in t for t in _values(app.text))
    assert not any(hostile in m for m in _values(app.markdown))


def test_the_clear_button_empties_the_conversation(fake_api: Any) -> None:
    app = _run("first")
    assert len(app.chat_message) == 2

    app.sidebar.button[0].click().run()

    assert len(app.chat_message) == 0
