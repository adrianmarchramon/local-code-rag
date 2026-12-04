"""Phase 6, B8 (Step 7): one chat session of five questions under AppTest (fake API, no network).

The order of the history, the independence of each question (its request carries that question
only), the experimental, abstained and incomplete labels, a refusal in the middle, the clear
button, no persistence across sessions and an answer interrupted by a re-run.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import api_client
import chat_render as render
import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from ui_support import answered, api, ndjson

APP = Path(__file__).resolve().parents[1] / "ui" / "app.py"
QUESTIONS = (
    "Q1 how is celsius converted?",
    "Q2 which broker is used?",
    "Q3 write a kelvin helper",
    "Q4 explain the thermometer",
    "Q5 one more",
)
REPLIES: dict[str, bytes | int] = {
    QUESTIONS[0]: answered("It adds 273.15 [1]."),
    QUESTIONS[1]: answered("**Not found in the indexed code.** x", status="abstained", sources=[]),
    QUESTIONS[2]: answered("def k(c): return c + 273.15 [1]", mode="code"),
    QUESTIONS[3]: ndjson({"event": "queued", "position": 0}, {"event": "token", "text": "It"}),
    QUESTIONS[4]: 429,
}


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[list[dict[str, Any]]]:
    """The fake API answers by question; every /ask body is recorded."""
    bodies: list[dict[str, Any]] = []

    def ask(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        reply = REPLIES[body["question"]]
        if isinstance(reply, int):
            return httpx.Response(
                reply, json={"code": "QUEUE_FULL", "exit_code": None, "message": "x"}
            )
        return httpx.Response(200, content=reply, headers={"content-type": "application/x-ndjson"})

    class Client(api_client.ApiClient):
        def __init__(self, base_url: str) -> None:
            super().__init__(base_url, transport=api(ask))

    monkeypatch.setattr(api_client, "ApiClient", Client)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    st.cache_resource.clear()
    yield bodies
    st.cache_resource.clear()


def _values(elements: Any) -> list[str]:
    return [str(e.value) for e in elements]


def test_five_questions_in_one_session(session: list[dict[str, Any]], tmp_path: Path) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()
    for question in QUESTIONS:
        mode = "code" if question.startswith("Q3") else "explain"
        app.sidebar.radio[0].set_value(mode).run()
        app.chat_input[0].set_value(question).run()
        assert not app.exception

    messages = app.session_state["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"] * 5
    assert [m["text"] for m in messages if m["role"] == "user"] == list(QUESTIONS)
    assert [b["question"] for b in session] == list(QUESTIONS)
    for body, question in zip(session, QUESTIONS, strict=True):  # each request is that question
        assert set(body) <= {"question", "mode", "language", "file_path", "directory"}
        assert not any(other in json.dumps(body) for other in QUESTIONS if other != question)
    assert [b["mode"] for b in session] == ["explain", "explain", "code", "explain", "explain"]
    answers = messages[1::2]
    assert answers[0]["result"].status == "answered"
    assert answers[1]["result"].status == "abstained"
    assert answers[2]["mode"] == "code"
    assert (answers[3]["result"], answers[3]["cut"]) == (None, True)
    assert (answers[4]["result"], answers[4]["error"]) == (None, "QUEUE_FULL")
    assert render.ABSTAINED in _values(app.info)
    warnings = _values(app.warning)
    assert any(w.startswith("Experimental") for w in warnings)
    assert any(w.startswith("Incomplete") for w in warnings)
    assert render.error_text("QUEUE_FULL") in _values(app.error)
    assert render.INTERRUPTED not in _values(app.caption)
    assert not [p for p in (tmp_path / "home").rglob("*") if p.is_file()]  # nothing on disk

    app.sidebar.button[0].click().run()
    assert app.session_state["messages"] == []
    assert len(app.chat_message) == 0

    fresh = AppTest.from_file(str(APP), default_timeout=30)
    fresh.run()
    assert fresh.session_state["messages"] == []  # no persistence across sessions


def test_an_answer_stopped_by_a_rerun_says_so(session: list[dict[str, Any]]) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()
    app.session_state["messages"] = [
        {"role": "user", "text": QUESTIONS[0]},  # a re-run stopped its answer
        {"role": "user", "text": QUESTIONS[1]},
        {"role": "assistant", "mode": "explain", "result": None, "partial": "", "cut": False,
         "error": "QUEUE_FULL"},
    ]  # fmt: skip
    app.run()

    assert not app.exception
    assert _values(app.caption).count(render.INTERRUPTED) == 1
    assert len(app.chat_message) == 3
    assert session == []  # rendering the history sends nothing
