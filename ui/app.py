"""Phase 6, Step 5: the chat UI (``make ui``: ``streamlit run ui/app.py`` on 127.0.0.1:8501).

A thin script over :mod:`api_client` (HTTP) and :mod:`chat_render` (pure presentation); it
never imports ``src``: limits, modes and languages come from ``GET /info``. Under
``streamlit run`` the script's directory is first on ``sys.path``, so its siblings are imported
by name (pytest and mypy see ``ui/`` the same way).

The conversation lives in ``st.session_state`` only: never written to disk, never logged.
Every question is independent (the API keeps no memory), and the page says so.
"""

from __future__ import annotations

import time
from typing import Any

import api_client as api
import chat_render as render
import streamlit as st

ANY_LANGUAGE = "(any)"
MODE_NAMES = {"explain": "Explain", "code": "Code (experimental)"}


@st.cache_resource
def _client() -> api.ApiClient:
    return api.ApiClient(api.api_url_from_env())


def _show_assistant(entry: dict[str, Any]) -> None:
    result: api.Result | None = entry["result"]
    if entry["error"] is not None:
        st.error(render.error_text(entry["error"]))
    if result is not None:
        st.markdown(result.answer, unsafe_allow_html=False)
    elif entry["partial"]:
        st.markdown(entry["partial"], unsafe_allow_html=False)
    if result is None and not entry["partial"] and not entry["cut"]:
        return  # refused before any answer: the error says everything
    for label in render.labels(entry["mode"], result, cut=entry["cut"]):
        if label.kind == "abstained":
            st.info(label.text)
        else:
            st.warning(label.text)
    if entry["cut"] and result is None:
        st.caption(render.CUT_NOTICE)
    if result is not None:
        for text in render.warning_texts(result):
            st.caption(text)
        with st.expander(render.sources_title(result.sources)):
            st.caption(render.CITED_NOTE)
            for line in render.source_lines(result.sources):
                st.text(line)


def _ask(client: api.ApiClient, question: str, mode: str, language: str | None) -> dict[str, Any]:
    st.caption(render.FIRST_WORDS)
    progress = st.empty()
    body = st.empty()
    started = time.monotonic()
    stage, position = "starting", 0
    pieces: list[str] = []
    result: api.Result | None = None
    cut = False
    error: str | None = None
    try:
        for event in client.ask(question, mode, language):
            if isinstance(event, api.Queued):
                position = event.position
            elif isinstance(event, api.Stage):
                stage, position = event.name, 0
            elif isinstance(event, api.Token):
                pieces.append(event.text)
                body.markdown("".join(pieces), unsafe_allow_html=False)
            elif isinstance(event, api.Finished):
                result = event.result
            elif isinstance(event, api.Failed):
                error = event.code
                cut = bool(pieces)
            elif isinstance(event, api.Cut):
                cut = True
            progress.text(render.progress_text(stage, time.monotonic() - started, position))
    except api.ApiRefusedError as refused:
        error = refused.code
    except api.ApiUnavailableError:
        error = "UNAVAILABLE"
    progress.empty()
    body.empty()
    entry = {
        "role": "assistant",
        "mode": mode,
        "result": result,
        "partial": "".join(pieces),
        "cut": cut,
        "error": error,
    }
    _show_assistant(entry)
    return entry


def main() -> None:
    st.set_page_config(page_title="Code assistant (local)")
    st.title("Code assistant (local)")
    st.caption(render.INDEPENDENT)
    try:
        client = _client()
        info = client.info()
    except api.ApiConfigError:
        st.error(
            "API_URL is not valid: it must be a loopback address such as http://127.0.0.1:8000."
        )
        st.stop()
    except api.ApiUnavailableError:
        st.error(render.UNAVAILABLE)
        st.stop()
    except api.ApiRefusedError as refused:
        st.error(render.error_text(refused.code))
        st.stop()
    messages: list[dict[str, Any]] = st.session_state.setdefault("messages", [])
    with st.sidebar:
        mode = st.radio(
            "Mode", list(info.modes), format_func=lambda m: MODE_NAMES.get(m, m), key="mode"
        )
        language = st.selectbox("Code language", [ANY_LANGUAGE, *info.languages], key="language")
        st.subheader("Service")
        for line in render.status_lines(
            info.model,
            info.retrieval_mode,
            info.index_generation,
            info.index_nodes,
            info.index_current,
        ):
            st.text(line)
        if st.button("Clear the conversation"):
            messages.clear()
            st.rerun()
    for index, message in enumerate(messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.text(message["text"])
                answered = index + 1 < len(messages) and messages[index + 1]["role"] != "user"
                if not answered:  # a re-run stopped its answer: the stream was closed
                    st.caption(render.INTERRUPTED)
            else:
                _show_assistant(message)
    question = st.chat_input("Ask about the indexed code", max_chars=info.max_question_chars)
    if question:
        messages.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            chosen = None if language == ANY_LANGUAGE else language
            messages.append(_ask(client, question, str(mode), chosen))


main()
