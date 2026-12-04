"""Phase 6, Step 6: the source chain, from the repository to the screen, checked end to end.

Loader -> chunker -> node metadata -> Chroma -> retrieval -> prompt (``SnippetRef``, ``[n]``)
-> ``judge`` (``Source``, ``cited``) -> ``Answer.sources`` -> ``to_response`` -> the ``final``
event -> the UI's client -> the UI's rendering. A synthetic repository (neutral names, a
module-level file, a configuration file, Markdown and a hostile file name), the real chunker
and Chroma with the fake embedder, a scripted fake LLM, the real ASGI app served by Uvicorn
on an ephemeral loopback port in a thread (real HTTP, under the network guard), the UI's real
client and ``AppTest``. No Ollama, no weights, never the corpus.

The convention under test (docs section 20): ``file_path`` is POSIX and relative to the
repository root; ``start_line``/``end_line`` are 1-based and inclusive, counted on ``\\n`` in
the decoded text (BOM removed, ``\\r\\n`` and ``\\r`` normalized, Phase 1 D5); the node text is
a literal slice of that text.
"""

from __future__ import annotations

import ast
import os
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import api_client
import pytest
import streamlit as st
import uvicorn
from api_support import make_app
from chat_render import NO_SYMBOL, source_lines, sources_title
from fake_llm import FakeLLM
from llama_index.core.schema import TextNode
from streamlit.testing.v1 import AppTest
from synthetic_generation_repo import IndexedRepo, index_repo

from src.generation.types import Prompt
from src.ingestion.content import normalize_newlines

APP = Path(__file__).resolve().parents[1] / "ui" / "app.py"
HOSTILE = "pkg/odd `name` ![x](http:evil) <img src=x>.py"
FILES = {
    "pkg/units/convert.py": (
        "import math\n\n\n"
        "def celsius_to_kelvin(value):\n"
        "    '''Convert a celsius value to kelvin.'''\n"
        "    return value + 273.15\n\n\n"
        "class Thermometer:\n"
        "    '''Reads a celsius value.'''\n\n"
        "    def read_kelvin(self, value):\n"
        "        return celsius_to_kelvin(value)\n"
    ),
    "pkg/settings.py": "OFFSET = 273.15\nUNITS = ('celsius', 'kelvin')\nDEFAULT = UNITS[0]\n",
    "config/app.toml": "[units]\nbase = 'celsius'\ntarget = 'kelvin'\n",
    "docs/guide.md": "# Guide\n\nThe celsius to kelvin conversion adds an offset.\n",
    "pkg/ledger.py": "def apply_entry(balance, entry):\n    return balance + entry.amount\n",
    HOSTILE: "def odd_celsius_kelvin_reader(value):\n    return value\n",
}
QUESTION = "How is a celsius value converted to kelvin?"
# One legend line of Phase 5's footer: the path in a code span whose fence outgrows its backticks.
LEGEND = re.compile(r"^- \[(\d+)\] (`+) ?(.*?) ?\2 \((cited|not cited)\)$", re.M)


def _reply(prompt: Prompt) -> str:
    """Cites [1] and [3] in prose; [2] appears only inside a code block (not a citation)."""
    third = " It is wrapped by a class [3]." if len(prompt.snippets) >= 3 else ""
    return f"It adds 273.15 [1].{third}\n\n```python\nvalue = values[2]  # [2]\n```\n"


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    yield from index_repo(tmp_path, monkeypatch, files=FILES)


@contextmanager
def served(app: Any) -> Iterator[str]:
    """The real app on 127.0.0.1:<ephemeral> in a thread (real HTTP; the guard stays on)."""
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=0, loop="asyncio", http="h11", ws="none",
            lifespan="on", log_config=None, access_log=False,
        )
    )  # fmt: skip
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not (server.started and server.servers) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started, "the loopback server did not start"
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=20)


def _decoded(root: Path, relative: str) -> str:
    """The file as the loader reads it: UTF-8, BOM removed, newlines normalized."""
    return normalize_newlines((root / relative).read_bytes().decode("utf-8-sig"))


def _line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _python_scope(text: str, start: int, end: int) -> str | None:
    """The innermost def/class (dotted) whose lines contain start..end, or None."""
    best: tuple[int, str] | None = None

    def walk(node: ast.AST, prefix: str) -> None:
        nonlocal best
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = f"{prefix}{child.name}"
                last = child.end_lineno or child.lineno
                if (
                    child.lineno <= start
                    and end <= last
                    and (best is None or child.lineno >= best[0])
                ):
                    best = (child.lineno, name)
                walk(child, f"{name}.")

    walk(ast.parse(text), "")
    return None if best is None else best[1]


def _ask(base: str) -> api_client.Result:
    events = list(api_client.ApiClient(base).ask(QUESTION, "explain", None))
    final = events[-1]
    assert isinstance(final, api_client.Finished), type(final).__name__
    tokens = "".join(e.text for e in events if isinstance(e, api_client.Token))
    assert tokens == final.result.answer
    return final.result


def test_every_hop_keeps_each_source_field_in_order(indexed: IndexedRepo) -> None:
    llm = FakeLLM([_reply])
    with served(make_app(indexed, llm)) as base:
        result = _ask(base)

    prompt = llm.prompts[-1]
    nodes = {node.node_id: node for node in indexed.nodes}
    assert len(prompt.snippets) == len(result.sources) >= 3
    for snippet, source in zip(prompt.snippets, result.sources, strict=True):
        # a. the screen's data == the final event == what the model saw == the node's metadata
        assert (source.n, source.file_path, source.symbol, source.start_line, source.end_line) == (
            snippet.n, snippet.file_path, snippet.symbol, snippet.start_line, snippet.end_line,
        )  # fmt: skip
        node = nodes[snippet.node_id]
        assert isinstance(node, TextNode)
        meta = node.metadata
        stored = (meta["file_path"], meta.get("symbol"), meta["start_line"], meta["end_line"])
        assert stored == (source.file_path, source.symbol, source.start_line, source.end_line)
        assert f"[{snippet.n}] file=" in prompt.user  # the [n] the model read
        # b. a repository-relative POSIX path to a real file
        assert not os.path.isabs(source.file_path)
        assert ".." not in Path(source.file_path).parts
        assert str(indexed.root) not in source.file_path
        assert (indexed.root / source.file_path).is_file()
        # c. lines: inside the file, and the node text is the literal slice they bound
        text = _decoded(indexed.root, source.file_path)
        assert 1 <= source.start_line <= source.end_line <= text.count("\n") + 1
        start, end = node.start_char_idx, node.end_char_idx
        assert start is not None
        assert end is not None
        assert node.text == text[start:end]
        assert (_line(text, start), _line(text, end - 1)) == (source.start_line, source.end_line)
        # d. the symbol is the def/class holding those lines (Python), else none at all
        if source.file_path.endswith(".py"):
            assert source.symbol == _python_scope(text, source.start_line, source.end_line)
        assert source.score is None  # the default vector mode has no public score
    assert [s.n for s in result.sources] == list(range(1, len(result.sources) + 1))
    # e. cited <=> [n] in the prose: [1] and [3]; [2] only inside a code block
    assert {s.n for s in result.sources if s.cited} == {1, 3}
    legend = [(m[0], m[2], m[3]) for m in LEGEND.findall(result.answer)]
    assert legend == [
        (
            str(s.n),
            f"{s.file_path}:{s.start_line}-{s.end_line}",
            "cited" if s.cited else "not cited",
        )
        for s in result.sources
    ]  # the footer's legend and the structured sources agree


def test_the_screen_shows_exactly_the_structured_sources(
    indexed: IndexedRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLLM([_reply])
    with served(make_app(indexed, llm)) as base:
        result = _ask(base)
        monkeypatch.setenv("API_URL", base)
        st.cache_resource.clear()
        app = AppTest.from_file(str(APP), default_timeout=60)
        app.run()
        app.chat_input[0].set_value(QUESTION).run()
        st.cache_resource.clear()

    assert not app.exception
    shown = [str(t.value) for t in app.text]
    expected = source_lines(result.sources)
    assert [line for line in shown if line.startswith("[")] == expected  # same order, same fields
    assert [e.label for e in app.expander] == [sources_title(result.sources)]
    markdown = " ".join(str(m.value) for m in app.markdown)
    for source in result.sources:
        assert f"  {source.file_path}  " not in markdown  # the panel never goes through Markdown
    assert any(NO_SYMBOL in line for line in expected)  # module-level, config or prose snippets
    assert all("None" not in line and "null" not in line for line in expected)


def test_an_abstention_lists_what_the_model_saw_and_cites_nothing(
    indexed: IndexedRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLLM(["INSUFFICIENT_CONTEXT: the snippets do not say."])
    with served(make_app(indexed, llm)) as base:
        result = _ask(base)
        monkeypatch.setenv("API_URL", base)
        st.cache_resource.clear()
        app = AppTest.from_file(str(APP), default_timeout=60)
        app.run()
        app.chat_input[0].set_value(QUESTION).run()
        st.cache_resource.clear()

    assert result.status == "abstained"
    assert result.sources
    assert not any(s.cited for s in result.sources)
    assert [e.label for e in app.expander] == [sources_title(result.sources)]
    assert sources_title(result.sources).endswith(", 0 cited")
    assert any(str(i.value).startswith("Not found in the indexed code") for i in app.info)


def test_a_hostile_file_name_stays_inert_on_the_way_to_the_screen(
    indexed: IndexedRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    question = "Which reader returns the odd celsius kelvin value?"
    with served(make_app(indexed, FakeLLM(["It returns it [1]."]))) as base:
        events = list(api_client.ApiClient(base).ask(question, "explain", None))
        monkeypatch.setenv("API_URL", base)
        st.cache_resource.clear()
        app = AppTest.from_file(str(APP), default_timeout=60)
        app.run()
        app.chat_input[0].set_value(question).run()
        st.cache_resource.clear()

    final = events[-1]
    assert isinstance(final, api_client.Finished)
    paths = [s.file_path for s in final.result.sources]
    assert HOSTILE in paths  # it reached the model and the client byte for byte
    shown = [str(t.value) for t in app.text]
    assert any(HOSTILE in line for line in shown)
    for block in (str(m.value) for m in app.markdown):
        for line in block.splitlines():
            if "![x](http:evil)" in line or "<img src=x>" in line:
                # only inside the footer's code span, where CommonMark renders it as literal text
                assert LEGEND.fullmatch(line), line
