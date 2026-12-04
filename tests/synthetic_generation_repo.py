"""A synthetic repository indexed with the fake embedder, for the Phase 5 pipeline tests.

Neutral names and distractors: the answer to "how is a celsius value converted to kelvin"
lives in ``src/units/convert.py`` only; ``display.py`` shares its vocabulary, ``ledger.py``
and ``notes.md`` do not, and ``archive.py`` is too large for a small context budget (so the
budget omits it). A real temporary Chroma store, :class:`FakeEmbedding` and the ``vector``
mode (the frozen one): no Ollama, no network, never the corpus.

Not a test module (pytest does not collect it).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
from fake_embedding import FakeEmbedding
from llama_index.core.schema import BaseNode

from src import config
from src.generation.types import GenerationSettings, ModeLimits, Prompt
from src.indexing import loading
from src.indexing.build_index import build_index_with_report
from src.indexing.loading import LoadResult, load_index_with_report
from src.indexing.vector_store import ChromaIndexStore
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_repository
from src.retrieval import retriever as retriever_module

TARGET = "src/units/convert.py"
OMITTED = "src/storage/archive.py"
QUESTION = "how is a celsius value converted to kelvin"
FILES = {
    TARGET: (
        "def celsius_to_kelvin(value):\n"
        "    '''Convert a celsius value to kelvin.'''\n"
        "    return value + 273.15\n"
    ),
    "src/units/display.py": (
        "def format_temperature(value, unit):\n"
        "    '''Format a temperature value for display.'''\n"
        "    return f'{value:.1f} {unit}'\n"
    ),
    "src/storage/ledger.py": (
        "def apply_entry(balance, entry):\n"
        "    '''Apply one ledger entry to a balance.'''\n"
        "    return balance + entry.amount\n"
    ),
    OMITTED: "def archive_rows(rows):\n"
    + "".join(f"    rows.append('celsius kelvin value row {i:04d} archived')\n" for i in range(24))
    + "    return rows\n",
    "docs/notes.md": "# Notes\n\nDeployment uses a blue-green switch behind the balancer.\n",
}
# The archive is one chunk (about 1,400 characters, under the 1,500 cap) of about 480
# estimated tokens: it cannot fit a 400-token budget; the other four (about 220) can. With
# five chunks and RERANK_TOP_N 5, all of them are retrieved.
SMALL_BUDGET = GenerationSettings(
    "fake-llm",
    16384,
    42,
    400,
    3.0,
    2000,
    ModeLimits(384, 360.0, 600.0),
    ModeLimits(768, 480.0, 900.0),
)


@dataclass
class IndexedRepo:
    root: Path
    rules: Path
    nodes: list[BaseNode]
    loaded: LoadResult


def index_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    head: str | None = None,
    files: Mapping[str, str | bytes] | None = None,
) -> Iterator[IndexedRepo]:
    """Write, index and load the repository (a generator for a pytest fixture); ``head``
    writes a detached ``.git/HEAD`` first, so the index records that commit."""
    root = tmp_path / "repo"
    for relative, text in (FILES if files is None else files).items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            (root / relative).write_bytes(text)  # raw bytes: line endings, BOM (Phase 6, B6)
        else:
            (root / relative).write_text(text, encoding="utf-8")
    if head is not None:
        (root / ".git").mkdir()
        (root / ".git" / "HEAD").write_text(head + "\n", encoding="ascii")
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    build_index_with_report(
        root, ChromaIndexStore(tmp_path / "vs", "code"), FakeEmbedding(), rules_file=rules
    )
    monkeypatch.setattr(config, "VECTOR_STORE_DIR", tmp_path / "vs")
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "vector")
    monkeypatch.setattr(loading, "get_embedding_model", FakeEmbedding)
    retriever_module.reset()
    nodes = chunk_documents(load_repository(root, rules_file=rules))
    loaded = load_index_with_report(nodes, repo_path=root)
    try:
        yield IndexedRepo(root, rules, nodes, loaded)
    finally:
        loaded.close()
        retriever_module.reset()


def n_of(prompt: Prompt, file_path: str) -> int:
    """The ``[n]`` the model sees for ``file_path`` (it must be in the prompt)."""
    (n,) = [s.n for s in prompt.snippets if s.file_path == file_path]
    return n
