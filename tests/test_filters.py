"""Phase 4, Step 4: one metadata filter for both branches (synthetic repository, fake embedder).

The property that matters: for every filter, the node IDs Chroma returns with it (``top_k``
= every node) are exactly the IDs the lexical predicate keeps, and the filtered top-20 equals
an exact filtered cosine kNN. Root files, nested directories, a sibling prefix
(``src/api`` vs ``src/api_v2``) and two languages make the edges visible.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from io import StringIO
from pathlib import Path

import pytest
from fake_embedding import FakeEmbedding
from llama_index.core.schema import BaseNode
from retrieval_oracle import disagreements, exact_ranking

from src import config
from src.errors import InvalidQueryError
from src.indexing import loading
from src.indexing import search as search_module
from src.indexing.build_index import (
    ExitCode,
    build_index_with_report,
    exit_code_for,
    load_index_with_report,
)
from src.indexing.search import search
from src.indexing.vector_store import ChromaIndexStore
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_repository
from src.ingestion.rules import IngestionRules
from src.retrieval.bm25 import BM25Index
from src.retrieval.filters import (
    Catalog,
    ResolvedFilter,
    RetrievalFilter,
    node_ids_accepted,
    normalize_path,
    resolve,
    with_language,
)

LANGUAGES = frozenset(IngestionRules().languages)
SENTINEL = "sentinel_dir_value_91"


def _files() -> dict[str, str]:
    files = {
        "README.md": "# Readme\n\nHow the service starts.\n",
        "setup.py": "def setup_package(name):\n    return name\n",
        "src/core.py": "def core_task(value):\n    return value + 1\n",
        "src/api/handlers.py": "def handle_request(req):\n    return req.body\n",
        "src/api/v1/routes.py": "def route_v1(path):\n    return path\n",
        "src/api_v2/routes.py": "def route_v2(path):\n    return path.upper()\n",
        "docs/guide.md": "# Guide\n\nHow requests are handled.\n\n## Routes\n\nVersion one.\n",
        "docs/sub/deep.md": "# Deep\n\nNested documentation about routes.\n",
    }
    for i in range(6):
        files[f"src/api/v1/m{i}.py"] = (
            f"def task_{i}(value):\n    return value * {i}\n\n\n"
            f"def helper_{i}(items):\n    return [x for x in items if x > {i}]\n"
        )
    for i in range(3):
        files[f"docs/sub/p{i}.md"] = f"# Page {i}\n\nRoutes and handlers, part {i}.\n"
    return files


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    for relative, text in _files().items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    return root, rules


@pytest.fixture
def loaded(
    tmp_path: Path, repo: tuple[Path, Path]
) -> Iterator[tuple[loading.LoadResult, list[BaseNode]]]:
    root, rules = repo
    store = ChromaIndexStore(tmp_path / "vs", "code")
    build_index_with_report(root, store, FakeEmbedding(), rules_file=rules)
    nodes = list(chunk_documents(load_repository(root, rules_file=rules)))
    result = load_index_with_report(
        nodes, vector_store=store, embed_model=FakeEmbedding(), repo_path=root
    )
    yield result, nodes
    result.close()


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [("src/api", "src/api"), ("./src/api/", "src/api"), ("././docs", "docs"), (".", ""), ("", "")],
)
def test_paths_are_normalized_lexically(raw: str, normalized: str) -> None:
    assert normalize_path(raw, "directory") == normalized


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("/etc", "not absolute"),
        ("src/../etc", r"'\.\.'"),
        ("src//api", "empty segments"),
        ("src\\api", "separator"),
    ],
)
def test_unsafe_paths_are_usage_errors(raw: str, match: str) -> None:
    with pytest.raises(InvalidQueryError, match=match):
        normalize_path(raw, "directory")


def _catalog() -> Catalog:
    return Catalog(
        {
            "README.md": ("", "markdown"),
            "src/api/handlers.py": ("src/api", "python"),
            "src/api/v1/routes.py": ("src/api/v1", "python"),
            "src/api_v2/routes.py": ("src/api_v2", "python"),
            "docs/guide.md": ("docs", "markdown"),
        }
    )


def test_a_directory_covers_its_subdirectories_by_segments_never_a_sibling_prefix() -> None:
    resolved = resolve(RetrievalFilter(directory="src/api"), _catalog(), LANGUAGES)

    assert resolved.directories == ("src/api", "src/api/v1")
    assert resolved.accepts({"directory": "src/api/v1", "language": "python", "file_path": "x"})
    assert not resolved.accepts({"directory": "src/api_v2", "language": "python", "file_path": "x"})


def test_the_root_does_not_restrict_and_unknowns_are_usage_errors() -> None:
    assert resolve(RetrievalFilter(directory="."), _catalog(), LANGUAGES).directories is None
    with pytest.raises(InvalidQueryError, match="not a directory of the index"):
        resolve(RetrievalFilter(directory="nowhere"), _catalog(), LANGUAGES)
    with pytest.raises(InvalidQueryError, match="not a file of the index"):
        resolve(RetrievalFilter(file_path="src/missing.py"), _catalog(), LANGUAGES)
    with pytest.raises(InvalidQueryError, match="Unknown language"):
        resolve(RetrievalFilter(language="klingon"), _catalog(), LANGUAGES)


def test_known_values_that_match_nothing_resolve_to_an_empty_result() -> None:
    absent = resolve(RetrievalFilter(language="yaml"), _catalog(), LANGUAGES)
    disjoint = resolve(
        RetrievalFilter(file_path="docs/guide.md", directory="src"), _catalog(), LANGUAGES
    )

    assert absent.matches_nothing
    assert disjoint.matches_nothing
    assert not absent.accepts({"language": "yaml", "file_path": "x", "directory": ""})


def test_the_store_filter_is_eq_and_in_combined_with_and_never_an_empty_in() -> None:
    resolved = resolve(
        RetrievalFilter(language="python", directory="src/api"), _catalog(), LANGUAGES
    )
    filters = resolved.metadata_filters()

    assert filters is not None
    assert filters.condition == "and"
    assert [(f.key, f.operator.value, f.value) for f in filters.filters] == [  # type: ignore[union-attr]
        ("language", "==", "python"),
        ("directory", "in", ["src/api", "src/api/v1"]),
    ]
    assert resolve(RetrievalFilter(), _catalog(), LANGUAGES).metadata_filters() is None
    assert resolved.active == ("language", "directory")


def test_language_and_a_filter_merge_and_must_agree() -> None:
    base = resolve(RetrievalFilter(directory="src"), _catalog(), LANGUAGES)

    assert with_language(base, "python").language == "python"
    assert with_language(base, None) is base
    with pytest.raises(InvalidQueryError, match="disagree"):
        with_language(ResolvedFilter("markdown", None, None, False), "python")


FILTERS = [
    RetrievalFilter(),
    RetrievalFilter(language="python"),
    RetrievalFilter(language="markdown"),
    RetrievalFilter(file_path="src/api/handlers.py"),
    RetrievalFilter(directory="src/api"),
    RetrievalFilter(directory="src"),
    RetrievalFilter(directory="docs"),
    RetrievalFilter(directory="."),
    RetrievalFilter(language="python", directory="src/api"),
    RetrievalFilter(language="markdown", directory="src"),
    RetrievalFilter(file_path="docs/guide.md", directory="docs"),
]


@pytest.mark.parametrize("requested", FILTERS, ids=[repr(f) for f in FILTERS])
def test_chroma_returns_exactly_what_the_predicate_keeps(
    loaded: tuple[loading.LoadResult, list[BaseNode]], requested: RetrievalFilter
) -> None:
    result, nodes = loaded
    resolved = resolve(requested, Catalog.from_nodes(nodes), LANGUAGES)
    total = len(nodes)

    hits = search(result.index, "routes handlers value", top_k=total, where=resolved)

    assert {h.node_id for h in hits} == set(node_ids_accepted(nodes, resolved))


@pytest.mark.parametrize("requested", FILTERS, ids=[repr(f) for f in FILTERS])
def test_bm25_keeps_exactly_what_chroma_and_the_predicate_keep(
    loaded: tuple[loading.LoadResult, list[BaseNode]], requested: RetrievalFilter
) -> None:
    """Step 4, lexical part: one resolved filter, the same node set in both branches."""
    result, nodes = loaded
    resolved = resolve(requested, Catalog.from_nodes(nodes), LANGUAGES)
    every = "python markdown"  # each BM25 document holds its language value, so all score

    lexical = BM25Index.build(nodes).search(every, top_k=len(nodes), where=resolved)
    dense = search(result.index, "routes handlers value", top_k=len(nodes), where=resolved)

    accepted = set(node_ids_accepted(nodes, resolved))
    assert {h.node_id for h in lexical} == accepted
    assert {h.node_id for h in dense} == accepted


@pytest.mark.parametrize("requested", FILTERS[1:7], ids=[repr(f) for f in FILTERS[1:7]])
def test_the_filtered_top_20_equals_an_exact_filtered_knn(
    loaded: tuple[loading.LoadResult, list[BaseNode]], requested: RetrievalFilter
) -> None:
    result, nodes = loaded
    resolved = resolve(requested, Catalog.from_nodes(nodes), LANGUAGES)
    entries = [(n, v) for n, v in result._generation.entries() if resolved.accepts(n.metadata)]
    query = "routes handlers value"
    exact = exact_ranking(entries, FakeEmbedding().get_query_embedding(query), 20)

    hits = search(result.index, query, top_k=20, where=resolved)

    assert disagreements(exact, [(h.node_id, h.cosine or 0.0, h.score or 0.0) for h in hits]) == []


def test_an_empty_filter_returns_nothing_without_embedding_or_querying(
    loaded: tuple[loading.LoadResult, list[BaseNode]],
) -> None:
    result, nodes = loaded
    resolved = resolve(RetrievalFilter(language="yaml"), Catalog.from_nodes(nodes), LANGUAGES)
    embedder = result.index._embed_model
    assert isinstance(embedder, FakeEmbedding)
    before = embedder.texts_embedded

    assert search(result.index, "anything", top_k=5, where=resolved) == ()
    assert embedder.texts_embedded == before


def test_logs_name_the_active_filters_never_their_values(
    loaded: tuple[loading.LoadResult, list[BaseNode]], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    result, _ = loaded
    resolved = ResolvedFilter(None, None, (SENTINEL,), False)

    search(result.index, "anything", top_k=3, where=resolved)

    assert "search.done" in caplog.text
    assert SENTINEL not in caplog.text


def test_filter_errors_exit_with_2_even_after_the_index_is_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repo: tuple[Path, Path]
) -> None:
    root, rules = repo
    store = ChromaIndexStore(tmp_path / "vs2", "code")
    build_index_with_report(root, store, FakeEmbedding(), rules_file=rules)
    monkeypatch.setattr(config, "VECTOR_STORE_DIR", tmp_path / "vs2")
    monkeypatch.setattr(loading, "get_embedding_model", FakeEmbedding)

    def failing(*args: object, **kwargs: object) -> tuple[()]:
        raise InvalidQueryError("directory is not a directory of the index.")

    monkeypatch.setattr(search_module, "search", failing)
    out = StringIO()

    code = search_module.main(
        ["routes", "--repo", str(root), "--rules-file", str(rules)], stdout=out
    )

    assert code == 2
    assert exit_code_for(InvalidQueryError("x")) is ExitCode.USAGE
    assert int(ExitCode.USAGE) == 2
    assert "directory is not a directory of the index" in out.getvalue()
