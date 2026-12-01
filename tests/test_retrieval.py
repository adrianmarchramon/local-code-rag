"""Phase 4: the complete retriever (Steps 5 and 7), hermetic.

A real Chroma store in ``tmp_path``, the fake embedder and the fake reranker (no Ollama, no
weights, no network). The synthetic repository has neutral names and distractors that share
words with the queries. Spies count builds, loads and calls, so a regression to "build per
query" or "silent fallback" fails here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from fake_embedding import FakeEmbedding
from fake_reranker import FakeReranker
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode, TextNode

from src import config
from src.errors import (
    CandidateMismatchError,
    InvalidQueryError,
    RerankerUnavailableError,
)
from src.indexing import loading
from src.indexing.build_index import (
    ExitCode,
    build_index_with_report,
    exit_code_for,
    load_index_with_report,
)
from src.indexing.search import SearchHit, search
from src.indexing.vector_store import ChromaIndexStore
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_repository
from src.retrieval import retriever as retriever_module
from src.retrieval.bm25 import BM25Index, LexicalHit
from src.retrieval.filters import NO_FILTER, ResolvedFilter, RetrievalFilter
from src.retrieval.reranker import Reranker
from src.retrieval.retriever import (
    Mode,
    RerankerSlot,
    RetrievalPipeline,
    RetrievalSettings,
    RetrieverCache,
    build_retriever,
    retrieve,
    retrieve_with_report,
    verify_identity,
)

FILES = {
    "src/session/checks.py": (
        "def confirm_session_key(raw_key, secret):\n"
        "    expected = sign_value(secret, raw_key.payload)\n"
        "    if expected != raw_key.signature:\n"
        "        raise PermissionError('bad signature')\n"
        "    return raw_key.claims\n"
    ),
    "src/session/store.py": (
        "class SessionStore:\n"
        "    def save_session(self, key, claims):\n"
        "        self.rows[key] = claims\n"
        "        return key\n"
    ),
    "src/billing/ledger.py": (
        "RETRY_LIMIT = 3\n\n\n"
        "def post_entry(ledger, amount):\n"
        "    for attempt in range(RETRY_LIMIT):\n"
        "        if ledger.write(amount):\n"
        "            return attempt\n"
        "    return -1\n"
    ),
    "src/billing/report.py": (
        "def monthly_report(ledger):\n"
        "    retry_limit = 5\n"
        "    return [row for row in ledger.rows if row.amount > retry_limit]\n"
    ),
    "src/api/routes.py": "def route_session(request):\n    return request.session\n",
    "src/api_v2/routes.py": "def route_session_v2(request):\n    return request.session.key\n",
    "docs/sessions.md": (
        "# Sessions\n\nHow a session key is checked before the request is served.\n\n"
        "## Keys\n\nKeys are signed; a bad signature is refused.\n"
    ),
    "docs/changelog.md": (
        "# Changelog\n\n- session key rename, checked in\n- the request field is a key field now\n"
    ),
}
QUERY = "how is a session key checked"


def _write(root: Path, files: dict[str, str]) -> None:
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")


@pytest.fixture
def corpus(tmp_path: Path) -> Iterator[tuple[loading.LoadResult, list[BaseNode], Path]]:
    root = tmp_path / "repo"
    _write(root, FILES)
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    store = ChromaIndexStore(tmp_path / "vs", "code")
    build_index_with_report(root, store, FakeEmbedding(), rules_file=rules)
    nodes = list(chunk_documents(load_repository(root, rules_file=rules)))
    result = load_index_with_report(
        nodes, vector_store=store, embed_model=FakeEmbedding(), repo_path=root
    )
    yield result, nodes, root
    result.close()


@pytest.fixture(autouse=True)
def _isolated_facade() -> Iterator[None]:
    retriever_module.reset()
    yield
    retriever_module.reset()


class CountingLoader:
    """A reranker loader that counts its loads (the spy behind ``RerankerSlot``)."""

    def __init__(self, reranker: Reranker | None = None, error: Exception | None = None):
        self.reranker = FakeReranker() if reranker is None else reranker
        self.error = error
        self.loads = 0

    def __call__(self) -> Reranker:
        self.loads += 1
        if self.error is not None:
            raise self.error
        return self.reranker


def _settings(mode: Mode = Mode.HYBRID_RERANK, top_n: int = 5) -> RetrievalSettings:
    return RetrievalSettings(
        mode=mode, top_n=top_n, branch_top_k=20, rrf_k=60, weights=(("vector", 1.0), ("bm25", 1.0))
    )


def _pipeline(
    result: loading.LoadResult,
    nodes: Sequence[BaseNode],
    mode: Mode = Mode.HYBRID_RERANK,
    loader: CountingLoader | None = None,
) -> tuple[RetrievalPipeline, CountingLoader]:
    spy = CountingLoader() if loader is None else loader
    pipeline = build_retriever(
        result.index,
        nodes,
        node_digest=result.manifest.node_digest,
        settings=_settings(mode),
        reranker=RerankerSlot(spy),
    )
    return pipeline, spy


# --- Step 5: build once, verify identity, never degrade -----------------------------------------


def test_n_queries_build_bm25_once_and_load_the_reranker_once(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    result, nodes, _ = corpus
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "hybrid_rerank")  # a mode with every part
    spy = CountingLoader()
    builds: list[int] = []

    def factory(
        index: VectorStoreIndex, given: Sequence[BaseNode], settings: RetrievalSettings
    ) -> RetrievalPipeline:
        builds.append(len(given))
        return build_retriever(index, given, settings=settings, reranker=RerankerSlot(spy))

    cache = RetrieverCache(factory)
    for question in (QUERY, "where is RETRY_LIMIT used", "monthly report rows", QUERY):
        cache.get(result.index, nodes).run(question)

    assert builds == [len(nodes)]
    assert cache.builds == 1
    assert spy.loads == 1
    assert isinstance(spy.reranker, FakeReranker)
    assert len(spy.reranker.calls) == 4


def test_a_new_index_new_nodes_or_new_settings_rebuild_and_release_the_old_one(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    result, nodes, _ = corpus
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "hybrid")
    cache = RetrieverCache()
    first = cache.get(result.index, nodes)

    assert cache.get(result.index, list(nodes)) is first  # equal nodes, another list: reused
    other_index = VectorStoreIndex.from_vector_store(
        result.index.vector_store, embed_model=FakeEmbedding()
    )
    second = cache.get(other_index, nodes)
    monkeypatch.setattr(config, "RERANK_TOP_N", 3)
    third = cache.get(other_index, nodes)

    assert second is not first
    assert third is not second
    assert third.settings.top_n == 3
    assert cache.builds == 3


def test_changed_nodes_are_noticed_even_in_the_same_list(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    result, nodes, _ = corpus
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "hybrid")
    cache = RetrieverCache()
    cache.get(result.index, nodes)
    changed = nodes[0].model_copy(deep=True)
    assert isinstance(changed, TextNode)
    changed.set_content(changed.get_content() + "\n# edited")
    nodes[0] = changed  # mutated in place, like a caller refreshing its list

    with pytest.raises(CandidateMismatchError, match="1 changed"):
        cache.get(result.index, nodes)
    assert cache.builds == 1  # the failed build left nothing behind


@pytest.mark.parametrize("change", ["extra", "missing", "changed_text", "changed_symbol"])
def test_a_mismatched_index_and_nodes_pair_is_exit_35(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path], change: str
) -> None:
    result, nodes, _ = corpus
    given = list(nodes)
    if change == "extra":
        given.append(TextNode(id_="not-indexed", text="x", metadata=dict(nodes[0].metadata)))
    elif change == "missing":
        given.pop()
    else:
        copy = nodes[0].model_copy(deep=True)
        assert isinstance(copy, TextNode)
        if change == "changed_text":
            copy.set_content("def other():\n    pass\n")
        else:
            copy.metadata["symbol"] = "renamed_symbol"
        given[0] = copy

    with pytest.raises(CandidateMismatchError) as raised:
        verify_identity(result.index, given)

    assert exit_code_for(raised.value) is ExitCode.INDEX_STALE
    assert int(ExitCode.INDEX_STALE) == 35


def test_identity_holds_for_the_real_pair_and_the_manifest_digest_is_checked(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus

    assert verify_identity(result.index, nodes) >= 0.0
    with pytest.raises(CandidateMismatchError, match="manifest"):
        build_retriever(
            result.index,
            nodes,
            node_digest="0" * 64,
            settings=_settings(Mode.HYBRID),
            reranker=RerankerSlot(CountingLoader()),
        )


def test_a_rerank_mode_without_weights_fails_at_build_with_exit_36_never_degrading(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    missing = CountingLoader(error=RerankerUnavailableError("no weights; make provision-reranker"))

    with pytest.raises(RerankerUnavailableError) as raised:
        _pipeline(result, nodes, Mode.HYBRID_RERANK, missing)
    assert exit_code_for(raised.value) is ExitCode.RERANKER_UNAVAILABLE

    # A pipeline built without the reranker refuses a rerank mode per call, too.
    pipeline, _ = _pipeline(result, nodes, Mode.HYBRID, missing)
    with pytest.raises(RerankerUnavailableError):
        pipeline.run(QUERY, mode=Mode.VECTOR_RERANK)
    assert pipeline.run(QUERY).mode is Mode.HYBRID  # the configured mode still works


def test_the_score_is_the_sigmoid_with_a_reranker_and_none_without(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    pipeline, _ = _pipeline(result, nodes)

    reranked = pipeline.run(QUERY).items
    plain = pipeline.run(QUERY, mode=Mode.HYBRID).items

    assert reranked
    for item in reranked:
        assert type(item.score) is float
        assert item.logit is not None
        assert 0.0 < item.score < 1.0
        assert round(item.score, 3) == round(1 / (1 + math.exp(-item.logit)), 3)
    logits = [item.logit for item in reranked if item.logit is not None]
    assert logits == sorted(logits, reverse=True)
    assert plain
    assert all(item.score is None and item.logit is None for item in plain)


def test_returned_nodes_are_the_given_objects_unchanged_and_without_the_prefix(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    pipeline, _ = _pipeline(result, nodes)
    before = [(n.node_id, n.get_content(), dict(n.metadata)) for n in nodes]

    items = pipeline.run(QUERY).items

    by_id = {id(n) for n in nodes}
    assert all(id(item.node) in by_id for item in items)
    assert [(n.node_id, n.get_content(), dict(n.metadata)) for n in nodes] == before
    assert all("search_document" not in item.node.get_content() for item in items)


def test_a_filter_that_matches_nothing_returns_empty_without_embedding_or_reranking(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    pipeline, spy = _pipeline(result, nodes)
    embedder = result.index._embed_model
    assert isinstance(embedder, FakeEmbedding)
    before = embedder.texts_embedded

    report = pipeline.run(QUERY, language="yaml")

    assert report.items == ()
    assert embedder.texts_embedded == before
    assert isinstance(spy.reranker, FakeReranker)
    assert spy.reranker.calls == []


def test_language_and_filters_combine_and_conflicts_are_usage_errors(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    pipeline, _ = _pipeline(result, nodes, Mode.HYBRID)

    items = pipeline.run(QUERY, language="python", filters=RetrievalFilter(directory="src")).items

    assert items
    assert all(i.node.metadata["language"] == "python" for i in items)
    with pytest.raises(InvalidQueryError, match="disagree"):
        pipeline.run(QUERY, language="python", filters=RetrievalFilter(language="markdown"))
    with pytest.raises(InvalidQueryError, match="Unknown language"):
        pipeline.run(QUERY, language="klingon")
    with pytest.raises(InvalidQueryError, match="Unknown retrieval mode"):
        pipeline.run(QUERY, mode="everything")


def test_an_empty_query_fails_before_any_build(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    result, nodes, _ = corpus
    calls: list[int] = []
    monkeypatch.setattr(
        retriever_module,
        "_CACHE",
        RetrieverCache(lambda *a: calls.append(1)),  # type: ignore[arg-type]
    )

    for empty in ("", "   \n"):
        with pytest.raises(InvalidQueryError, match="empty"):
            retrieve(result.index, nodes, empty)
    assert calls == []


def test_the_facade_keeps_the_phase5_to_7_calls(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    result, nodes, _ = corpus
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "hybrid")

    by_language = retrieve(result.index, nodes, QUERY, language="python")  # Phase 5
    plain = retrieve(result.index, nodes, QUERY)  # Phase 7

    assert 0 < len(plain) <= config.RERANK_TOP_N
    for n in [*by_language, *plain]:
        source = {
            "file_path": n.metadata["file_path"],
            "symbol": n.metadata.get("symbol"),
            "start_line": n.metadata["start_line"],
            "end_line": n.metadata["end_line"],
            "score": round(n.score, 3) if n.score is not None else None,
        }
        assert source["score"] is None  # hybrid: no comparable scale (F4-R5)
        assert isinstance(n.get_content(), str)
    assert all(n.metadata["language"] == "python" for n in by_language)
    report = retrieve_with_report(result.index, nodes, QUERY)
    assert [i.node_id for i in report.items] == [n.node.node_id for n in plain]


def test_concurrent_first_calls_build_and_load_once_with_the_same_answer(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    spy = CountingLoader()
    slot = RerankerSlot(spy)
    cache = RetrieverCache(
        lambda index, given, settings: build_retriever(
            index, given, settings=_settings(), reranker=slot
        )
    )
    answers: list[list[str]] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            report = cache.get(result.index, nodes).run(QUERY)
            answers.append([i.node_id for i in report.items])
        except BaseException as error:  # noqa: BLE001 (collected and re-asserted below)
            errors.append(error)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert cache.builds == 1
    assert spy.loads == 1
    assert len(answers) == 6
    assert all(answer == answers[0] for answer in answers)


def test_the_vector_mode_is_the_phase3_search(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    pipeline, spy = _pipeline(result, nodes, Mode.VECTOR)

    items = pipeline.run(QUERY, top_n=20).items
    hits: tuple[SearchHit, ...] = search(result.index, QUERY, top_k=20)

    assert [i.node_id for i in items] == [h.node_id for h in hits]
    assert [i.cosine for i in items] == [h.cosine for h in hits]
    assert spy.loads == 0  # a mode without reranker never loads it


def test_bm25_mode_needs_no_embedding(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    calls: list[str] = []

    def dense(query: str, *, top_k: int, where: ResolvedFilter) -> Sequence[SearchHit]:
        calls.append("dense")
        return search(result.index, query, top_k=top_k, where=where)

    pipeline = build_retriever(
        result.index,
        nodes,
        settings=_settings(Mode.BM25),
        reranker=RerankerSlot(CountingLoader()),
        dense=dense,
    )

    items = pipeline.run("RETRY_LIMIT").items

    assert calls == []
    assert items
    assert items[0].node.metadata["file_path"] == "src/billing/ledger.py"
    assert all(i.vector_rank is None and i.bm25_rank is not None for i in items)


# --- Step 7: what each component adds, and the guarantees around it ---------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL_QUERY = "zqsentinelquery5003"
SENTINEL_CONTENT = "zqsentinelcontent5004"


class CountingBM25(BM25Index):
    """The real BM25 index, counting its searches (a spy for "each mode calls what it says")."""

    searches = 0

    def search(
        self, query: str, *, top_k: int, where: ResolvedFilter = NO_FILTER
    ) -> tuple[LexicalHit, ...]:
        self.searches += 1
        return super().search(query, top_k=top_k, where=where)


class DenseSpy:
    """The real dense branch over the index, counting its calls; optionally sinking IDs."""

    def __init__(self, index: VectorStoreIndex, sink: frozenset[str] = frozenset()) -> None:
        self._index = index
        self._sink = sink
        self.calls = 0

    def __call__(self, query: str, *, top_k: int, where: ResolvedFilter) -> Sequence[SearchHit]:
        self.calls += 1
        hits = search(self._index, query, top_k=top_k + len(self._sink), where=where)
        kept = [h for h in hits if h.node_id not in self._sink][:top_k]
        return [
            SearchHit(r, h.file_path, h.symbol, h.start_line, h.end_line, h.language,
                      h.score, h.cosine, h.node_id, h.text)
            for r, h in enumerate(kept, start=1)
        ]  # fmt: skip


def _spied(
    result: loading.LoadResult,
    nodes: Sequence[BaseNode],
    mode: Mode,
    sink: frozenset[str] = frozenset(),
) -> tuple[RetrievalPipeline, DenseSpy, CountingBM25, FakeReranker]:
    dense = DenseSpy(result.index, sink)
    lexical = CountingBM25.build(nodes)
    assert isinstance(lexical, CountingBM25)  # build() is typed as the base class
    fake = FakeReranker()
    pipeline = RetrievalPipeline(
        dense=dense,
        lexical=lexical,
        reranker=RerankerSlot(lambda: fake),
        settings=_settings(mode),
        node_digest=lexical.digest,
    )
    return pipeline, dense, lexical, fake


def _node_of(nodes: Sequence[BaseNode], path: str, needle: str) -> str:
    return next(
        n.node_id for n in nodes if n.metadata["file_path"] == path and needle in n.get_content()
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (Mode.VECTOR, (1, 0, 0)),
        (Mode.BM25, (0, 1, 0)),
        (Mode.HYBRID, (1, 1, 0)),
        (Mode.VECTOR_RERANK, (1, 0, 1)),
        (Mode.HYBRID_RERANK, (1, 1, 1)),
        (Mode.VECTOR_RERANK_VOTE, (1, 0, 1)),
        (Mode.HYBRID_RERANK_VOTE, (1, 1, 1)),
    ],
)
def test_each_mode_calls_exactly_its_components(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
    mode: Mode,
    expected: tuple[int, int, int],
) -> None:
    result, nodes, _ = corpus
    pipeline, dense, lexical, fake = _spied(result, nodes, mode)

    report = pipeline.run(QUERY)

    assert (dense.calls, lexical.searches, len(fake.calls)) == expected
    assert report.mode is mode


def test_an_identifier_the_dense_branch_sinks_is_rescued_by_bm25(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    target = _node_of(nodes, "src/billing/ledger.py", "RETRY_LIMIT = 3")
    sunk = frozenset({target})

    vector_only, *_ = _spied(result, nodes, Mode.VECTOR, sunk)
    hybrid, *_ = _spied(result, nodes, Mode.HYBRID, sunk)

    assert target not in {i.node_id for i in vector_only.run("RETRY_LIMIT", top_n=20).items}
    rescued = {i.node_id: i for i in hybrid.run("RETRY_LIMIT").items}  # the top 5
    assert target in rescued  # only BM25 found it ...
    assert rescued[target].vector_rank is None
    assert rescued[target].bm25_rank == 1  # ... first, by its exact case


def test_the_reranker_reorders_the_fused_list(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path],
) -> None:
    result, nodes, _ = corpus
    pipeline, *_ = _spied(result, nodes, Mode.HYBRID_RERANK)
    question = "how is a session key checked before the request is served signature refused"

    fused = [i.node_id for i in pipeline.run(question, mode=Mode.HYBRID, top_n=40).items]
    reranked = [i.node_id for i in pipeline.run(question, top_n=40).items]
    by_id = {n.node_id: n for n in nodes}
    candidates = [retriever_module._as_rerank_candidate(by_id[i]) for i in fused]
    by_fake = [s.node_id for s in FakeReranker().rerank(question, candidates, top_n=40).ranked]

    assert sorted(fused) == sorted(reranked)  # the same union, scored whole
    assert reranked == by_fake  # the order is the reranker's ...
    assert reranked != fused  # ... and it is not the fused order


@pytest.mark.parametrize("mode", [Mode.VECTOR, Mode.BM25, Mode.HYBRID, Mode.HYBRID_RERANK])
def test_filters_hold_in_both_branches_and_never_leak_a_sibling_prefix(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path], mode: Mode
) -> None:
    result, nodes, _ = corpus
    pipeline, *_ = _spied(result, nodes, mode)
    question = "route session request key"

    by_directory = pipeline.run(question, filters=RetrievalFilter(directory="src/api"), top_n=40)
    by_file = pipeline.run(
        question, filters=RetrievalFilter(file_path="docs/sessions.md"), top_n=40
    )
    by_language = pipeline.run(question, language="markdown", top_n=40)
    nothing = pipeline.run(question, language="markdown", filters=RetrievalFilter(directory="src"))

    assert {i.node.metadata["file_path"] for i in by_directory.items} == {"src/api/routes.py"}
    assert {i.node.metadata["file_path"] for i in by_file.items} == {"docs/sessions.md"}
    assert by_language.items
    assert all(i.node.metadata["language"] == "markdown" for i in by_language.items)
    assert nothing.items == ()
    for bad in (RetrievalFilter(directory="nowhere"), RetrievalFilter(file_path="src/none.py")):
        with pytest.raises(InvalidQueryError):
            pipeline.run(question, filters=bad)


CHILD = textwrap.dedent(
    """
    import json, sys
    sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
    from pathlib import Path
    from fake_embedding import FakeEmbedding
    from fake_reranker import FakeReranker
    from test_retrieval import FILES, QUERY, _write
    from src.indexing.build_index import build_index_with_report, load_index_with_report
    from src.indexing.vector_store import ChromaIndexStore
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.retrieval.retriever import Mode, RerankerSlot, RetrievalSettings, build_retriever
    work = Path(sys.argv[3]); root = work / "repo"; _write(root, FILES)
    rules = work / "rules"; rules.write_text("", encoding="utf-8")
    store = ChromaIndexStore(work / "vs", "code")
    build_index_with_report(root, store, FakeEmbedding(), rules_file=rules)
    nodes = list(chunk_documents(load_repository(root, rules_file=rules)))
    loaded = load_index_with_report(
        nodes, vector_store=store, embed_model=FakeEmbedding(), repo_path=root
    )
    settings = RetrievalSettings(Mode.HYBRID_RERANK, 40, 20, 60, (("vector", 1.0), ("bm25", 1.0)))
    slot = RerankerSlot(FakeReranker)
    pipeline = build_retriever(loaded.index, nodes, settings=settings, reranker=slot)
    questions = (QUERY, "RETRY_LIMIT", "monthly report")
    out = {q: [i.node_id for i in pipeline.run(q).items] for q in questions}
    loaded.close()
    print(json.dumps(out))
    """
)


def test_the_same_order_in_processes_with_different_hash_seeds(tmp_path: Path) -> None:
    outputs = []
    for seed in ("0", "4242"):
        work = tmp_path / f"seed{seed}"
        work.mkdir()
        env = dict(os.environ, PYTHONHASHSEED=seed)
        done = subprocess.run(  # noqa: S603 (this interpreter and a literal script)
            [sys.executable, "-c", CHILD, str(REPO_ROOT), str(REPO_ROOT / "tests"), str(work)],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        outputs.append(json.loads(done.stdout.strip().splitlines()[-1]))

    assert outputs[0] == outputs[1]
    assert all(outputs[0].values())


def _snapshot(*roots: Path) -> dict[str, str]:
    return {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for root in roots
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_retrieval_writes_nothing_to_disk(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path], tmp_path: Path
) -> None:
    result, nodes, root = corpus
    pipeline, *_ = _spied(result, nodes, Mode.HYBRID_RERANK)
    pipeline.run(QUERY)  # warm: whatever Chroma does on its first query happens here
    before = _snapshot(root, tmp_path / "vs")

    for question in (QUERY, "RETRY_LIMIT", "monthly report rows", "route session"):
        for mode in Mode:
            pipeline.run(question, mode=mode)

    assert _snapshot(root, tmp_path / "vs") == before


def test_query_and_content_never_reach_the_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    root = tmp_path / "repo"
    _write(root, {**FILES, "src/secret.py": f"VALUE = '{SENTINEL_CONTENT}'\n"})
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    store = ChromaIndexStore(tmp_path / "vs", "code")
    build_index_with_report(root, store, FakeEmbedding(), rules_file=rules)
    nodes = list(chunk_documents(load_repository(root, rules_file=rules)))
    loaded = load_index_with_report(
        nodes, vector_store=store, embed_model=FakeEmbedding(), repo_path=root
    )
    try:
        pipeline, *_ = _spied(loaded, nodes, Mode.HYBRID_RERANK)
        report = pipeline.run(f"{SENTINEL_QUERY} {SENTINEL_CONTENT} value")
    finally:
        loaded.close()

    assert report.items
    assert "retrieve.done" in caplog.text
    assert SENTINEL_QUERY not in caplog.text
    assert SENTINEL_CONTENT not in caplog.text


@pytest.mark.parametrize(
    ("vote", "first_stage"),
    [(Mode.VECTOR_RERANK_VOTE, Mode.VECTOR), (Mode.HYBRID_RERANK_VOTE, Mode.HYBRID)],
)
def test_a_vote_mode_is_the_rrf_of_the_first_stage_and_the_reranker(
    corpus: tuple[loading.LoadResult, list[BaseNode], Path], vote: Mode, first_stage: Mode
) -> None:
    from src.retrieval.fusion import rrf

    result, nodes, _ = corpus
    pipeline, *_ = _spied(result, nodes, vote)
    question = "how is a session key checked before the request is served signature refused"

    first = [i.node_id for i in pipeline.run(question, mode=first_stage, top_n=40).items]
    plain = Mode.VECTOR_RERANK if vote is Mode.VECTOR_RERANK_VOTE else Mode.HYBRID_RERANK
    by_reranker = pipeline.run(question, mode=plain, top_n=40).items
    voted = pipeline.run(question, top_n=40).items
    expected = rrf(
        {"first_stage": first, "reranker": [i.node_id for i in by_reranker]},
        k=60,
        weights={"first_stage": 1.0, "reranker": 1.0},
    )

    assert [i.node_id for i in voted] == [f.node_id for f in expected]
    assert [i.vote_score for i in voted] == [f.score for f in expected]
    logits = {i.node_id: i.logit for i in by_reranker}
    assert all(i.logit == logits[i.node_id] for i in voted)  # the score stays the reranker's
    assert all(i.score is not None and 0.0 < i.score < 1.0 for i in voted)
    assert [i.node_id for i in voted] != [i.node_id for i in by_reranker]  # it is not the rerank
