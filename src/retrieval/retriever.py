"""Phase 4, Step 5: the complete retriever, one composition built once behind ``retrieve()``.

Phases 5-7 call ``retrieve(index, nodes, query, language=...)`` on every question, so
the expensive parts are built once and reused (owner's F4-R1):

* :func:`build_retriever` does the I/O: it checks that ``nodes`` are exactly what ``index``
  holds (F4-R2: the node IDs and the sha256 of each EMBED string, read back from the store
  through the public ``vector_store.get_nodes()``; any difference is
  :class:`~src.errors.CandidateMismatchError`, exit 35), builds BM25 over those nodes, and
  loads the reranker when the configured mode uses it (missing weights: exit 36, never a
  silent fallback, F4-P10). A caller holding a ``LoadResult`` also passes
  ``manifest.node_digest``.
* :class:`RetrievalPipeline` answers queries: the dense branch is the Phase 3 ``search()``,
  the lexical branch :class:`~src.retrieval.bm25.BM25Index`, fused by
  :class:`~src.retrieval.hybrid.HybridSearcher`, then reranked when the mode says so. One
  resolved filter reaches both branches; a filter nothing satisfies returns ``[]`` without
  embedding or scoring.
* :class:`RetrieverCache` keeps **one** pipeline, keyed by the index (identity, held by a
  strong reference), the digest of ``nodes`` (1.7 ms on the corpus, so nodes changed in
  place are noticed) and the settings. A changed key rebuilds and releases the old one; a
  failed build leaves the cache empty. The reranker is loaded once per process
  (:class:`RerankerSlot`) and runs one inference at a time (RAM, F4-P3).

Modes (:class:`Mode`): ``vector`` and ``bm25`` use one branch, ``hybrid`` fuses both by RRF,
``vector_rerank`` and ``hybrid_rerank`` rerank every candidate. ``RETRIEVAL_MODE`` is the
explicit, logged switch. The public ``score`` is ``sigmoid(logit)`` with a reranker and
``None`` without one (F4-R5: cosine, BM25 and RRF share no scale); the per-branch details
are in :class:`RetrievalReport`. The returned nodes are the objects in ``nodes``, never
copied or mutated; ``get_content()`` is the chunk text (no recipe prefix).

Nothing here touches LlamaIndex ``Settings``, writes to disk or re-indexes. Logs carry the
mode, the active filter names, counts and timings, never the query or content.
"""

from __future__ import annotations

import enum
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Final

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode, NodeWithScore

from src.errors import CandidateMismatchError, IncompatibleIndexError, InvalidQueryError
from src.indexing.build_index import embed_string_sha256
from src.ingestion.digest import nodes_digest
from src.retrieval.bm25 import BM25Index
from src.retrieval.filters import Catalog, ResolvedFilter, RetrievalFilter, resolve
from src.retrieval.fusion import rrf
from src.retrieval.hybrid import DenseSearch, HybridSearcher, dense_search
from src.retrieval.reranker import Candidate, Reranker, RerankResult, load_reranker

logger = logging.getLogger(__name__)
_COMPONENT: Final = "retrieval"


class Mode(enum.StrEnum):
    """Which components answer a query (see the module docstring)."""

    VECTOR = "vector"
    BM25 = "bm25"
    HYBRID = "hybrid"
    VECTOR_RERANK = "vector_rerank"
    HYBRID_RERANK = "hybrid_rerank"
    # Candidate A of the dev diagnosis (16.15): the reranker as one vote, fused by RRF with
    # the first-stage order (RRF_K, equal weights; no new parameter).
    VECTOR_RERANK_VOTE = "vector_rerank_vote"
    HYBRID_RERANK_VOTE = "hybrid_rerank_vote"

    @property
    def uses_vector(self) -> bool:
        return self is not Mode.BM25

    @property
    def uses_bm25(self) -> bool:
        return self in (Mode.BM25, Mode.HYBRID, Mode.HYBRID_RERANK, Mode.HYBRID_RERANK_VOTE)

    @property
    def uses_reranker(self) -> bool:
        return self in (
            Mode.VECTOR_RERANK,
            Mode.HYBRID_RERANK,
            Mode.VECTOR_RERANK_VOTE,
            Mode.HYBRID_RERANK_VOTE,
        )

    @property
    def votes(self) -> bool:
        """The reranker's order is one vote, fused with the first-stage order by RRF."""
        return self in (Mode.VECTOR_RERANK_VOTE, Mode.HYBRID_RERANK_VOTE)

    @property
    def components(self) -> int:
        return int(self.uses_vector) + int(self.uses_bm25) + int(self.uses_reranker)


def parse_mode(value: Mode | str) -> Mode:
    """A :class:`Mode` from its name; an unknown name is a usage error (exit 2)."""
    try:
        return Mode(value)
    except ValueError as error:
        raise InvalidQueryError(
            f"Unknown retrieval mode {value!r}; use one of {[m.value for m in Mode]}."
        ) from error


def _positive(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise InvalidQueryError(f"{name} must be a positive integer, got {value!r}.")
    return value


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    """Everything that shapes a pipeline (hashable: part of the cache key)."""

    mode: Mode
    top_n: int
    branch_top_k: int
    rrf_k: int
    weights: tuple[tuple[str, float], ...]

    @classmethod
    def from_config(cls) -> RetrievalSettings:
        """The configured values, read now (``src.config`` validated them at import)."""
        from src import config

        return cls(
            mode=Mode(config.RETRIEVAL_MODE),
            top_n=config.RERANK_TOP_N,
            branch_top_k=config.RETRIEVE_TOP_K,
            rrf_k=config.RRF_K,
            weights=tuple(config.RRF_WEIGHTS),
        )


@dataclass(frozen=True, slots=True)
class RetrievedItem:
    """One returned chunk: its final rank, the public score and the per-branch details."""

    node: BaseNode
    rank: int
    score: float | None  # sigmoid(logit) with a reranker; None without one (F4-R5)
    logit: float | None
    truncated: bool
    vector_rank: int | None
    bm25_rank: int | None
    fused_score: float | None
    cosine: float | None
    bm25_score: float | None
    vote_score: float | None = None  # *_vote modes: the RRF of first stage and reranker

    @property
    def node_id(self) -> str:
        return self.node.node_id


@dataclass(frozen=True, slots=True)
class RetrievalReport:
    """What ``retrieve_with_report()`` returns: the items and what they cost (no text)."""

    mode: Mode
    items: tuple[RetrievedItem, ...]
    filters: tuple[str, ...]
    candidates: int
    vector_hits: int
    bm25_hits: int
    truncated: int
    batches: int
    timings_ms: tuple[tuple[str, float], ...]

    def nodes_with_scores(self) -> list[NodeWithScore]:
        """The Phase 5 contract: the nodes of ``nodes`` with the public score."""
        return [NodeWithScore(node=item.node, score=item.score) for item in self.items]


# --- the reranker, once per process ------------------------------------------------------------

RerankerLoader = Callable[[], Reranker]


class RerankerSlot:
    """One reranker per process, loaded on first need, running one inference at a time."""

    def __init__(self, loader: RerankerLoader) -> None:
        self._loader = loader
        self._lock = threading.Lock()
        self._inference = threading.Lock()
        self._reranker: Reranker | None = None
        self._loads = 0

    @property
    def loads(self) -> int:
        return self._loads

    @property
    def loaded(self) -> bool:
        return self._reranker is not None

    def get(self) -> Reranker:
        with self._lock:
            if self._reranker is None:
                self._reranker = self._loader()  # RerankerUnavailableError propagates (36)
                self._loads += 1
            return self._reranker

    def rerank(self, query: str, candidates: Sequence[Candidate], top_n: int) -> RerankResult:
        reranker = self.get()
        with self._inference:
            return reranker.rerank(query, candidates, top_n)

    def reset(self) -> None:
        with self._lock:
            self._reranker = None


def _load_configured_reranker() -> Reranker:
    return load_reranker()


PROCESS_RERANKER: Final = RerankerSlot(_load_configured_reranker)


# --- identity: the nodes are what the index holds (F4-R2) -------------------------------------


def verify_identity(index: VectorStoreIndex, nodes: Sequence[BaseNode]) -> float:
    """Compare ``nodes`` with the index's own collection; return the time it took (ms)."""
    started = time.perf_counter()
    store = index.vector_store
    try:
        stored = store.get_nodes(None)
    except NotImplementedError as error:
        raise IncompatibleIndexError(
            f"The vector store {type(store).__name__} cannot list its nodes, so the retriever "
            "cannot check that they are the nodes it is given."
        ) from error
    mine: dict[str, str] = {}
    for node in nodes:
        if node.node_id in mine:
            raise CandidateMismatchError(
                f"the nodes repeat a node ID ({len(nodes)} nodes); load them again from one "
                "ingestion run."
            )
        mine[node.node_id] = embed_string_sha256(node)
    theirs = {node.node_id: embed_string_sha256(node) for node in stored}
    extra = sum(1 for node_id in mine if node_id not in theirs)
    missing = sum(1 for node_id in theirs if node_id not in mine)
    changed = sum(
        1 for node_id, sha in mine.items() if node_id in theirs and theirs[node_id] != sha
    )
    if extra or missing or changed:
        raise CandidateMismatchError(
            f"The nodes and the index differ: {extra} nodes are not in the index, {missing} "
            f"indexed chunks are not in the nodes, {changed} changed. Rebuild with `make index` "
            "and pass the nodes of the same ingestion run."
        )
    return round((time.perf_counter() - started) * 1000, 1)


# --- the pipeline ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Candidate:
    node: BaseNode
    vector_rank: int | None
    bm25_rank: int | None
    fused_score: float | None
    cosine: float | None
    bm25_score: float | None


def _known_languages() -> frozenset[str]:
    from src.ingestion.rules import IngestionRules

    return frozenset(IngestionRules().languages)


class RetrievalPipeline:
    """Dense + lexical candidates, fused, optionally reranked (built by :func:`build_retriever`)."""

    def __init__(
        self,
        *,
        dense: DenseSearch,
        lexical: BM25Index,
        reranker: RerankerSlot,
        settings: RetrievalSettings,
        node_digest: str,
        languages: frozenset[str] | None = None,
    ) -> None:
        self._dense = dense
        self._lexical = lexical
        self._reranker = reranker
        self._settings = settings
        self._catalog = Catalog.from_nodes(lexical.nodes)
        self._languages = _known_languages() if languages is None else languages
        self._hybrid = HybridSearcher(
            dense,
            lexical,
            node_digest=node_digest,
            top_k=settings.branch_top_k,
            rrf_k=settings.rrf_k,
            weights=dict(settings.weights),
        )

    @property
    def settings(self) -> RetrievalSettings:
        return self._settings

    @property
    def node_digest(self) -> str:
        return self._lexical.digest

    def resolve_filter(
        self, language: str | None, filters: RetrievalFilter | None
    ) -> ResolvedFilter:
        """``language`` and ``filters`` as one validated filter (a conflict is exit 2)."""
        requested = RetrievalFilter() if filters is None else filters
        if language is not None and requested.language not in (None, language):
            raise InvalidQueryError("language and the filter's language disagree.")
        merged = RetrievalFilter(
            language=language if language is not None else requested.language,
            file_path=requested.file_path,
            directory=requested.directory,
        )
        return resolve(merged, self._catalog, self._languages)

    def run(
        self,
        query: str,
        *,
        language: str | None = None,
        filters: RetrievalFilter | None = None,
        mode: Mode | str | None = None,
        top_n: int | None = None,
    ) -> RetrievalReport:
        """Retrieve for ``query`` (see the module docstring)."""
        started = time.perf_counter()
        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("The query is empty.")
        chosen = self._settings.mode if mode is None else parse_mode(mode)
        limit = _positive(self._settings.top_n if top_n is None else top_n, "top_n")
        where = self.resolve_filter(language, filters)
        timings: list[tuple[str, float]] = []
        if where.matches_nothing:
            return self._done(chosen, (), where, 0, 0, 0, None, timings, started, query)
        if chosen.uses_reranker:
            self._reranker.get()  # fail before any work when the weights are missing (36)
        stage = time.perf_counter()
        candidates, vector_hits, bm25_hits = self._candidates(query, chosen, where)
        timings.append(("candidates", _ms(stage)))
        reranked: RerankResult | None = None
        if chosen.uses_reranker and candidates:
            stage = time.perf_counter()
            reranked = self._reranker.rerank(
                query,
                [_as_rerank_candidate(c.node) for c in candidates],
                len(candidates) if chosen.votes else limit,
            )
            timings.append(("rerank", _ms(stage)))
            by_id = {c.node.node_id: c for c in candidates}
            if chosen.votes:
                items = self._vote(candidates, reranked, limit)
            else:
                items = tuple(
                    _item(by_id[s.node_id], rank, s.score, s.logit, s.truncated)
                    for rank, s in enumerate(reranked.ranked, start=1)
                )
        else:
            items = tuple(
                _item(c, rank, None, None, False)
                for rank, c in enumerate(candidates[:limit], start=1)
            )
        return self._done(
            chosen,
            items,
            where,
            len(candidates),
            vector_hits,
            bm25_hits,
            reranked,
            timings,
            started,
            query,
        )

    def _vote(
        self, candidates: Sequence[_Candidate], reranked: RerankResult, limit: int
    ) -> tuple[RetrievedItem, ...]:
        """RRF of the first-stage order and the reranker's order (equal weights, RRF_K).

        The public ``score`` stays the reranker's ``sigmoid(logit)``; the order is the vote,
        so the score is not monotonic in the rank.
        """
        fused = rrf(
            {
                "first_stage": [c.node.node_id for c in candidates],
                "reranker": [s.node_id for s in reranked.ranked],
            },
            k=self._settings.rrf_k,
            weights={"first_stage": 1.0, "reranker": 1.0},
        )
        by_id = {c.node.node_id: c for c in candidates}
        scored = {s.node_id: s for s in reranked.ranked}
        out = []
        for rank, entry in enumerate(fused[:limit], start=1):
            s = scored[entry.node_id]
            item = _item(by_id[entry.node_id], rank, s.score, s.logit, s.truncated)
            out.append(replace(item, vote_score=entry.score))
        return tuple(out)

    def _candidates(
        self, query: str, mode: Mode, where: ResolvedFilter
    ) -> tuple[list[_Candidate], int, int]:
        k = self._settings.branch_top_k
        if mode in (Mode.VECTOR, Mode.VECTOR_RERANK, Mode.VECTOR_RERANK_VOTE):
            hits = self._dense(query, top_k=k, where=where)
            out = [
                _Candidate(self._lexical.node(h.node_id), h.rank, None, None, h.cosine, None)
                for h in hits
            ]
            return out, len(hits), 0
        if mode is Mode.BM25:
            lexical = self._lexical.search(query, top_k=k, where=where)
            out = [
                _Candidate(self._lexical.node(h.node_id), None, h.rank, None, None, h.score)
                for h in lexical
            ]
            return out, 0, len(lexical)
        fused = self._hybrid.candidates(query, where=where)
        out = [
            _Candidate(c.node, c.vector_rank, c.bm25_rank, c.fused_score, c.cosine, c.bm25_score)
            for c in fused.candidates
        ]
        return out, fused.vector_hits, fused.bm25_hits

    def _done(
        self,
        mode: Mode,
        items: tuple[RetrievedItem, ...],
        where: ResolvedFilter,
        candidates: int,
        vector_hits: int,
        bm25_hits: int,
        reranked: RerankResult | None,
        timings: list[tuple[str, float]],
        started: float,
        query: str,
    ) -> RetrievalReport:
        timings.append(("total", _ms(started)))
        report = RetrievalReport(
            mode=mode,
            items=items,
            filters=where.active,
            candidates=candidates,
            vector_hits=vector_hits,
            bm25_hits=bm25_hits,
            truncated=0 if reranked is None else reranked.truncated,
            batches=0 if reranked is None else reranked.batches,
            timings_ms=tuple(timings),
        )
        logger.info(
            "retrieve.done",
            extra={
                "component": _COMPONENT,
                "mode": mode.value,
                "query_length": len(query),
                "filters": list(report.filters),
                "candidates": candidates,
                "vector_hits": vector_hits,
                "bm25_hits": bm25_hits,
                "returned": len(items),
                "truncated_pairs": report.truncated,
                "batches": report.batches,
                "timings_ms": dict(report.timings_ms),
            },
        )
        return report


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _as_rerank_candidate(node: BaseNode) -> Candidate:
    metadata = node.metadata
    symbol = metadata.get("symbol")
    return Candidate(
        node.node_id,
        str(metadata["file_path"]),
        None if symbol is None else str(symbol),
        node.get_content(),
    )


def _item(
    candidate: _Candidate, rank: int, score: float | None, logit: float | None, truncated: bool
) -> RetrievedItem:
    return RetrievedItem(
        node=candidate.node,
        rank=rank,
        score=score,
        logit=logit,
        truncated=truncated,
        vector_rank=candidate.vector_rank,
        bm25_rank=candidate.bm25_rank,
        fused_score=candidate.fused_score,
        cosine=candidate.cosine,
        bm25_score=candidate.bm25_score,
    )


# --- the factory -------------------------------------------------------------------------------


def build_retriever(
    index: VectorStoreIndex,
    nodes: Sequence[BaseNode],
    *,
    node_digest: str | None = None,
    settings: RetrievalSettings | None = None,
    reranker: RerankerSlot | None = None,
    dense: DenseSearch | None = None,
) -> RetrievalPipeline:
    """Verify, build BM25 and (if the mode reranks) load the reranker: the one-off I/O.

    ``node_digest`` is the loaded manifest's, when the caller has it; ``reranker`` and
    ``dense`` are injectable (tests). Phase 6 calls this from its ``lifespan``.
    """
    started = time.perf_counter()
    chosen = RetrievalSettings.from_config() if settings is None else settings
    frozen = tuple(nodes)
    identity_ms = verify_identity(index, frozen)
    lexical = BM25Index.build(frozen)
    if node_digest is not None and node_digest != lexical.digest:
        raise CandidateMismatchError(
            "the nodes are not the ones the index manifest records; rebuild with `make index`."
        )
    slot = PROCESS_RERANKER if reranker is None else reranker
    if chosen.mode.uses_reranker:
        slot.get()  # missing or altered weights: RerankerUnavailableError (36), at build time
    pipeline = RetrievalPipeline(
        dense=dense_search(index) if dense is None else dense,
        lexical=lexical,
        reranker=slot,
        settings=chosen,
        node_digest=lexical.digest,
    )
    logger.info(
        "retriever.built",
        extra={
            "component": _COMPONENT,
            "mode": chosen.mode.value,
            "mode_source": "RETRIEVAL_MODE" if settings is None else "caller",
            "nodes": len(frozen),
            "top_n": chosen.top_n,
            "branch_top_k": chosen.branch_top_k,
            "reranker_loaded": slot.loaded,
            "identity_ms": identity_ms,
            "duration_ms": _ms(started),
        },
    )
    return pipeline


# --- the facade with its one-entry cache (F4-R1) -----------------------------------------------

PipelineFactory = Callable[
    [VectorStoreIndex, Sequence[BaseNode], RetrievalSettings], RetrievalPipeline
]


def _default_factory(
    index: VectorStoreIndex, nodes: Sequence[BaseNode], settings: RetrievalSettings
) -> RetrievalPipeline:
    return build_retriever(index, nodes, settings=settings)


@dataclass(frozen=True, slots=True)
class _Entry:
    index: VectorStoreIndex  # a strong reference: its id() cannot be reused while cached
    digest: str
    settings: RetrievalSettings
    pipeline: RetrievalPipeline


class RetrieverCache:
    """One pipeline, rebuilt when the index, the nodes or the settings change (thread-safe)."""

    def __init__(self, factory: PipelineFactory = _default_factory) -> None:
        self._factory = factory
        self._lock = threading.Lock()
        self._entry: _Entry | None = None
        self._builds = 0

    @property
    def builds(self) -> int:
        return self._builds

    def get(self, index: VectorStoreIndex, nodes: Sequence[BaseNode]) -> RetrievalPipeline:
        frozen = tuple(nodes)
        digest = nodes_digest(frozen)
        settings = RetrievalSettings.from_config()
        with self._lock:
            entry = self._entry
            if (
                entry is not None
                and entry.index is index
                and entry.digest == digest
                and entry.settings == settings
            ):
                return entry.pipeline
            self._entry = None  # release the old pipeline; a failed build leaves nothing
            pipeline = self._factory(index, frozen, settings)
            self._entry = _Entry(index, digest, settings, pipeline)
            self._builds += 1
            return pipeline

    def reset(self) -> None:
        with self._lock:
            self._entry = None


_CACHE: Final = RetrieverCache()


def retrieve_with_report(
    index: VectorStoreIndex,
    nodes: Sequence[BaseNode],
    query: str,
    language: str | None = None,
    *,
    filters: RetrievalFilter | None = None,
    mode: Mode | str | None = None,
    top_n: int | None = None,
) -> RetrievalReport:
    """``retrieve()`` plus mode, ranks per branch, fused score, logit, counts and timings."""
    if not isinstance(query, str) or not query.strip():
        raise InvalidQueryError("The query is empty.")  # before any build or embedding
    pipeline = _CACHE.get(index, nodes)
    return pipeline.run(query, language=language, filters=filters, mode=mode, top_n=top_n)


def retrieve(
    index: VectorStoreIndex,
    nodes: Sequence[BaseNode],
    query: str,
    language: str | None = None,
    *,
    filters: RetrievalFilter | None = None,
    mode: Mode | str | None = None,
    top_n: int | None = None,
) -> list[NodeWithScore]:
    """The ``top_n`` (``RERANK_TOP_N``) chunks that answer ``query``, best first (Phases 5-7)."""
    report = retrieve_with_report(
        index, nodes, query, language, filters=filters, mode=mode, top_n=top_n
    )
    return report.nodes_with_scores()


def reset() -> None:
    """Drop the cached pipeline and the process reranker (tests; a configuration change)."""
    _CACHE.reset()
    PROCESS_RERANKER.reset()


if __name__ == "__main__":  # python -m src.retrieval.retriever: the Step 6 CLI
    from src.retrieval.cli import main

    raise SystemExit(main())
