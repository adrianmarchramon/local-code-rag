"""Phase 4, Step 2: hybrid candidates, the dense top-k plus the BM25 top-k, fused by RRF.

The dense branch is the Phase 3 :func:`src.indexing.search.search` (``top_k =
RETRIEVE_TOP_K``), the lexical branch is :class:`BM25Index`; both receive the *same*
:class:`ResolvedFilter`. The union (at most ``2 * top_k`` candidates, deduplicated by
``node_id``) comes back in RRF order, with each candidate's rank per branch and its fused
score. Every candidate is resolved to the node object the lexical index holds; an ID the
nodes do not have is an error (:class:`CandidateMismatchError`), never skipped, and so is a
lexical index built from other nodes than the loaded vector index.

Composition (the mode switch, the reranker call and ``retrieve()``) is Step 5.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode

from src.errors import CandidateMismatchError, InvalidQueryError
from src.indexing.search import SearchHit, search
from src.retrieval.bm25 import BM25Index
from src.retrieval.filters import NO_FILTER, ResolvedFilter
from src.retrieval.fusion import rrf, validate_fusion

logger = logging.getLogger(__name__)
_COMPONENT: Final = "hybrid"
VECTOR: Final = "vector"
BM25: Final = "bm25"
BRANCHES: Final = (VECTOR, BM25)


class DenseSearch(Protocol):
    """The dense branch (injectable): Phase 3 ``search()`` bound to an index."""

    def __call__(self, query: str, *, top_k: int, where: ResolvedFilter) -> Sequence[SearchHit]: ...


def dense_search(index: VectorStoreIndex) -> DenseSearch:
    """The existing ``search()`` over ``index`` as a :class:`DenseSearch`."""

    def run(query: str, *, top_k: int, where: ResolvedFilter) -> Sequence[SearchHit]:
        return search(index, query, top_k=top_k, where=where)

    return run


@dataclass(frozen=True, slots=True)
class HybridCandidate:
    """One candidate of the union; the per-branch details live here, not in the score."""

    node: BaseNode
    fused_score: float
    vector_rank: int | None
    bm25_rank: int | None
    cosine: float | None
    bm25_score: float | None

    @property
    def node_id(self) -> str:
        return self.node.node_id


@dataclass(frozen=True, slots=True)
class HybridCandidates:
    """The fused union, best first, and content-free counts for logs and diagnostics."""

    candidates: tuple[HybridCandidate, ...]
    vector_hits: int
    bm25_hits: int
    overlap: int


class HybridSearcher:
    """Dense + lexical candidates over one set of nodes (checked by digest at construction)."""

    def __init__(
        self,
        dense: DenseSearch,
        lexical: BM25Index,
        *,
        node_digest: str,
        top_k: int,
        rrf_k: int,
        weights: Mapping[str, float],
    ) -> None:
        if lexical.digest != node_digest:
            raise CandidateMismatchError(
                "the lexical index was built from other nodes than the loaded vector index."
            )
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise InvalidQueryError("top_k must be a positive integer.")
        validate_fusion(rrf_k, weights, BRANCHES)
        self._dense = dense
        self._lexical = lexical
        self._top_k = top_k
        self._rrf_k = rrf_k
        self._weights = dict(weights)

    @classmethod
    def from_settings(
        cls, index: VectorStoreIndex, lexical: BM25Index, *, node_digest: str
    ) -> HybridSearcher:
        """The configured ``RETRIEVE_TOP_K``, ``RRF_K`` and ``RRF_WEIGHTS`` (read now)."""
        from src import config

        return cls(
            dense_search(index),
            lexical,
            node_digest=node_digest,
            top_k=config.RETRIEVE_TOP_K,
            rrf_k=config.RRF_K,
            weights=dict(config.RRF_WEIGHTS),
        )

    @property
    def top_k(self) -> int:
        return self._top_k

    def candidates(self, query: str, *, where: ResolvedFilter = NO_FILTER) -> HybridCandidates:
        """The fused union for ``query`` under ``where`` (both branches, same filter)."""
        started = time.perf_counter()
        dense_hits = tuple(self._dense(query, top_k=self._top_k, where=where))
        dense_ms = (time.perf_counter() - started) * 1000
        lexical_started = time.perf_counter()
        lexical_hits = self._lexical.search(query, top_k=self._top_k, where=where)
        lexical_ms = (time.perf_counter() - lexical_started) * 1000
        cosine = {hit.node_id: hit.cosine for hit in dense_hits}
        bm25_score = {hit.node_id: hit.score for hit in lexical_hits}
        fused = rrf(
            {
                VECTOR: [hit.node_id for hit in dense_hits],
                BM25: [hit.node_id for hit in lexical_hits],
            },
            k=self._rrf_k,
            weights=self._weights,
        )
        out = tuple(
            HybridCandidate(
                node=self._lexical.node(item.node_id),  # unknown ID -> CandidateMismatchError
                fused_score=item.score,
                vector_rank=item.rank(VECTOR),
                bm25_rank=item.rank(BM25),
                cosine=cosine.get(item.node_id),
                bm25_score=bm25_score.get(item.node_id),
            )
            for item in fused
        )
        overlap = len(dense_hits) + len(lexical_hits) - len(out)
        logger.info(
            "hybrid.done",
            extra={
                "component": _COMPONENT,
                "query_length": len(query),
                "top_k": self._top_k,
                "filters": list(where.active),
                "vector_hits": len(dense_hits),
                "bm25_hits": len(lexical_hits),
                "union": len(out),
                "overlap": overlap,
                "vector_ms": round(dense_ms, 1),
                "bm25_ms": round(lexical_ms, 1),
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return HybridCandidates(out, len(dense_hits), len(lexical_hits), overlap)
