"""Phase 4, Step 2: the lexical branch, an in-memory Okapi BM25 over the loaded nodes.

Own implementation (decision F4-P4; no dependency), never persisted, built from the same
``nodes`` that ``load_index(nodes=...)`` verified, whose digest it keeps
(:func:`src.ingestion.digest.nodes_digest`) so the hybrid step can refuse a mismatch.

* **Document text** (owner's Q4): the *values* of the metadata the embedder sees
  (``file_path``, ``language``, ``symbol``), without their ``key:`` labels, then the chunk
  text. The labels would match "file", "path" or "language" in every document. The embedding
  recipe's ``search_query:`` / ``search_document:`` prefixes never reach this branch.
* **Scoring:** ``idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))`` (never negative), ``k1 =
  1.2``, ``b = 0.75``, document length = source words (not the extra forms), each query term
  counted once, statistics over the whole index (a filter never changes a score).
* **Filtering** happens before scoring, with the same :class:`ResolvedFilter` predicate the
  dense branch sends to Chroma. Zero scores are dropped, so a search can return fewer than
  ``top_k`` hits, or none. Ties break by ``node_id``.
* Nodes are never mutated. Logs carry counts and timings, never query text or content.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from llama_index.core.schema import BaseNode, MetadataMode

from src.errors import CandidateMismatchError, ConfigurationError, InvalidQueryError
from src.ingestion.digest import nodes_digest
from src.retrieval.code_tokenizer import CODE_TOKENIZER, TermTokenizer
from src.retrieval.filters import NO_FILTER, ResolvedFilter

logger = logging.getLogger(__name__)
_COMPONENT: Final = "lexical"

BM25_K1: Final = 1.2
BM25_B: Final = 0.75


def bm25_document(node: BaseNode) -> str:
    """What BM25 indexes for ``node``: visible metadata values, a blank line, the text."""
    hidden = set(node.excluded_embed_metadata_keys)
    values = [str(value) for key, value in node.metadata.items() if key not in hidden]
    return "\n".join(values) + "\n\n" + node.get_content(metadata_mode=MetadataMode.NONE)


def idf(total: int, frequency: int) -> float:
    """Okapi IDF with the ``1 +`` inside the log, so it is always positive."""
    return math.log(1.0 + (total - frequency + 0.5) / (frequency + 0.5))


@dataclass(frozen=True, slots=True)
class LexicalHit:
    """One BM25 result: its 1-based rank and its score (a native float, > 0)."""

    node_id: str
    rank: int
    score: float


class BM25Index:
    """An inverted index over ``nodes``; build it with :meth:`build`."""

    __slots__ = (
        "_by_id",
        "_digest",
        "_k1",
        "_lengths",
        "_nodes",
        "_norms",
        "_postings",
        "_tokenizer",
    )

    def __init__(
        self,
        nodes: tuple[BaseNode, ...],
        postings: Mapping[str, Mapping[int, int]],
        lengths: tuple[int, ...],
        *,
        k1: float,
        b: float,
        tokenizer: TermTokenizer,
        digest: str,
    ) -> None:
        self._nodes = nodes
        self._by_id = {node.node_id: position for position, node in enumerate(nodes)}
        self._postings = postings
        self._lengths = lengths
        average = sum(lengths) / len(lengths) if lengths else 0.0
        scale = average if average > 0 else 1.0
        self._norms = tuple(k1 * (1.0 - b + b * length / scale) for length in lengths)
        self._tokenizer = tokenizer
        self._digest = digest
        self._k1 = k1

    @classmethod
    def build(
        cls,
        nodes: Sequence[BaseNode],
        *,
        k1: float = BM25_K1,
        b: float = BM25_B,
        tokenizer: TermTokenizer = CODE_TOKENIZER,
    ) -> BM25Index:
        """Index ``nodes`` (unique IDs required; nothing is copied or mutated)."""
        if not (math.isfinite(k1) and k1 > 0 and math.isfinite(b) and 0.0 <= b <= 1.0):
            raise ConfigurationError("BM25 needs k1 > 0 and 0 <= b <= 1.")
        started = time.perf_counter()
        frozen = tuple(nodes)
        seen: dict[str, None] = {}
        for node in frozen:
            if node.node_id in seen:
                raise CandidateMismatchError(
                    f"the nodes repeat a node ID ({len(frozen)} nodes); load them again from "
                    "one ingestion run."
                )
            seen[node.node_id] = None
        postings: dict[str, dict[int, int]] = {}
        lengths: list[int] = []
        for position, node in enumerate(frozen):
            document = bm25_document(node)
            lengths.append(tokenizer.source_length(document))
            for term in tokenizer.document_terms(document):
                row = postings.setdefault(term, {})
                row[position] = row.get(position, 0) + 1
        index = cls(
            frozen,
            postings,
            tuple(lengths),
            k1=k1,
            b=b,
            tokenizer=tokenizer,
            digest=nodes_digest(frozen),
        )
        logger.info(
            "bm25.built",
            extra={
                "component": _COMPONENT,
                "nodes": len(frozen),
                "vocabulary": len(postings),
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return index

    @property
    def digest(self) -> str:
        """The node digest of the indexed nodes (equals the index manifest's ``node_digest``)."""
        return self._digest

    @property
    def nodes(self) -> tuple[BaseNode, ...]:
        return self._nodes

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    @property
    def lengths(self) -> tuple[int, ...]:
        """Source words per node, in node order."""
        return self._lengths

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._by_id

    def node(self, node_id: str) -> BaseNode:
        """The indexed node with ``node_id``; an unknown ID means the branches disagree."""
        position = self._by_id.get(node_id)
        if position is None:
            raise CandidateMismatchError(
                "a retrieval branch returned a node ID the loaded nodes do not have; the "
                "index and the nodes come from different ingestion runs."
            )
        return self._nodes[position]

    def search(
        self, query: str, *, top_k: int, where: ResolvedFilter = NO_FILTER
    ) -> tuple[LexicalHit, ...]:
        """The ``top_k`` best-scoring nodes ``where`` accepts (only scores > 0)."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise InvalidQueryError("top_k must be a positive integer.")
        started = time.perf_counter()
        hits: tuple[LexicalHit, ...] = ()
        terms = self._tokenizer.query_terms(query)
        if not where.matches_nothing and terms:
            # The filter is applied before scoring: excluded nodes never get a score.
            allowed = (
                None
                if where == NO_FILTER
                else tuple(where.accepts(node.metadata) for node in self._nodes)
            )
            total = len(self._nodes)
            scores: dict[int, float] = {}
            for term in terms:
                row = self._postings.get(term)
                if row is None:
                    continue
                weight = idf(total, len(row))
                for position, frequency in row.items():
                    if allowed is not None and not allowed[position]:
                        continue
                    gain = weight * frequency * (self._k1 + 1.0)
                    gain /= frequency + self._norms[position]
                    scores[position] = scores.get(position, 0.0) + gain
            ranked = sorted(
                ((score, self._nodes[p].node_id) for p, score in scores.items() if score > 0.0),
                key=lambda item: (-item[0], item[1]),
            )[:top_k]
            hits = tuple(
                LexicalHit(node_id, rank, float(score))
                for rank, (score, node_id) in enumerate(ranked, start=1)
            )
        logger.info(
            "bm25.done",
            extra={
                "component": _COMPONENT,
                "query_length": len(query),
                "query_terms": len(terms),
                "top_k": top_k,
                "filters": list(where.active),
                "hits": len(hits),
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return hits
