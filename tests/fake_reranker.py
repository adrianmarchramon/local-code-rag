"""Deterministic fake reranker for tests (Phase 4, Step 3): no model, no onnxruntime.

The logit of a candidate is the number of distinct lower-cased query words found in its
pair document (path, symbol and text), so rankings mean something and never change between
processes. Ties break by node ID, like the real reranker. Not a test module.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Final

from src.retrieval.reranker import Candidate, RerankResult, Scored, pair_document, sigmoid

_WORD: Final = re.compile(r"\w+")


class FakeReranker:
    def __init__(self) -> None:
        self.calls: list[int] = []  # candidates per call (never the text)

    @property
    def name(self) -> str:
        return "fake-reranker"

    def rerank(self, query: str, candidates: Sequence[Candidate], top_n: int) -> RerankResult:
        started = time.perf_counter()
        self.calls.append(len(candidates))
        words = {w.lower() for w in _WORD.findall(query)}
        logits = {
            c.node_id: float(len(words & {w.lower() for w in _WORD.findall(pair_document(c))}))
            for c in candidates
        }
        ranked = sorted(logits.items(), key=lambda item: (-item[1], item[0]))[:top_n]
        return RerankResult(
            ranked=tuple(Scored(n, lg, sigmoid(lg), False) for n, lg in ranked),
            scored=len(candidates),
            truncated=0,
            batches=1 if candidates else 0,
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
