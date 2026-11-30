"""Phase 4, Step 1: the limit of purely semantic search on identifiers (needs Ollama).

nomic-embed-text is uncased (decision 13.3): identifiers that differ only in their case get
the same query vector, so no vector search can tell a constant from a variable of the same
name. This makes that limit executable with the real local model and the recipe's query
prefix. The control pair (two different names) shows the comparison can fail. Synthetic
names only; no corpus text.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from src.indexing.embeddings import get_embedding_model

pytestmark = pytest.mark.integration


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_identifiers_that_differ_only_in_case_are_indistinguishable_to_the_embedder() -> None:
    model = get_embedding_model()
    upper = model.get_query_embedding("MAX_RETRIES")
    lower = model.get_query_embedding("max_retries")
    other = model.get_query_embedding("parse_config")

    assert _cosine(upper, lower) > 0.9999
    # Control: a different identifier is clearly another vector, so the check can fail.
    assert _cosine(upper, other) < 0.99
