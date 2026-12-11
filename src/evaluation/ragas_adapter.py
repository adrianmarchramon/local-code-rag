"""Phase 7, Steps 2 and 4 (B2): the only module of this project that imports ``ragas``.

It binds RAGAS 0.4.4's collections API (``ragas.metrics.collections``) to the project's local
judge and embedder, with nothing resolved by default:

* :class:`JudgeLLM` implements ``InstructorBaseRagasLLM``: the metric's response model gives a
  JSON schema, :meth:`src.evaluation.judge.LocalJudge.complete_json` asks the frozen model for
  JSON that follows it (Ollama's ``format``) and pydantic validates the answer. A violation is
  :class:`~src.errors.JudgeOutputError`, never a fallback. ``agenerate`` runs the call inline:
  one judge call at a time, no thread, so the network guard sees everything in one place.
* :class:`RecipeEmbedding` implements ``BaseRagasEmbedding`` with the project's embedding
  recipe, reused, not copied: :class:`src.indexing.embeddings.OllamaEmbeddingAdapter`
  (``nomic-embed-text``, its verified digest, ``truncate=False``), built with ``retries=0``.
  Answer relevancy compares two questions, so both sides take the query prefix
  (``search_query: ``, owner's F7-G2).
* :func:`build_scorers` is the single factory of the four metrics, each with the judge (and the
  embedder where the metric needs one) passed explicitly: faithfulness, answer relevancy with
  ``strictness=1`` (owner's F7-P5: a deterministic judge would write the same question three
  times), context precision with the owner's reference, and context recall. RAGAS itself
  refuses a metric without them (``ValueError``); ``evaluate()``, ``llm_factory`` and
  ``embedding_factory`` are never used (a static test enforces it).

Each scorer runs ``ascore`` with ``asyncio.run`` in the calling (main) thread and returns the
value, or NaN when RAGAS gives none; the harness explains every NaN
(:mod:`src.evaluation.ragas_scoring`).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, TypeVar

from pydantic import BaseModel
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from src.evaluation.ragas_scoring import MetricScorer, Sample

if TYPE_CHECKING:
    from src.evaluation.judge import LocalJudge
    from src.indexing.embeddings import EmbeddingClient, OllamaEmbeddingAdapter

STRICTNESS: Final = 1
ModelT = TypeVar("ModelT", bound=BaseModel)
_FIELDS: Final = {
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "answer_relevancy": ("user_input", "response"),
    "context_precision": ("user_input", "reference", "retrieved_contexts"),
    "context_recall": ("user_input", "retrieved_contexts", "reference"),
}


class JudgeLLM(InstructorBaseRagasLLM):
    """RAGAS's structured-output LLM, answered by the local judge (see the module docstring)."""

    def __init__(self, judge: LocalJudge) -> None:
        self.judge = judge

    def generate(self, prompt: str, response_model: type[ModelT]) -> ModelT:
        return self.judge.complete_json(
            prompt, response_model.model_json_schema(), response_model.model_validate_json
        )

    async def agenerate(self, prompt: str, response_model: type[ModelT]) -> ModelT:
        return self.generate(prompt, response_model)


class RecipeEmbedding(BaseRagasEmbedding):
    """RAGAS's embedder over the project's recipe (query prefix, ``truncate=False``)."""

    def __init__(self, embedder: OllamaEmbeddingAdapter) -> None:
        super().__init__(cache=None)
        self.embedder = embedder

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return list(self.embedder.get_query_embedding(text))

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embed_text(text)


class _Scorer:
    """One metric, as :class:`~src.evaluation.ragas_scoring.MetricScorer`."""

    def __init__(self, name: str, metric: Any, fields: Sequence[str]) -> None:
        self._name = name
        self.metric = metric
        self._fields = tuple(fields)

    @property
    def name(self) -> str:
        return self._name

    def score(self, sample: Sample) -> float:
        available = {
            "user_input": sample.question,
            "response": sample.response,
            "retrieved_contexts": list(sample.contexts),
            "reference": sample.reference,
        }
        result = asyncio.run(self.metric.ascore(**{f: available[f] for f in self._fields}))
        value = getattr(result, "value", None)
        return math.nan if value is None else float(value)


def build_embedder(
    client: EmbeddingClient | None = None, *, verify: bool = True
) -> RecipeEmbedding:
    """The project's embedder for RAGAS; ``verify`` checks the local model's digest (I/O)."""
    from src import config
    from src.indexing.embeddings import OllamaEmbeddingAdapter, recipe_for
    from src.ollama_client import OllamaHttpClient

    adapter = OllamaEmbeddingAdapter(
        client or OllamaHttpClient(config.OLLAMA_BASE_URL, config.REQUEST_TIMEOUT),
        recipe_for(config.EMBEDDING_MODEL),
        retries=0,
    )
    if verify:
        adapter.identity()  # an unverified model behind the name fails here (exit 13)
    return RecipeEmbedding(adapter)


def build_scorers(
    judge: LocalJudge, *, embedder: BaseRagasEmbedding | None = None
) -> list[MetricScorer]:
    """The four metrics, in the order the harness runs them, with explicit judge and embedder."""
    llm = JudgeLLM(judge)
    embeddings = build_embedder() if embedder is None else embedder
    return [
        _Scorer("faithfulness", Faithfulness(llm=llm), _FIELDS["faithfulness"]),
        _Scorer(
            "answer_relevancy",
            AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=STRICTNESS),
            _FIELDS["answer_relevancy"],
        ),
        _Scorer("context_precision", ContextPrecision(llm=llm), _FIELDS["context_precision"]),
        _Scorer("context_recall", ContextRecall(llm=llm), _FIELDS["context_recall"]),
    ]
