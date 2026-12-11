"""Phase 7, B2: the RAGAS adapter with ragas 0.4.4 against a fake Ollama on loopback.

The real collections metrics, the real judge and embedder clients, no model: the fake answers
every structured call with a valid instance of the schema it is given. Counts the judge's
calls per metric and checks that every NaN gets a cause and no content reaches a log.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator

import pytest
from fake_ollama import FakeOllama
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

from src.evaluation.judge import JudgeConfig, LocalJudge
from src.evaluation.ragas_adapter import (
    STRICTNESS,
    JudgeLLM,
    RecipeEmbedding,
    build_scorers,
)
from src.evaluation.ragas_env import contain_third_party_loggers
from src.evaluation.ragas_scoring import METRICS, Sample, score_sample_metric
from src.generation.types import GenerationSettings
from src.indexing.embeddings import OllamaEmbeddingAdapter, recipe_for
from src.logging_config import configure_logging
from src.ollama_client import OllamaHttpClient, OllamaStreamClient

SENTINEL = "SENTINEL_adapter_6f2"


def _sample(contexts: int) -> Sample:
    return Sample(
        id="q1",
        question=f"what does f1 return {SENTINEL}",
        response=f"f1 returns x plus one [1]. It is defined in a module. {SENTINEL}",
        contexts=tuple(f"def f{i}(x):\n    return x + {i}  # {SENTINEL}" for i in range(contexts)),
        reference=f"f1 returns x plus 1. f1 takes one argument. {SENTINEL}",
    )


@pytest.fixture
def fake() -> Iterator[FakeOllama]:
    with FakeOllama() as server:
        yield server


def _judge(fake: FakeOllama) -> LocalJudge:
    config = JudgeConfig.default(GenerationSettings.from_config())
    return LocalJudge(
        config,
        stream=OllamaStreamClient(fake.base_url),
        client=OllamaHttpClient(fake.base_url, 10.0),
    )


def _embedder(fake: FakeOllama) -> RecipeEmbedding:
    client = OllamaHttpClient(fake.base_url, 10.0)
    return RecipeEmbedding(
        OllamaEmbeddingAdapter(client, recipe_for("nomic-embed-text"), retries=0)
    )


def test_the_factory_wires_the_local_judge_and_embedder_into_every_metric(fake: FakeOllama) -> None:
    judge, embedder = _judge(fake), _embedder(fake)

    scorers = build_scorers(judge, embedder=embedder)

    assert [s.name for s in scorers] == list(METRICS)
    for scorer in scorers:
        metric = scorer.metric  # type: ignore[attr-defined]  # the adapter's own scorer
        assert isinstance(metric.llm, JudgeLLM)
        assert metric.llm.judge is judge
    relevancy = scorers[1].metric  # type: ignore[attr-defined]
    assert relevancy.embeddings is embedder
    assert relevancy.strictness == STRICTNESS == 1


def test_ragas_refuses_a_metric_without_the_judge_or_the_embedder(fake: FakeOllama) -> None:
    with pytest.raises(ValueError, match="InstructorLLM"):
        Faithfulness(llm=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="embeddings"):
        AnswerRelevancy(llm=JudgeLLM(_judge(fake)), embeddings=None)  # type: ignore[arg-type]


@pytest.mark.parametrize(("contexts", "precision_calls"), [(5, 5), (8, 8)])
def test_the_four_metrics_end_to_end_and_their_calls(
    fake: FakeOllama, contexts: int, precision_calls: int
) -> None:
    judge = _judge(fake)
    scorers = build_scorers(judge, embedder=_embedder(fake))
    calls: dict[str, int] = {}
    embeds: dict[str, int] = {}

    for scorer in scorers:
        before, before_embed = (
            len(fake.generate_calls()),
            len([c for c in fake.calls if c.path == "/api/embed"]),
        )
        outcome = score_sample_metric(
            scorer, _sample(contexts), log=judge.log, violations=lambda: 0
        )
        calls[scorer.name] = len(fake.generate_calls()) - before
        embeds[scorer.name] = len([c for c in fake.calls if c.path == "/api/embed"]) - before_embed
        assert (outcome.value is not None and 0.0 <= outcome.value <= 1.0) or outcome.cause

    assert calls == {
        "faithfulness": 2,
        "answer_relevancy": STRICTNESS,
        "context_precision": precision_calls,
        "context_recall": 1,
    }
    assert embeds["answer_relevancy"] == 2
    assert sum(embeds.values()) == 2
    assert all(call.schema_sent for call in fake.generate_calls())
    embedded = [c for c in fake.calls if c.path == "/api/embed"]
    assert all(text.startswith("search_query: ") for c in embedded for text in c.inputs)
    assert all(c.truncate is False for c in embedded)


@pytest.mark.parametrize(
    ("behaviour", "cause"),
    [
        ("malformed", "judge_invalid_json"),
        ("schema", "judge_schema"),
        ("cut", "judge_invalid_json"),
    ],
)
def test_judge_failures_inside_ragas_become_causes(behaviour: str, cause: str) -> None:
    with FakeOllama(behaviour=behaviour) as server:
        judge = _judge(server)
        (faithfulness, *_) = build_scorers(judge, embedder=_embedder(server))

        outcome = score_sample_metric(faithfulness, _sample(5), log=judge.log, violations=lambda: 0)

    assert (outcome.value, outcome.cause) == (None, cause)
    assert outcome.calls == 1  # no retry


def test_no_content_reaches_a_log_even_at_debug(fake: FakeOllama) -> None:
    sink = io.StringIO()
    configure_logging(logging.DEBUG, stream=sink)
    try:
        contain_third_party_loggers()
        for name in ("ragas", "httpx", "httpcore", "instructor"):
            logging.getLogger(name).setLevel(logging.DEBUG)
        judge = _judge(fake)
        for scorer in build_scorers(judge, embedder=_embedder(fake)):
            score_sample_metric(scorer, _sample(5), log=judge.log, violations=lambda: 0)
    finally:
        for name in ("ragas", "httpx", "httpcore", "instructor"):
            logging.getLogger(name).setLevel(logging.WARNING)
        configure_logging()

    assert '"event": "judge.call"' in sink.getvalue()
    assert SENTINEL not in sink.getvalue()
