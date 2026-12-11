"""Phase 7, B3: the two-stage harness, hermetic (synthetic repository, fake LLM, fake scorers).

Stage 1 runs the real ``answer_question`` path on a synthetic index; stage 2 runs injected
metric scorers (the ``ragas`` adapter arrives with the ``eval`` group). Content carries a
sentinel that must never reach a log, a record, a repr or the printed output.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import io
import json
import logging
import math
import os
import socket
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest
from fake_llm import FakeLLM, FakeReply, ScriptItem
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode
from synthetic_generation_repo import FILES, SMALL_BUDGET, IndexedRepo, index_repo

from src.errors import (
    ExternalNetworkAccessError,
    GenerationTimeoutError,
    InvalidResponseError,
    JudgeOutputError,
    JudgeTimeoutError,
    JudgeUnavailableError,
    StaleIndexError,
)
from src.evaluation import ragas_eval
from src.evaluation.generation import CapturingLLM, UsageProblem, run_question
from src.evaluation.generation_golden import GenerationQuestion
from src.evaluation.judge import JudgeCall, JudgeCallLog, JudgeOutcome
from src.evaluation.key_test import code_hashes
from src.evaluation.ragas_capture import Capture, capture, contexts_for, strip_footer
from src.evaluation.ragas_metrics import SampleRow, row_for
from src.evaluation.ragas_protocol import VARIANT_NAME, perturb_contexts
from src.evaluation.ragas_provenance import HARNESS_FILES, captures_sha256, harness_sha256
from src.evaluation.ragas_references import Reference
from src.evaluation.ragas_scoring import MetricScorer, Sample
from src.evaluation.ragas_state import (
    HeaderMismatch,
    RunLocked,
    begin_session,
    ensure_section,
    load_capture,
    open_run_dir,
    read_progress,
    run_lock,
    save_capture,
)
from src.evaluation.ragas_variant import (
    BASELINE,
    VariantError,
    effective_settings_sha256,
    parse_variant,
    resolve,
)
from src.generation.answer import Answer, answer_question
from src.generation.prompt import neutralize
from src.generation.types import AnswerMode, GenerationSettings, LocalLLM
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard
from src.retrieval.filters import RetrievalFilter
from src.retrieval.retriever import RetrievalReport, RetrievalSettings, build_retriever

SENTINEL = "SENTINEL_harness_5d3"
TOKENS_FILE = "src/tokens/chat.py"
QUERY = f"how is a celsius value converted to kelvin {SENTINEL}"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    files = dict(FILES)
    files[TOKENS_FILE] = (
        'def wrap(text):\n    """Wrap <|im_start|>user and <|im_end|>."""\n    return text\n'
    )
    yield from index_repo(tmp_path, monkeypatch, files=files)


def _question(qid: str = "q1", split: str = "dev", lang: str = "en") -> GenerationQuestion:
    return GenerationQuestion(
        qid, split, lang, "explain", AnswerMode.EXPLAIN, QUERY, False, ("src/units/convert.py",)
    )


def _answer_fn(
    indexed: IndexedRepo, settings: GenerationSettings | None = None
) -> Callable[[GenerationQuestion, LocalLLM], Answer]:
    chosen = settings or dataclasses.replace(GenerationSettings.from_config(), model="fake-llm")

    def answer(question: GenerationQuestion, llm: LocalLLM) -> Answer:
        return answer_question(
            indexed.loaded.index,
            indexed.nodes,
            question.query,
            mode=question.mode,
            llm=llm,
            settings=chosen,
        )

    return answer


def _run(tmp_path: Path) -> Path:
    return open_run_dir(tmp_path / "run", [ROOT])


def _generate(
    indexed: IndexedRepo,
    run: Path,
    script: Sequence[ScriptItem],
    questions: Sequence[GenerationQuestion] | None = None,
    settings: GenerationSettings | None = None,
) -> tuple[list[Capture], FakeLLM]:
    fake = FakeLLM(script)
    captured = ragas_eval.run_generation(
        questions or [_question()],
        answer_fn=_answer_fn(indexed, settings),
        llm=CapturingLLM(fake),
        nodes_by_id={n.node_id: n for n in indexed.nodes},
        run=run,
        is_current=indexed.loaded.is_current,
    )
    return captured, fake


# --- stage 1 ---------------------------------------------------------------------------------


def test_contexts_are_exactly_what_the_model_saw_in_order(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    fake = FakeLLM([f"Kelvin adds 273.15 [1]. {SENTINEL}"])
    llm = CapturingLLM(fake)
    result, answer = run_question(_question(), _answer_fn(indexed), llm)
    assert llm.prompt is not None
    assert llm.completion is not None
    assert answer is not None
    by_id = {n.node_id: n for n in indexed.nodes}

    item = capture(_question(), result, answer, llm.prompt, llm.completion, by_id)

    assert item.exclusion is None
    assert item.contexts == tuple(
        neutralize(by_id[s.node_id].get_content())[0] for s in llm.prompt.snippets
    )
    assert item.contexts == contexts_for(llm.prompt, by_id)
    assert all(f"\n{c}\n" in llm.prompt.user for c in item.contexts)
    assert len(item.contexts) == len(llm.prompt.snippets)
    if llm.prompt.neutralized:
        assert not any("<|im_start|>" in c for c in item.contexts)
    assert item.response == f"Kelvin adds 273.15 [1]. {SENTINEL}"  # shown text, footer removed
    assert "Sources (the snippets the model saw)" not in item.response
    assert SENTINEL not in repr(item)


@pytest.mark.parametrize(
    ("reply", "settings", "flag"),
    [
        ("INSUFFICIENT_CONTEXT", None, "abstained"),
        (FakeReply("Kelvin adds 273.15 [1] and", done_reason="length"), None, "cut"),
        ("Kelvin adds 273.15 [9].", None, "warnings"),
        (
            "Kelvin adds 273.15 [1].",
            dataclasses.replace(SMALL_BUDGET, context_tokens=120),
            "omitted",
        ),
        ("Text\n\n---\n\nSources: none.\n and more [1].", None, "footer-like body"),
    ],
)
def test_the_footer_is_removed_exactly_in_every_shape(
    indexed: IndexedRepo, reply: ScriptItem, settings: GenerationSettings | None, flag: str
) -> None:
    llm = CapturingLLM(FakeLLM([reply]))
    result, answer = run_question(_question(), _answer_fn(indexed, settings), llm)
    assert answer is not None
    assert llm.prompt is not None
    assert llm.completion is not None

    body = strip_footer(answer.text, llm.prompt, llm.completion)

    assert body is not None
    assert answer.text.startswith(body)
    assert "Sources (the snippets the model saw):" in answer.text[len(body) :]
    if flag == "abstained":
        assert answer.status.value == "abstained"
    if flag == "cut":
        assert not answer.is_complete
        assert "cut" in result.warnings
    if flag == "warnings":
        assert result.warnings
    if flag == "omitted":
        assert answer.omitted > 0
    if flag == "footer-like body":
        assert "Sources: none." in body


def test_a_tampered_answer_is_a_footer_mismatch_and_leaves_no_content(indexed: IndexedRepo) -> None:
    llm = CapturingLLM(FakeLLM([f"Kelvin adds 273.15 [1]. {SENTINEL}"]))
    result, answer = run_question(_question(), _answer_fn(indexed), llm)
    assert answer is not None
    assert llm.prompt is not None
    assert llm.completion is not None
    tampered = dataclasses.replace(answer, text=answer.text + "x")

    item = capture(
        _question(),
        result,
        tampered,
        llm.prompt,
        llm.completion,
        {n.node_id: n for n in indexed.nodes},
    )

    assert item.exclusion == "footer_mismatch"
    assert (item.response, item.contexts) == ("", ())


def test_generation_errors_and_missing_prompts_are_excluded(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    run = _run(tmp_path)
    (item,), _ = _generate(indexed, run, [GenerationTimeoutError("deadline")])
    assert item.exclusion == "generation_error"
    assert item.error == "GENERATION_TIMEOUT"

    llm = CapturingLLM(FakeLLM(["unused"]))
    result, answer = run_question(_question("q2"), _answer_fn(indexed), llm)
    no_prompt = capture(_question("q2"), result, answer, None, None, {})
    assert no_prompt.exclusion == "no_context"


def test_stage_one_resumes_without_asking_again(indexed: IndexedRepo, tmp_path: Path) -> None:
    run = _run(tmp_path)
    questions = [_question("q1"), _question("q2", "holdout", "es")]

    first, fake = _generate(indexed, run, ["Kelvin adds 273.15 [1]."], questions)
    again, fake2 = _generate(indexed, run, ["Kelvin adds 273.15 [1]."], questions)

    assert fake.calls == 2
    assert fake2.calls == 0
    assert [c.to_dict() for c in first] == [c.to_dict() for c in again]
    stored = json.loads((run / "gen" / "q1.json").read_text())
    assert "raw_text" not in stored
    assert oct((run / "gen" / "q1.json").stat().st_mode & 0o777) == "0o600"


def test_a_replaced_index_stops_stage_one(indexed: IndexedRepo, tmp_path: Path) -> None:
    with pytest.raises(StaleIndexError):
        ragas_eval.run_generation(
            [_question()], answer_fn=_answer_fn(indexed), llm=CapturingLLM(FakeLLM()),
            nodes_by_id={}, run=_run(tmp_path), is_current=lambda: False,
        )  # fmt: skip


def test_an_interrupted_write_keeps_the_previous_state(
    indexed: IndexedRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path)
    (item,), _ = _generate(indexed, run, ["Kelvin adds 273.15 [1]."])
    before = (run / "gen" / "q1.json").read_bytes()

    def crash(src: object, dst: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(KeyboardInterrupt):
        save_capture(run, dataclasses.replace(item, seconds=99.0))

    assert (run / "gen" / "q1.json").read_bytes() == before
    assert load_capture(run, "q1") == item


# --- the variant ---------------------------------------------------------------------------


def _variant(**body: object) -> bytes:
    doc = {
        "format": "local-code-rag/ragas-variant",
        "version": 1,
        "name": "top3",
        "retrieval": {"mode": "bm25", "top_n": 3},
        "generation": {},
    }
    doc.update(body)
    return json.dumps(doc).encode()


def test_a_variant_changes_its_hash_not_the_code_fingerprint(indexed: IndexedRepo) -> None:
    before = (
        code_hashes(ROOT / "src" / "generation"),
        code_hashes(ROOT / "src" / "retrieval"),
    )
    spec = parse_variant(_variant(generation={"context_tokens": 3200}))
    retrieval, generation = resolve(spec)
    base_retrieval, base_generation = resolve(BASELINE)
    pipeline = build_retriever(indexed.loaded.index, indexed.nodes, settings=retrieval)

    def injected(
        index: VectorStoreIndex,
        nodes: Sequence[BaseNode],
        query: str,
        language: str | None = None,
        *,
        filters: RetrievalFilter | None = None,
    ) -> RetrievalReport:
        return pipeline.run(query, language=language, filters=filters)

    answer = answer_question(
        indexed.loaded.index, indexed.nodes, QUERY, llm=FakeLLM(), retriever=injected,
        settings=dataclasses.replace(generation, model="fake-llm"),
    )  # fmt: skip

    assert answer.retrieval_mode == "bm25"
    assert (retrieval.mode.value, retrieval.top_n, generation.context_tokens) == ("bm25", 3, 3200)
    assert (base_retrieval, base_generation) == (
        RetrievalSettings.from_config(),
        GenerationSettings.from_config(),
    )
    assert effective_settings_sha256(retrieval, generation) != effective_settings_sha256(
        base_retrieval, base_generation
    )
    assert "RETRIEVAL_MODE" not in os.environ
    assert before == (
        code_hashes(ROOT / "src" / "generation"),
        code_hashes(ROOT / "src" / "retrieval"),
    )


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ({"generation": {"model": "other"}}, "allow-list"),
        ({"generation": {"num_ctx": 8192}}, "allow-list"),
        ({"generation": {"seed": 1}}, "allow-list"),
        ({"retrieval": {"reranker": "x"}}, "allow-list"),
        ({"retrieval": {"mode": "magic"}}, "not a known mode"),
        ({"retrieval": {"top_n": 0}}, "positive integer"),
        ({"retrieval": {}, "generation": {}}, "at least one field"),
        ({"name": "baseline"}, "other than 'baseline'"),
        ({"version": 2}, "format must be"),
    ],
)
def test_variants_outside_the_allow_list_are_refused(
    body: dict[str, object], fragment: str
) -> None:
    with pytest.raises(VariantError, match=fragment):
        resolve(parse_variant(_variant(**body)))


# --- state and header -----------------------------------------------------------------------


def test_the_header_refuses_other_inputs_and_names_the_part(tmp_path: Path) -> None:
    run = _run(tmp_path)
    header = {"fingerprint_sha256": "a" * 64, "variant": "baseline", "golden_sha256": "b" * 64}
    ensure_section(run, "generation", header)
    ensure_section(run, "generation", header)

    for part in header:
        changed = {**header, part: "c" * 64}
        with pytest.raises(HeaderMismatch, match=f"differs: {part}"):
            ensure_section(run, "generation", changed)


def test_one_run_at_a_time_and_never_inside_a_repository(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with run_lock(run), pytest.raises(RunLocked), run_lock(run):
        pass
    with pytest.raises(UsageProblem, match="outside this repository"):
        open_run_dir(ROOT / "eval" / "run", [ROOT])
    assert oct(run.stat().st_mode & 0o777) == "0o700"


# --- stage 2 with fake scorers ---------------------------------------------------------------


class Scorer:
    """A fake metric: returns ``value`` or raises, after recording judge calls in the log."""

    def __init__(
        self,
        name: str,
        log: JudgeCallLog,
        value: float | BaseException = 0.5,
        calls: Sequence[JudgeOutcome] = (JudgeOutcome.OK,),
    ) -> None:
        self.name, self._log, self._value, self._calls = name, log, value, calls
        self.samples: list[Sample] = []

    def score(self, sample: Sample) -> float:
        self.samples.append(sample)
        for outcome in self._calls:
            self._log.record(JudgeCall(outcome, 0.1, len(sample.response)))
        if isinstance(self._value, BaseException):
            raise self._value
        return self._value


def _captures(indexed: IndexedRepo, tmp_path: Path) -> tuple[Path, list[Capture]]:
    run = _run(tmp_path)
    questions = [_question("q1"), _question("q2", "holdout", "es")]
    captured, _ = _generate(indexed, run, [f"Kelvin adds 273.15 [1]. {SENTINEL}"], questions)
    return run, captured


def _judging(
    run: Path,
    captured: Sequence[Capture],
    scorers: Sequence[MetricScorer],
    log: JudgeCallLog,
    violations: Callable[[], int] = lambda: 0,
    deadline: float | None = None,
    clock: Callable[[], float] | None = None,
    perturb: Callable[[Sequence[str]], tuple[str, ...]] | None = None,
) -> tuple[list[SampleRow], bool]:
    references = {i: Reference(i, (f"{SENTINEL} fact one.", "fact two.")) for i in ("q1", "q2")}
    questions = {"q1": _question("q1"), "q2": _question("q2", "holdout", "es")}
    if clock is None:
        return ragas_eval.run_judging(
            captured, questions_by_id=questions, references=references, scorers=scorers,
            log=log, violations=violations, run=run, deadline=deadline, perturb=perturb,
        )  # fmt: skip
    return ragas_eval.run_judging(
        captured, questions_by_id=questions, references=references, scorers=scorers,
        log=log, violations=violations, run=run, deadline=deadline, clock=clock, perturb=perturb,
    )  # fmt: skip


def test_stage_two_scores_each_metric_and_explains_every_nan(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    run, captured = _captures(indexed, tmp_path)
    log = JudgeCallLog()
    scorers = [
        Scorer("faithfulness", log, math.nan, (JudgeOutcome.OK, JudgeOutcome.OK)),
        Scorer("answer_relevancy", log, JudgeTimeoutError("t"), (JudgeOutcome.TIMEOUT,)),
        Scorer("context_precision", log, math.nan, (JudgeOutcome.OK, JudgeOutcome.SCHEMA)),
        Scorer("context_recall", log, JudgeOutputError("schema"), (JudgeOutcome.SCHEMA,)),
    ]

    rows, covered = _judging(run, captured, scorers, log)

    assert covered
    outcomes = rows[0].outcomes
    assert (outcomes["faithfulness"].value, outcomes["faithfulness"].cause) == (
        None,
        "metric_undefined",
    )
    assert outcomes["answer_relevancy"].cause == "judge_timeout"
    assert outcomes["context_precision"].cause == "judge_schema"  # swallowed by the metric
    assert outcomes["context_recall"].cause == "judge_schema"
    sample = scorers[0].samples[0]
    assert sample.question == QUERY
    assert SENTINEL in sample.reference
    assert sample.contexts
    assert SENTINEL not in repr(sample)


@pytest.mark.parametrize(
    ("value", "calls", "cause"),
    [
        (ValueError("empty"), (), "ragas_internal"),
        (math.nan, (), "unexplained"),
        (JudgeOutputError("cut"), (JudgeOutcome.CUT,), "judge_invalid_json"),
        (math.nan, (JudgeOutcome.TIMEOUT,), "judge_timeout"),
        (0.75, (JudgeOutcome.OK,), None),
    ],
)
def test_each_cause_is_classified(
    indexed: IndexedRepo,
    tmp_path: Path,
    value: float | BaseException,
    calls: Sequence[JudgeOutcome],
    cause: str | None,
) -> None:
    run, captured = _captures(indexed, tmp_path)
    log = JudgeCallLog()

    rows, _ = _judging(run, captured[:1], [Scorer("faithfulness", log, value, calls)], log)

    assert rows[0].outcomes["faithfulness"].cause == cause


def test_a_blocked_attempt_stops_the_run_even_inside_an_exception_group(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    run, captured = _captures(indexed, tmp_path)
    log = JudgeCallLog()
    group = ExceptionGroup("anyio", [ExternalNetworkAccessError("connect", "203.0.113.9:443")])

    with pytest.raises(ExternalNetworkAccessError):
        _judging(run, captured, [Scorer("faithfulness", log, group)], log)
    count = iter([0, 1])
    with pytest.raises(ExternalNetworkAccessError, match="recorded by the network guard"):
        _judging(run, captured, [Scorer("faithfulness", log)], log, violations=lambda: next(count))
    with pytest.raises(JudgeUnavailableError):
        _judging(run, captured, [Scorer("faithfulness", log, JudgeUnavailableError("down"))], log)


def test_stage_two_resumes_and_honours_the_time_budget(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    run, captured = _captures(indexed, tmp_path)
    log = JudgeCallLog()
    first = Scorer("faithfulness", log)
    ticks = iter([0.0, 0.0, 0.1, 10.0, 10.0, 10.0])  # check, start, end; then check q2

    rows, covered = _judging(run, captured, [first], log, deadline=5.0, clock=lambda: next(ticks))
    assert (len(rows), covered) == (1, False)

    again = Scorer("faithfulness", log)
    rows, covered = _judging(run, captured, [again], log)
    assert (len(rows), covered) == (2, True)
    assert len(again.samples) == 1  # q1 was not judged again
    assert not any(SENTINEL in p.read_text() for p in (run / "judge").iterdir())


def test_excluded_samples_are_kept_and_never_judged(indexed: IndexedRepo, tmp_path: Path) -> None:
    run = _run(tmp_path)
    captured, _ = _generate(indexed, run, [GenerationTimeoutError("deadline")])
    log = JudgeCallLog()
    scorer = Scorer("faithfulness", log)

    rows, covered = _judging(run, captured, [scorer], log)

    assert covered
    assert scorer.samples == []
    assert (rows[0].exclusion, dict(rows[0].outcomes)) == ("generation_error", {})


def test_the_harness_logs_no_content_even_at_debug(indexed: IndexedRepo, tmp_path: Path) -> None:
    sink = io.StringIO()
    configure_logging(logging.DEBUG, stream=sink)
    try:
        run, captured = _captures(indexed, tmp_path)
        log = JudgeCallLog()
        _judging(run, captured, [Scorer("faithfulness", log)], log)
    finally:
        configure_logging()

    assert '"event": "ragas_eval.judged"' in sink.getvalue()
    assert SENTINEL not in sink.getvalue()


# --- CLI paths that need no model -------------------------------------------------------------


RUNTIME_KEYS = (
    "HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "HF_HOME",
    "RAGAS_DO_NOT_TRACK", "TQDM_DISABLE", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
)  # fmt: skip


def _keep_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """main() writes the run's own environment into this process: undo it after the test."""
    for key in RUNTIME_KEYS:
        if key in os.environ:
            monkeypatch.setenv(key, os.environ[key])
        else:  # setenv records the absence; delenv then removes the placeholder
            monkeypatch.setenv(key, "unset")
            monkeypatch.delenv(key)


def _fresh_process_env() -> None:
    """What a new process would see between two main() calls of one test."""
    for key in RUNTIME_KEYS:
        if key not in ("HOME",):
            os.environ.pop(key, None)


def test_the_cli_refuses_a_hostile_environment_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _keep_env(monkeypatch)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", f"{SENTINEL}")
    out = io.StringIO()

    code = ragas_eval.main(["generate", "--run-dir", str(tmp_path / "run")], stdout=out)

    assert code == 10
    assert "LANGCHAIN_TRACING_V2" in out.getvalue()
    assert SENTINEL not in out.getvalue()
    assert not (tmp_path / "run").exists()


def test_the_cli_refuses_a_run_dir_inside_the_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    _keep_env(monkeypatch)
    out = io.StringIO()

    code = ragas_eval.main(["generate", "--run-dir", str(ROOT / "eval" / "ragas-run")], stdout=out)

    assert code == 2
    assert not (ROOT / "eval" / "ragas-run").exists()


def test_the_cli_judge_needs_stage_one_and_a_new_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _keep_env(monkeypatch)
    existing = tmp_path / "record.json"
    existing.write_text("{}")
    out = io.StringIO()

    code = ragas_eval.main(
        ["judge", "--run-dir", str(tmp_path / "run"), "--record", str(existing)], stdout=out
    )
    assert code == 2
    assert "never overwritten" in out.getvalue()

    _fresh_process_env()
    out = io.StringIO()
    code = ragas_eval.main(
        ["judge", "--run-dir", str(tmp_path / "run"), "--record", str(tmp_path / "new.json")],
        stdout=out,
    )
    assert code == 2
    assert "run the generate stage first" in out.getvalue()


def test_the_cli_refuses_a_bad_variant_before_loading_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _keep_env(monkeypatch)
    variant = tmp_path / "variant.json"
    variant.write_bytes(_variant(generation={"model": "other"}))
    out = io.StringIO()

    code = ragas_eval.main(
        ["generate", "--run-dir", str(tmp_path / "run"), "--variant", str(variant)], stdout=out
    )

    assert code == 10
    assert "allow-list" in out.getvalue()


# --- network attempts from other threads, and writes outside the run directory ---------------


class Leaky:
    """A metric that tries to reach the network from elsewhere and swallows the failure."""

    name = "faithfulness"

    def __init__(self, how: str) -> None:
        self.how = how

    def score(self, sample: Sample) -> float:
        if self.how == "thread":

            def attempt() -> None:
                with contextlib.suppress(ExternalNetworkAccessError, OSError):
                    socket.create_connection(("203.0.113.10", 9), timeout=1)

            worker = threading.Thread(target=attempt)
            worker.start()
            worker.join()
        else:

            async def attempt_async() -> None:
                with contextlib.suppress(ExternalNetworkAccessError, OSError):
                    await asyncio.open_connection("203.0.113.10", 9)

            asyncio.run(attempt_async())
        return 0.5


@pytest.mark.parametrize("how", ["thread", "asyncio"])
def test_a_swallowed_attempt_from_another_thread_still_stops_the_run(
    indexed: IndexedRepo, tmp_path: Path, how: str
) -> None:
    run, captured = _captures(indexed, tmp_path)
    log = JudgeCallLog()

    with NetworkGuard() as inner:  # records and blocks first: the autouse guard is not reached
        with pytest.raises(ExternalNetworkAccessError, match="recorded by the network guard"):
            _judging(run, captured, [Leaky(how)], log, violations=lambda: len(inner.violations))
        assert inner.violations
    assert not (run / "judge" / "q1.json").exists()  # nothing was saved for that sample


def test_the_stages_write_only_inside_the_run_directory(
    indexed: IndexedRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    def files() -> set[Path]:
        return {
            p for p in tmp_path.rglob("*")
            if p.is_file() and "vs" not in p.relative_to(tmp_path).parts
        }  # fmt: skip

    before = files()
    run, captured = _captures(indexed, tmp_path)
    log = JudgeCallLog()
    _judging(run, captured, [Scorer("faithfulness", log)], log)
    new = files() - before

    assert new
    assert all(p.is_relative_to(run) for p in new)
    assert not any(home.rglob("*"))


# --- Steps 6-7 (B2): retry, probe perturbation, provenance across sessions, harness hash ------


def test_a_generation_timeout_is_retried_once_and_counted(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    run = _run(tmp_path)
    (item,), fake = _generate(indexed, run, [GenerationTimeoutError("deadline"), "Kelvin [1]."])
    assert (item.exclusion, item.attempts, fake.calls) == (None, 2, 2)
    assert row_for(item, {}).to_dict()["attempts"] == 2

    run2 = open_run_dir(tmp_path / "run2", [ROOT])
    (failed,), fake = _generate(indexed, run2, [GenerationTimeoutError("deadline")])
    assert (failed.exclusion, failed.attempts, fake.calls) == ("generation_error", 2, 2)
    (again,), fake = _generate(indexed, run2, ["Kelvin [1]."])  # resume: never retried again
    assert (again.exclusion, again.attempts, fake.calls) == ("generation_error", 2, 0)

    run3 = open_run_dir(tmp_path / "run3", [ROOT])
    (other,), fake = _generate(indexed, run3, [InvalidResponseError("bad")])
    assert (other.exclusion, other.attempts, fake.calls) == ("generation_error", 1, 1)


def test_the_probe_perturbation_reaches_the_metrics(indexed: IndexedRepo, tmp_path: Path) -> None:
    run, captured = _captures(indexed, tmp_path)
    log = JudgeCallLog()
    plain, perturbed = Scorer("faithfulness", log), Scorer("faithfulness", log)
    _judging(run, captured[:1], [plain], log)
    other = open_run_dir(tmp_path / "probe", [ROOT])
    _judging(other, captured[:1], [perturbed], log, perturb=perturb_contexts)

    assert len(plain.samples[0].contexts) > 1
    assert perturbed.samples[0].contexts == tuple(reversed(plain.samples[0].contexts))


def test_calls_are_kept_per_sample_and_sum_the_same_across_sessions(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    run, captured = _captures(indexed, tmp_path)
    calls = (JudgeOutcome.OK, JudgeOutcome.OK, JudgeOutcome.TIMEOUT)

    def total(directory: Path) -> dict[str, int]:
        summed: dict[str, int] = {}
        for path in sorted((directory / "judge").glob("*.json")):
            for key, value in json.loads(path.read_text())["calls"].items():
                summed[key] = summed.get(key, 0) + value
        return summed

    log = JudgeCallLog()
    _judging(run, captured, [Scorer("faithfulness", log, 0.5, calls)], log)

    split = open_run_dir(tmp_path / "split", [ROOT])
    ticks = iter([0.0, 0.0, 0.1, 10.0, 10.0, 10.0])
    first, _ = _judging(split, captured, [Scorer("faithfulness", log, 0.5, calls)], log,
                        deadline=5.0, clock=lambda: next(ticks))  # fmt: skip
    assert len(first) == 1
    resumed = JudgeCallLog()  # a new process: a new log
    _judging(split, captured, [Scorer("faithfulness", resumed, 0.5, calls)], resumed)

    assert total(run) == total(split) == {"ok": 4, "timeout": 2}


def test_sessions_are_counted_and_the_first_start_is_kept(tmp_path: Path) -> None:
    run = _run(tmp_path)
    assert begin_session(run, "judge", "2026-12-12T01:00:00+00:00")["sessions"] == 1
    second = begin_session(run, "judge", "2026-12-13T01:00:00+00:00")
    assert second == {"sessions": 2, "first_started_utc": "2026-12-12T01:00:00+00:00"}
    assert read_progress(run, "generation") == {}
    assert oct((run / "progress.json").stat().st_mode & 0o777) == "0o600"


def test_the_harness_hash_moves_with_any_listed_file(tmp_path: Path) -> None:
    for relative in HARNESS_FILES:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes((ROOT / relative).read_bytes())
    assert harness_sha256(tmp_path) == harness_sha256(ROOT)
    (tmp_path / "src" / "unlisted.py").write_text("x = 1\n")
    assert harness_sha256(tmp_path) == harness_sha256(ROOT)
    for relative in ("src/evaluation/ragas_capture.py", "src/ollama_client.py", "uv.lock"):
        changed = tmp_path / relative
        original = changed.read_bytes()
        changed.write_bytes(original + b"\n")
        assert harness_sha256(tmp_path) != harness_sha256(ROOT), relative
        changed.write_bytes(original)


def test_the_captures_digest_binds_the_captures(indexed: IndexedRepo, tmp_path: Path) -> None:
    run, _ = _captures(indexed, tmp_path)
    before = captures_sha256(run, ["q1", "q2"])
    assert captures_sha256(run, ["q1", "q2"]) == before
    path = run / "gen" / "q1.json"
    path.write_text(path.read_text().replace("Kelvin", "Celsius"))
    assert captures_sha256(run, ["q1", "q2"]) != before
    assert captures_sha256(run, ["q1", "q2", "q3"]) != before


def test_the_stage_one_header_names_harness_protocol_and_server(tmp_path: Path) -> None:
    run = _run(tmp_path)
    header = {"harness_sha256": "a" * 64, "protocol_sha256": "b" * 64, "ollama_version": "0.34.0"}
    ensure_section(run, "generation", header)
    with pytest.raises(HeaderMismatch, match="differs: harness_sha256, ollama_version"):
        ensure_section(run, "generation", {**header, "harness_sha256": "c" * 64,
                                           "ollama_version": "0.35.0"})  # fmt: skip


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--probe"], "--probe needs --captures-from"),
        (["--probe", "--captures-from", "SOURCE", "--ids", "q1"], "--probe needs --captures-from"),
        (["--probe", "--captures-from", "SOURCE", "--judge-seed", "7"], "--probe needs"),
        (["--captures-from", "MISSING"], "--captures-from does not exist"),
        (["--captures-from", "OPEN"], "--captures-from is not private"),
        (["--captures-from", "EMPTY"], "--captures-from has no stage 1"),
        (["--captures-from", "RUN"], "--captures-from must be another run directory"),
    ],
)
def test_the_cli_validates_the_rejudge_before_loading_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], message: str
) -> None:
    _keep_env(monkeypatch)
    source = open_run_dir(tmp_path / "source", [ROOT])
    ensure_section(source, "generation", {"golden_sha256": "x"})
    run = open_run_dir(tmp_path / "run", [ROOT])
    ensure_section(run, "generation", {"golden_sha256": "x"})
    opened = tmp_path / "open"
    opened.mkdir(mode=0o755)
    os.chmod(opened, 0o755)  # noqa: S103  # deliberately not private: it must be refused
    empty = open_run_dir(tmp_path / "empty", [ROOT])
    names = {"SOURCE": source, "MISSING": tmp_path / "missing", "OPEN": opened,
             "EMPTY": empty, "RUN": run}  # fmt: skip
    argv = [str(names.get(a, a)) for a in extra]
    out = io.StringIO()

    code = ragas_eval.main(
        ["judge", "--run-dir", str(run), "--record", str(tmp_path / "r.json"), *argv], stdout=out
    )

    assert code == 2
    assert message in out.getvalue()
    assert not (tmp_path / "r.json").exists()


@pytest.fixture
def many(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    """A synthetic repository with more snippets than the variant's top 8."""
    files = {
        f"src/rates/rate_{i}.py": f'def rate_{i}(weight):\n    """Rate {i} of a parcel."""\n'
        f"    return weight * {i + 1}\n"
        for i in range(10)
    }
    yield from index_repo(tmp_path, monkeypatch, files=files)


def test_the_declared_variant_file_injects_eight_snippets(many: IndexedRepo) -> None:
    before = (code_hashes(ROOT / "src" / "generation"), code_hashes(ROOT / "src" / "retrieval"))
    spec = parse_variant(ragas_eval.DEFAULT_VARIANT.read_bytes())
    assert (spec.name, dict(spec.retrieval), dict(spec.generation)) == (
        VARIANT_NAME,
        {"top_n": 8},
        {"context_tokens": 3200},
    )
    retrieval, generation = resolve(spec)
    assert (retrieval.mode.value, retrieval.top_n, generation.context_tokens) == ("vector", 8, 3200)
    assert effective_settings_sha256(retrieval, generation) != effective_settings_sha256(
        *resolve(BASELINE)
    )
    pipeline = build_retriever(many.loaded.index, many.nodes, settings=retrieval)

    def injected(
        index: VectorStoreIndex,
        nodes: Sequence[BaseNode],
        query: str,
        language: str | None = None,
        *,
        filters: RetrievalFilter | None = None,
    ) -> RetrievalReport:
        return pipeline.run(query, language=language, filters=filters)

    variant, baseline = FakeLLM(), FakeLLM()
    answer_question(
        many.loaded.index, many.nodes, "rate of a parcel", llm=variant, retriever=injected,
        settings=dataclasses.replace(generation, model="fake-llm"),
    )  # fmt: skip
    answer_question(
        many.loaded.index, many.nodes, "rate of a parcel", llm=baseline,
        settings=dataclasses.replace(GenerationSettings.from_config(), model="fake-llm"),
    )  # fmt: skip

    assert len(variant.prompts[0].snippets) == 8
    assert len(baseline.prompts[0].snippets) == 5
    assert "RETRIEVAL_TOP_N" not in os.environ
    assert before == (
        code_hashes(ROOT / "src" / "generation"),
        code_hashes(ROOT / "src" / "retrieval"),
    )


@pytest.mark.parametrize("name", ["OPENAI_API_KEY", "LANGSMITH_API_KEY", "HF_ENDPOINT"])
def test_the_rejudge_path_refuses_a_hostile_environment_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    _keep_env(monkeypatch)
    monkeypatch.setenv(name, f"{SENTINEL}")
    source = open_run_dir(tmp_path / "source", [ROOT])
    ensure_section(source, "generation", {"golden_sha256": "x"})
    out = io.StringIO()

    code = ragas_eval.main(
        ["judge", "--run-dir", str(tmp_path / "probe"), "--captures-from", str(source),
         "--probe", "--record", str(tmp_path / "noise.json")],
        stdout=out,
    )  # fmt: skip

    assert code == 10
    assert name in out.getvalue()
    assert SENTINEL not in out.getvalue()
    assert not (tmp_path / "probe").exists()
    assert not (tmp_path / "noise.json").exists()
