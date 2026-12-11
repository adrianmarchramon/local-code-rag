"""Phase 7 (Steps 1-5): the RAGAS evaluation harness and its CLI.

``python -m src.evaluation.ragas_eval {check,generate,judge}``; ``make ragas-check``,
``ragas-generate`` and ``ragas-judge`` (options only through ``RAGAS_*_FLAGS``).

* ``check``: the owner's references against the generation golden file; counts and IDs only;
  offline, read-only (no index, no Ollama, no ``ragas``). Exit 0 valid, 2 invalid.
* ``generate`` (stage 1): every eligible question (the answerable ``explain``/``identifier``
  ones of golden v2, owner's F7-P5) through :func:`src.generation.answer.answer_question`, the
  path the API serves, observed by :class:`~src.evaluation.generation.CapturingLLM`; the
  verified index loaded once (never rebuilt) and ``is_current()`` checked between questions;
  the frozen fingerprint checked first (in-process, against
  ``eval/generation_frozen_v2.json``: a mismatch is exit 13 and nothing runs). The variant, if
  any, is injected through ``settings=`` and ``retriever=`` only. The shown answer without its
  footer and the contexts the model saw go to the private run directory.
* ``judge`` (stage 2): the four metrics on every captured sample, one call at a time, through
  the local judge; the state is saved per sample, so an interrupted run resumes; the numeric
  record is written at the end (``partial`` when it does not cover every eligible question).

Start-up, in this order: JSON logging with the third-party loggers contained; the inherited
environment checked (``OPENAI_*``, ``LANGCHAIN_*``, ``LANGSMITH_*``, ``HF_*`` refused); the private
run directory (0700, outside both repositories); the run's own ``HOME``, ``XDG_*``, ``HF_HOME``
and ``RAGAS_DO_NOT_TRACK=true``; ``configure_local_models()`` (LlamaIndex's globals pinned, its
optional LangChain bridge blocked); the network guard, entered once, in the main thread, for the
whole run (library functions never enter it: under pytest the autouse guard is the one); the
run lock. Nothing here prints or logs a question, a reference, an answer, a context or a judge
output.

Exit codes: 0 done; 1 the judge stage did not cover its selection (time budget); 2 usage
(including a run directory started with other inputs, a missing reference, an existing
record); 13 the frozen fingerprint or the corpus commit does not match; the infrastructure
codes of :func:`src.indexing.build_index.exit_code_for` (10, 11, 13, 14, 35, 40-42, ...).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

from src.errors import (
    ConfigurationError,
    GoldenQueriesError,
    LocalStackError,
    ReferencesError,
    StaleIndexError,
)
from src.evaluation.generation import InputMismatch, UsageProblem
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard

if TYPE_CHECKING:
    from llama_index.core import VectorStoreIndex
    from llama_index.core.schema import BaseNode

    from src.evaluation.generation import AnswerFn, CapturingLLM
    from src.evaluation.generation_golden import GenerationGolden, GenerationQuestion
    from src.evaluation.judge import JudgeCallLog
    from src.evaluation.ragas_capture import Capture
    from src.evaluation.ragas_metrics import SampleRow
    from src.evaluation.ragas_references import Reference
    from src.evaluation.ragas_scoring import MetricScorer
    from src.generation.answer import Answer
    from src.generation.types import GenerationSettings, LocalLLM
    from src.indexing.loading import LoadResult
    from src.retrieval.filters import RetrievalFilter

logger = logging.getLogger(__name__)
_COMPONENT: Final = "evaluation"
_PROJECT_ROOT: Final = Path(__file__).absolute().parents[2]
DEFAULT_GOLDEN: Final = _PROJECT_ROOT / "eval" / "generation_golden_v2.json"
DEFAULT_REFERENCES: Final = _PROJECT_ROOT / "eval" / "ragas_references.json"
DEFAULT_FROZEN: Final = _PROJECT_ROOT / "eval" / "generation_frozen_v2.json"
EXIT_OK: Final = 0
EXIT_INCOMPLETE: Final = 1
EXIT_USAGE: Final = 2
EXIT_CONFIGURATION: Final = 10
EXIT_MISMATCH: Final = 13
EXIT_EXTERNAL_NETWORK: Final = 14


# --- stage 1: generate and capture ---------------------------------------------------------


def run_generation(
    questions: Sequence[GenerationQuestion],
    *,
    answer_fn: AnswerFn,
    llm: CapturingLLM,
    nodes_by_id: Mapping[str, BaseNode],
    run: Path,
    is_current: Callable[[], bool],
) -> list[Capture]:
    """Answer and capture every question not captured yet (resumable)."""
    from src.evaluation.generation import run_question
    from src.evaluation.ragas_capture import capture
    from src.evaluation.ragas_state import load_capture, save_capture

    captured: list[Capture] = []
    for question in questions:
        if not is_current():
            raise StaleIndexError("the index changed during the evaluation; run it again")
        item = load_capture(run, question.id)
        if item is None:
            result, answer = run_question(question, answer_fn, llm)
            item = capture(question, result, answer, llm.prompt, llm.completion, nodes_by_id)
            save_capture(run, item)
        logger.info(
            "ragas_eval.generated",
            extra={
                "component": _COMPONENT,
                "id": question.id,
                "seconds": item.seconds,
                "exclusion": item.exclusion,
                "snippets": item.snippets,
            },
        )
        captured.append(item)
    return captured


# --- stage 2: judge ------------------------------------------------------------------------


def run_judging(
    captures: Sequence[Capture],
    *,
    questions_by_id: Mapping[str, GenerationQuestion],
    references: Mapping[str, Reference],
    scorers: Sequence[MetricScorer],
    log: JudgeCallLog,
    violations: Callable[[], int],
    run: Path,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[list[SampleRow], bool]:
    """Judge every capture not judged yet; (rows, covered everything) (resumable)."""
    from src.evaluation.ragas_metrics import row_for
    from src.evaluation.ragas_scoring import MetricOutcome, Sample, score_sample_metric
    from src.evaluation.ragas_state import load_judged, save_judged

    rows: list[SampleRow] = []
    for item in captures:
        stored = load_judged(run, item.id)
        if stored is not None:
            raw = stored.get("metrics")
            outcomes = {
                name: MetricOutcome(**value)  # written by MetricOutcome.to_dict()
                for name, value in (raw.items() if isinstance(raw, dict) else ())
            }
            rows.append(row_for(item, outcomes))
            continue
        if deadline is not None and clock() >= deadline:
            return rows, False
        outcomes = {}
        if item.exclusion is None:
            sample = Sample(
                item.id,
                questions_by_id[item.id].query,
                item.response,
                item.contexts,
                references[item.id].text,
            )
            for scorer in scorers:  # in sequence, one judge call at a time
                outcomes[scorer.name] = score_sample_metric(
                    scorer, sample, log=log, violations=violations, clock=clock
                )
        save_judged(
            run, item.id, {"id": item.id, "metrics": {n: o.to_dict() for n, o in outcomes.items()}}
        )
        logger.info(
            "ragas_eval.judged",
            extra={
                "component": _COMPONENT,
                "id": item.id,
                "exclusion": item.exclusion,
                "nan": sum(1 for o in outcomes.values() if o.value is None),
                "calls": sum(o.calls for o in outcomes.values()),
            },
        )
        rows.append(row_for(item, outcomes))
    return rows, True


# --- CLI -------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation.ragas_eval",
        description="RAGAS evaluation with a local judge (Phase 7). Prints numbers only.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="validate the references against the golden file (counts only, offline)"
    )
    check.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    check.add_argument("--references", type=Path, default=DEFAULT_REFERENCES)
    for name, help_text in (
        ("generate", "stage 1: answer and capture through answer_question (real index)"),
        ("judge", "stage 2: the four RAGAS metrics with the local judge; writes the record"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--run-dir", type=Path, required=True, help="private run directory")
        sub.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
        sub.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
        sub.add_argument("--repo", type=Path, help="repository root (default: REPO_PATH)")
        sub.add_argument("--rules-file", type=Path, help="default: INGEST_IGNORE_FILE")
        sub.add_argument("--ids", help="comma-separated subset of the eligible question IDs")
    generate = commands.choices["generate"]
    generate.add_argument("--variant", type=Path, help="a declared variant file (Step 6)")
    judge = commands.choices["judge"]
    judge.add_argument("--references", type=Path, default=DEFAULT_REFERENCES)
    judge.add_argument("--judge-seed", type=int, default=None, help="default: the generation seed")
    judge.add_argument("--max-hours", type=float, default=None, help="stop cleanly after this")
    judge.add_argument("--record", type=Path, required=True, help="new numeric record (eval/...)")
    judge.add_argument("--overwrite", action="store_true", help="only with the owner's OK")
    return parser


def _fail(out: TextIO, code: int, reason: str | Exception) -> int:
    logger.error(
        "ragas_eval.failed",
        extra={"component": _COMPONENT, "exit_code": code, "error_type": type(reason).__name__},
    )
    out.write(f"[FAIL] ragas evaluation: {reason}\nRESULT: FAIL (exit {code})\n")
    return code


def run_check(golden_path: Path, references_path: Path, out: TextIO) -> int:
    """``check``: parse both files, bind them and print counts and IDs only."""
    from src.evaluation.generation_golden import parse_generation_golden
    from src.evaluation.ragas_references import check_lines, parse_references
    from src.generation.types import GenerationSettings

    try:
        settings = GenerationSettings.from_config()
    except ConfigurationError as error:
        return _fail(out, EXIT_CONFIGURATION, error)
    try:
        golden_bytes = golden_path.read_bytes()
    except OSError as error:
        return _fail(out, EXIT_USAGE, f"cannot read the golden file ({type(error).__name__})")
    try:
        references_bytes = references_path.read_bytes()
    except OSError as error:
        return _fail(out, EXIT_USAGE, f"cannot read the references file ({type(error).__name__})")
    try:
        golden = parse_generation_golden(golden_bytes, settings=settings)
        references = parse_references(references_bytes)
        lines, ok = check_lines(references, golden)
    except (GoldenQueriesError, ReferencesError) as error:
        return _fail(out, EXIT_USAGE, error)
    out.write(f"references sha256 {references.sha256}\n" + "\n".join(lines) + "\n")
    logger.info(
        "ragas_eval.check",
        extra={"component": _COMPONENT, "ok": ok, "references": len(references.entries)},
    )
    return EXIT_OK if ok else EXIT_USAGE


def select(eligible: Sequence[GenerationQuestion], ids: str | None) -> list[GenerationQuestion]:
    """The eligible questions, or the ``--ids`` subset of them (an unknown ID is usage)."""
    if ids is None:
        return list(eligible)
    wanted = [part.strip() for part in ids.split(",") if part.strip()]
    known = {q.id for q in eligible}
    unknown = [question_id for question_id in wanted if question_id not in known]
    if unknown or not wanted:
        raise UsageProblem(f"--ids must name eligible question IDs; not eligible: {unknown}")
    return [q for q in eligible if q.id in set(wanted)]


@dataclass(frozen=True, slots=True)
class Loaded:
    """What both stages load: golden, nodes, the verified index and the LLM, with the frozen
    fingerprint checked (the caller closes ``index``)."""

    golden: GenerationGolden
    settings: GenerationSettings
    nodes: Sequence[BaseNode]
    index: LoadResult
    model: LocalLLM
    fingerprint_sha256: str
    corpus_head: str
    model_digest: str | None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging()
    from src.evaluation.ragas_env import check_inherited, contain_third_party_loggers

    contain_third_party_loggers()
    out = stdout if stdout is not None else sys.stdout
    if args.command == "check":
        with NetworkGuard() as guard:
            code = run_check(args.golden, args.references, out)
        return (
            _fail(out, EXIT_EXTERNAL_NETWORK, "network access blocked")
            if guard.violations
            else code
        )
    from src.indexing.build_index import exit_code_for

    try:
        check_inherited(os.environ)
        config = importlib.import_module("src.config")
        repo: Path = args.repo if args.repo is not None else config.REPO_PATH
        rules: Path = args.rules_file if args.rules_file is not None else config.INGEST_IGNORE_FILE
        allowed: frozenset[str] = config.LOCAL_ALLOWED_HOSTS
    except ConfigurationError as error:
        return _fail(out, EXIT_CONFIGURATION, error)
    from src.evaluation.ragas_env import prepare_runtime
    from src.evaluation.ragas_state import open_run_dir, run_lock

    try:
        run = open_run_dir(args.run_dir, [_PROJECT_ROOT, repo])
        prepare_runtime(run / "runtime")
    except UsageProblem as error:
        return _fail(out, EXIT_USAGE, error)
    except ConfigurationError as error:
        return _fail(out, EXIT_CONFIGURATION, error)
    from src.settings import configure_local_models

    with NetworkGuard(allowed_hosts=allowed) as guard:
        try:
            configure_local_models()  # LlamaIndex's globals pinned; its LangChain bridge blocked
            with run_lock(run):
                if args.command == "generate":
                    code = _generate(args, run, repo, rules, out)
                else:
                    code = _judge(args, run, repo, rules, out, lambda: len(guard.violations))
        except InputMismatch as error:
            code = _fail(out, EXIT_MISMATCH, error)
        except (UsageProblem, GoldenQueriesError, ReferencesError) as error:
            code = _fail(out, EXIT_USAGE, error)
        except LocalStackError as error:  # infrastructure: stop; the state stays resumable
            code = _fail(out, int(exit_code_for(error)), error)
    if guard.violations:
        return _fail(out, EXIT_EXTERNAL_NETWORK, "a network access was attempted and blocked")
    return code


def _load(args: argparse.Namespace, repo: Path, rules: Path) -> Loaded:
    """Golden, nodes, verified index, LLM and the frozen-fingerprint precondition (13)."""
    from src.evaluation.generation import fingerprint, fingerprint_sha256
    from src.evaluation.generation_golden import parse_generation_golden
    from src.generation.llm import OllamaLLM, get_llm
    from src.generation.types import GenerationSettings
    from src.indexing.build_index import load_index_with_report
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.ingestion.repo_head import read_head

    settings = GenerationSettings.from_config()
    try:
        golden = parse_generation_golden(args.golden.read_bytes(), settings=settings)
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    except OSError as error:
        raise UsageProblem(
            f"cannot read the golden or the frozen file ({type(error).__name__})"
        ) from None
    except json.JSONDecodeError:
        raise InputMismatch("the frozen record is not JSON") from None
    head = read_head(repo)
    if golden.corpus_commit != head:
        raise InputMismatch("the questions' corpus_commit is not the repository's HEAD")
    nodes = chunk_documents(load_repository(repo, rules_file=rules))
    loaded = load_index_with_report(nodes, repo_path=repo)
    try:
        model = get_llm()
        digest = model.model_digest if isinstance(model, OllamaLLM) else None
        fp_sha = fingerprint_sha256(
            fingerprint(
                settings=settings,
                model_digest=digest,
                embedder_digest=loaded.manifest.embedder.digest,
                node_digest=loaded.manifest.node_digest,
                corpus_head=head,
                questions_sha256=golden.sha256,
            )
        )
        if not isinstance(frozen, dict) or frozen.get("fingerprint_sha256") != fp_sha:
            raise InputMismatch(
                "the current fingerprint is not the frozen one (run `make check-fingerprint`)"
            )
    except BaseException:
        loaded.close()
        raise
    return Loaded(golden, settings, nodes, loaded, model, fp_sha, head, digest)


def _generate(args: argparse.Namespace, run: Path, repo: Path, rules: Path, out: TextIO) -> int:
    from src.evaluation.generation import CapturingLLM
    from src.evaluation.ragas_references import eligible_questions
    from src.evaluation.ragas_state import ensure_section
    from src.evaluation.ragas_variant import (
        BASELINE,
        effective_settings_sha256,
        parse_variant,
        resolve,
    )
    from src.generation.answer import Retriever, answer_question
    from src.retrieval.retriever import RetrievalReport, build_retriever

    try:
        spec = BASELINE if args.variant is None else parse_variant(args.variant.read_bytes())
    except OSError as error:
        raise UsageProblem(f"cannot read the variant file ({type(error).__name__})") from None
    retrieval_settings, generation_settings = resolve(spec)
    data = _load(args, repo, rules)
    try:
        questions = select(eligible_questions(data.golden), args.ids)
        ensure_section(
            run,
            "generation",
            {
                "fingerprint_sha256": data.fingerprint_sha256,
                "variant": spec.name,
                "variant_retrieval": dict(spec.retrieval),
                "variant_generation": dict(spec.generation),
                "effective_settings_sha256": effective_settings_sha256(
                    retrieval_settings, generation_settings
                ),
                "retrieval_mode": retrieval_settings.mode.value,
                "golden_sha256": data.golden.sha256,
            },
        )
        retriever: Retriever | None = None
        if not spec.is_baseline:
            pipeline = build_retriever(
                data.index.index,
                data.nodes,
                node_digest=data.index.manifest.node_digest,
                settings=retrieval_settings,
            )

            def injected(
                index: VectorStoreIndex,
                nodes: Sequence[BaseNode],
                query: str,
                language: str | None = None,
                *,
                filters: RetrievalFilter | None = None,
            ) -> RetrievalReport:
                return pipeline.run(query, language=language, filters=filters)

            retriever = injected

        def answer_fn(question: GenerationQuestion, chosen: LocalLLM) -> Answer:
            return answer_question(
                data.index.index,
                data.nodes,
                question.query,
                mode=question.mode,
                llm=chosen,
                retriever=retriever,
                settings=generation_settings,
            )

        captured = run_generation(
            questions,
            answer_fn=answer_fn,
            llm=CapturingLLM(data.model),
            nodes_by_id={n.node_id: n for n in data.nodes},
            run=run,
            is_current=data.index.is_current,
        )
    finally:
        data.index.close()
    excluded = sum(1 for c in captured if c.exclusion is not None)
    out.write(
        f"generated {len(captured)} of {len(questions)} selected; "
        f"excluded before RAGAS {excluded}\n"
        "RESULT: OK (stage 1 done; run the judge stage)\n"
    )
    return EXIT_OK


def _judge(
    args: argparse.Namespace,
    run: Path,
    repo: Path,
    rules: Path,
    out: TextIO,
    violations: Callable[[], int],
) -> int:
    import hashlib

    from src.evaluation.judge import JudgeConfig, build_judge
    from src.evaluation.key_test import DEFAULT_BASELINE
    from src.evaluation.ragas_record import RecordExists, build_record, output_lines, write_new
    from src.evaluation.ragas_references import (
        bind_references,
        eligible_questions,
        parse_references,
    )
    from src.evaluation.ragas_state import (
        HeaderMismatch,
        ensure_section,
        load_capture,
        read_section,
    )

    if args.record.exists() and not args.overwrite:
        raise RecordExists(f"{args.record.name} already exists: records are never overwritten")
    stage1 = read_section(run, "generation")
    if stage1 is None:
        raise UsageProblem("this run directory has no stage 1: run the generate stage first")
    data = _load(args, repo, rules)
    try:
        if stage1.get("fingerprint_sha256") != data.fingerprint_sha256:
            raise HeaderMismatch(
                "stage 1 ran with another fingerprint (differs: fingerprint_sha256)"
            )
        if stage1.get("golden_sha256") != data.golden.sha256:
            raise HeaderMismatch("stage 1 ran with another golden file (differs: golden_sha256)")
        eligible = eligible_questions(data.golden)
        questions = select(eligible, args.ids)
        try:
            references_file = parse_references(args.references.read_bytes())
        except OSError as error:
            raise UsageProblem(
                f"cannot read the references file ({type(error).__name__})"
            ) from None
        references = bind_references(references_file, data.golden)
        captures = []
        for question in questions:
            item = load_capture(run, question.id)
            if item is None:
                raise UsageProblem(f"question {question.id} has no stage-1 capture: generate first")
            captures.append(item)
        lacking = [c.id for c in captures if c.exclusion is None and c.id not in references]
        if lacking:
            raise UsageProblem(f"these questions have no reference yet: {', '.join(lacking)}")
        config = JudgeConfig.default(data.settings, seed=args.judge_seed)
        judge = build_judge(config)
        judge_digest = judge.verify()
        try:
            adapter = importlib.import_module("src.evaluation.ragas_adapter")
        except ModuleNotFoundError:
            raise ConfigurationError(
                "the RAGAS adapter is not installed: the judge stage needs the `eval` "
                "dependency group (Phase 7, B0)"
            ) from None
        scorers = adapter.build_scorers(judge)
        ragas_version = importlib.metadata.version("ragas")
        ensure_section(
            run,
            "judge",
            {
                "judge": config.to_dict(),
                "judge_digest": judge_digest,
                "ragas_version": ragas_version,
                "references_sha256": references_file.sha256,
                "format_version": 1,
            },
        )
        started = _now()
        deadline = None if args.max_hours is None else time.monotonic() + args.max_hours * 3600
        rows, covered = run_judging(
            captures,
            questions_by_id={q.id: q for q in questions},
            references=references,
            scorers=scorers,
            log=judge.log,
            violations=violations,
            run=run,
            deadline=deadline,
        )
    finally:
        data.index.close()
    if not covered:
        out.write(
            f"judged {len(rows)} of {len(captures)} selected before the time budget ran out\n"
            f"RESULT: INCOMPLETE (exit {EXIT_INCOMPLETE}; run the judge stage again to resume)\n"
        )
        return EXIT_INCOMPLETE
    provenance = {
        "corpus_head": data.corpus_head,
        "node_digest": data.index.manifest.node_digest,
        "retrieval_baseline_sha256": hashlib.sha256(DEFAULT_BASELINE.read_bytes()).hexdigest(),
        "fingerprint_sha256": data.fingerprint_sha256,
        "variant": stage1.get("variant"),
        "retrieval_mode": stage1.get("retrieval_mode"),
        "effective_settings_sha256": stage1.get("effective_settings_sha256"),
        "model_digest": data.model_digest,
        "embedder_digest": data.index.manifest.embedder.digest,
        "judge": config.to_dict(),
        "judge_digest": judge_digest,
        "judge_calls": judge.log.counts(),
        "ragas_version": ragas_version,
        "golden_sha256": data.golden.sha256,
        "references_sha256": references_file.sha256,
        "selected": len(questions),
        "started_utc": started,
        "ended_utc": _now(),
    }
    record = build_record(provenance=provenance, rows=rows, eligible_ids=[q.id for q in eligible])
    write_new(args.record, record, overwrite=args.overwrite)
    out.write("\n".join(output_lines(record)) + "\n")
    out.write(
        "RESULT: OK (judged every selected question"
        + ("; partial record: not every eligible question" if record["partial"] else "")
        + ")\n"
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
