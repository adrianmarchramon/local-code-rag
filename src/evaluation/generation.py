"""Phase 5, Step 8 (B5): the key test of generation on the owner's questions (F5-P10).

Separate pieces, so the scoring can be checked by hand:

* **Execution** (:func:`run_question`): every question goes through
  :func:`src.generation.answer.answer_question`, the real path. A :class:`CapturingLLM`
  keeps the ``Prompt`` and ``Completion`` (``Answer`` is not inflated). Per question only
  metadata is kept (:class:`QuestionResult`: IDs, statuses, counts, booleans, timings).
  40/41/42 are recorded as failures; any other error (infrastructure: 10-14, 20, 21, 33-35)
  aborts the run without scoring. ``loaded.is_current()`` is checked between questions.
* **Scoring** (:func:`score`, pure) against the owner's targets: 100% valid ``[n]``; >= 80%
  of the answerable questions cite an expected file; >= 2/3 of the ``no_answer`` abstain;
  <= 20% false abstentions; >= 80% of the Python checks pass (the owner's amendment of
  2026-12-02, before the holdout was run; it was 100%; a ``code`` question answered without
  a code block fails); the owner's verdict >= 70% correct and grounded (an expected
  abstention counts as correct) over the ``explain``, ``identifier`` and ``no_answer``
  questions: the owner's amendment of 2026-12-03 (before anything of golden v2 was frozen
  or its holdout run) made code mode experimental, so the verdict on the ``code`` questions
  is reported apart, with no target; every automatic target still covers them. A 40/41/42
  counts as a failure wherever it applies.
* **Review** (owner's Gate 1): ``--review-dir`` is mandatory for a run, 0700 and refused
  inside this repository or the indexed one. Per question it holds the state (resumable,
  written atomically, reused only when the fingerprint matches) and a 0600 review file
  (question, answer, the snippets the model saw, expected files), plus ``marks.json``: the
  template the owner fills (``correct``, ``grounded``). The owner deletes the directory.
* **Freeze and verdict**: ``--freeze`` writes ``eval/generation_frozen.json`` (the
  fingerprint); ``--judge`` reads the states and the marks and writes
  ``eval/generation_verdict.json`` (aggregates, counts and booleans only). Neither is ever
  overwritten without ``--overwrite``.

The fingerprint: sha256 of every file under ``src/generation/`` and ``src/retrieval/``, the
effective retrieval and generation settings, the model and embedder digests, the node digest,
the corpus HEAD and the questions' sha256. **The holdout runs only with the frozen
fingerprint**; ``--split all`` is the key test (the owner's Gate 1: all questions judged,
the holdout reported apart, and also required to pass when dev was calibrated).

``--check-frozen`` (Phase 6, ``make check-fingerprint``) recomputes the fingerprint and compares
it with the frozen record part by part, without running a question: the questions' sha256 is
taken from the record, so the owner's golden file is never opened. It prints one line per part
(✔/✖ and 8-character digests of the current and frozen values) and exits 0 or 13.

stdout: in dev one line per ID, without text; in the holdout aggregates only. Exit codes
as ``key_test.py``: 0 pass (or a completed run), 1 the key test failed, 2 usage, 13 an input
or the fingerprint does not match; an infrastructure failure keeps its own code.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import logging
import os
import stat
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

from src.errors import (
    ConfigurationError,
    ContextBudgetError,
    ExternalNetworkAccessError,
    GenerationTimeoutError,
    GoldenQueriesError,
    InvalidQueryError,
    InvalidResponseError,
    LocalStackError,
    StaleIndexError,
)
from src.evaluation.generation_golden import (
    DEFAULT_GOLDEN,
    NO_ANSWER,
    GenerationGolden,
    GenerationQuestion,
    parse_generation_golden,
)
from src.generation.types import (
    Completion,
    GenerationSettings,
    LocalLLM,
    Prompt,
    TokenCallback,
)
from src.generation.verdict import AnswerStatus, judge
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard

if TYPE_CHECKING:
    from src.generation.answer import Answer

logger = logging.getLogger(__name__)

_COMPONENT: Final = "evaluation"
_PROJECT_ROOT: Final = Path(__file__).absolute().parents[2]
GENERATION_DIR: Final = _PROJECT_ROOT / "src" / "generation"
RETRIEVAL_DIR: Final = _PROJECT_ROOT / "src" / "retrieval"
DEFAULT_FROZEN: Final = _PROJECT_ROOT / "eval" / "generation_frozen.json"
DEFAULT_VERDICT: Final = _PROJECT_ROOT / "eval" / "generation_verdict.json"
FROZEN_FORMAT: Final = "local-code-rag/generation-frozen"
VERDICT_FORMAT: Final = "local-code-rag/generation-verdict"
EXIT_PASS: Final = 0
EXIT_FAIL: Final = 1
EXIT_USAGE: Final = 2
EXIT_MISMATCH: Final = 13
SCORED_ERRORS: Final = (GenerationTimeoutError, ContextBudgetError, InvalidResponseError)
MAX_CALIBRATIONS: Final = 2  # owner's Gate 1
# The owner's amendment of 2026-12-02 (before the holdout was run): it was 100%.
PYTHON_TARGET: Final = 0.8
# The owner's amendment of 2026-12-03 (before anything of golden v2 was frozen or its holdout
# run): code mode is experimental. The owner's verdict on the code questions is reported apart,
# with no target; the >= 70% covers the other kinds. The automatic targets are unchanged.
CODE_KIND: Final = "code"
OWNER_TARGET: Final = 0.7
OWNER_TARGET_TEXT: Final = ">= 70% of explain, identifier, no_answer (amended 2026-12-03)"
OWNER_CODE_TEXT: Final = "reported apart, no target: code mode is experimental (amended 2026-12-03)"


class InputMismatch(Exception):  # noqa: N818 (internal control flow, never raised out of main)
    """An input, a record or the fingerprint does not match (exit 13)."""


class UsageProblem(Exception):  # noqa: N818 (internal control flow, never raised out of main)
    """A usage error of the evaluation itself (exit 2)."""


# --- execution -----------------------------------------------------------------------------------


class CapturingLLM:
    """A :class:`LocalLLM` decorator that keeps the last prompt and completion."""

    def __init__(self, inner: LocalLLM) -> None:
        self._inner = inner
        self.prompt: Prompt | None = None
        self.completion: Completion | None = None

    def reset(self) -> None:
        self.prompt, self.completion = None, None

    def complete(self, prompt: Prompt, *, on_token: TokenCallback | None = None) -> Completion:
        self.prompt = prompt
        self.completion = self._inner.complete(prompt, on_token=on_token)
        return self.completion


@dataclass(frozen=True, slots=True)
class QuestionResult:
    """One question's outcome: metadata only (never the question, answer or code)."""

    id: str
    split: str
    kind: str
    lang: str
    mode: str
    status: str | None  # answered | abstained; None after a 40/41/42
    error: str | None  # GENERATION_TIMEOUT | CONTEXT_BUDGET | INVALID_RESPONSE
    warnings: tuple[str, ...]
    valid_citations: int
    invalid_citations: int
    expected_in_context: bool
    expected_cited: bool
    python_checked: int
    python_failed: int
    code_blocks: int
    complete: bool
    sources: int
    omitted: int
    prompt_eval_count: int | None
    eval_count: int | None
    first_token_ms: float | None
    seconds: float

    @property
    def answerable(self) -> bool:
        return self.kind != NO_ANSWER

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> QuestionResult:
        values = dict(raw)
        values["warnings"] = tuple(values["warnings"])  # type: ignore[arg-type]  # JSON list
        return cls(**values)  # type: ignore[arg-type]  # written by to_dict() of this class


AnswerFn = Callable[[GenerationQuestion, LocalLLM], "Answer"]


def run_question(
    question: GenerationQuestion,
    answer_fn: AnswerFn,
    llm: CapturingLLM,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[QuestionResult, Answer | None]:
    """Answer one question through the real path; 40/41/42 become a recorded failure."""
    from src.indexing.build_index import exit_code_for

    llm.reset()
    started = clock()
    answer: Answer | None = None
    error: str | None = None
    try:
        answer = answer_fn(question, llm)
    except SCORED_ERRORS as exc:
        error = exit_code_for(exc).name
    seconds = round(clock() - started, 1)
    prompt, completion = llm.prompt, llm.completion
    expected = set(question.expected_files)
    in_context = prompt is not None and any(s.file_path in expected for s in prompt.snippets)
    verdict = judge(prompt, completion) if prompt is not None and completion is not None else None
    result = QuestionResult(
        id=question.id,
        split=question.split,
        kind=question.kind,
        lang=question.lang,
        mode=question.mode.value,
        status=None if answer is None else answer.status.value,
        error=error,
        warnings=() if answer is None else tuple(w.value for w in answer.warnings),
        valid_citations=0 if verdict is None else len(verdict.citations.valid),
        invalid_citations=0 if verdict is None else len(verdict.citations.invalid),
        expected_in_context=in_context,
        expected_cited=answer is not None
        and any(s["cited"] and s["file_path"] in expected for s in answer.sources),
        python_checked=0 if verdict is None else verdict.python.checked,
        python_failed=0 if verdict is None else verdict.python.failed,
        code_blocks=0 if verdict is None else verdict.python.checked + verdict.python.unchecked,
        complete=answer is not None and answer.is_complete,
        sources=0 if answer is None else len(answer.sources),
        omitted=0 if answer is None else answer.omitted,
        prompt_eval_count=None if completion is None else completion.prompt_eval_count,
        eval_count=None if completion is None else completion.eval_count,
        first_token_ms=None if completion is None else completion.first_token_ms,
        seconds=seconds,
    )
    return result, answer


# --- scoring (pure) ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Mark:
    correct: bool
    grounded: bool


@dataclass(frozen=True, slots=True)
class Metric:
    name: str
    passed: int
    total: int
    target: str
    met: bool | None  # None when no question applies, or the metric has no target

    @property
    def value(self) -> float | None:
        return None if self.total == 0 else self.passed / self.total

    def to_dict(self) -> dict[str, object]:
        value = self.value
        return {
            "passed": self.passed,
            "total": self.total,
            "value": None if value is None else round(value, 4),
            "target": self.target,
            "met": self.met,
        }


def _ratio(name: str, flags: Sequence[bool], target: str, ok: Callable[[float], bool]) -> Metric:
    passed = sum(flags)
    met = None if not flags else ok(passed / len(flags))
    return Metric(name, passed, len(flags), target, met)


def _python_applies(r: QuestionResult) -> bool:
    return r.kind == CODE_KIND or r.python_checked > 0


def _python_ok(r: QuestionResult) -> bool:
    if r.error is not None:
        return False
    answered = r.status == AnswerStatus.ANSWERED.value
    no_block = r.kind == CODE_KIND and answered and r.code_blocks == 0
    return r.python_failed == 0 and not no_block


def _owner_ok(r: QuestionResult, marks: Mapping[str, Mark]) -> bool:
    if r.error is not None:
        return False
    if not r.answerable and r.status == AnswerStatus.ABSTAINED.value:
        return True  # an expected abstention counts as correct and grounded
    mark = marks[r.id]
    return mark.correct and mark.grounded


def score(
    results: Sequence[QuestionResult], marks: Mapping[str, Mark] | None = None
) -> dict[str, Metric]:
    """The owner's F5-P10 metrics; the owner's verdict only when ``marks`` are given."""
    ok = [r for r in results]
    answerable = [r for r in ok if r.answerable]
    no_answer = [r for r in ok if not r.answerable]
    abstained = AnswerStatus.ABSTAINED.value
    metrics = [
        _ratio(
            "valid_citations",
            [r.error is None and r.invalid_citations == 0 for r in ok],
            "== 100%",
            lambda v: v == 1.0,
        ),
        _ratio(
            "expected_file_cited",
            [r.error is None and r.expected_cited for r in answerable],
            ">= 80%",
            lambda v: v >= 0.8,
        ),
        _ratio(
            "abstention",
            [r.error is None and r.status == abstained for r in no_answer],
            ">= 2/3 (4/6)",
            lambda v: v >= 2 / 3 - 1e-9,
        ),
        _ratio(  # passed = answerable questions that did NOT abstain or fail
            "no_false_abstention",
            [r.error is None and r.status != abstained for r in answerable],
            "false abstentions <= 20%",
            lambda v: 1 - v <= 0.2 + 1e-9,
        ),
        _ratio(
            "python_parses",
            [_python_ok(r) for r in ok if _python_applies(r)],
            f">= {PYTHON_TARGET:.0%} (amended 2026-12-02; was 100%)",
            lambda v: v >= PYTHON_TARGET - 1e-9,
        ),
    ]
    if marks is not None:
        metrics.append(
            _ratio(
                "owner_verdict",
                [_owner_ok(r, marks) for r in ok if r.kind != CODE_KIND],
                OWNER_TARGET_TEXT,
                lambda v: v >= OWNER_TARGET - 1e-9,
            )
        )
        code = [_owner_ok(r, marks) for r in ok if r.kind == CODE_KIND]
        metrics.append(Metric("owner_verdict_code", sum(code), len(code), OWNER_CODE_TEXT, None))
    return {m.name: m for m in metrics}


def diagnostics(results: Sequence[QuestionResult]) -> dict[str, object]:
    """No target: separates retrieval failures from generation failures, and costs."""
    answerable = [r for r in results if r.answerable]
    seconds = [r.seconds for r in results]
    warnings: dict[str, int] = {}
    for r in results:
        for w in r.warnings:
            warnings[w] = warnings.get(w, 0) + 1
    errors: dict[str, int] = {}
    for r in results:
        if r.error is not None:
            errors[r.error] = errors.get(r.error, 0) + 1
    return {
        "questions": len(results),
        "expected_file_in_context": sum(r.expected_in_context for r in answerable),
        "answerable": len(answerable),
        "cited_without_context": sum(
            r.expected_cited and not r.expected_in_context for r in answerable
        ),
        "warnings": dict(sorted(warnings.items())),
        "incomplete": sum(not r.complete for r in results if r.error is None),
        "errors": dict(sorted(errors.items())),
        "seconds_total": round(sum(seconds), 1),
        "seconds_median": round(statistics.median(seconds), 1) if seconds else None,
        "seconds_max": round(max(seconds), 1) if seconds else None,
        "output_tokens_total": sum(r.eval_count or 0 for r in results),
    }


def all_met(metrics: Mapping[str, Metric]) -> bool:
    return all(m.met is not False for m in metrics.values())


# --- fingerprint, records and the review directory ---------------------------------------------


def generation_settings(settings: GenerationSettings) -> dict[str, object]:
    return dataclasses.asdict(settings)


def fingerprint(
    *,
    settings: GenerationSettings,
    model_digest: str | None,
    embedder_digest: str | None,
    node_digest: str,
    corpus_head: str,
    questions_sha256: str,
) -> dict[str, object]:
    """Everything that decides an answer besides the question (see the module docstring)."""
    from src.evaluation.key_test import code_hashes, effective_settings

    return {
        "generation_code_sha256": code_hashes(GENERATION_DIR),
        "retrieval_code_sha256": code_hashes(RETRIEVAL_DIR),
        "retrieval_settings": effective_settings(),
        "generation_settings": generation_settings(settings),
        "model_digest": model_digest,
        "embedder_digest": embedder_digest,
        "node_digest": node_digest,
        "corpus_head": corpus_head,
        "questions_sha256": questions_sha256,
    }


def fingerprint_sha256(record: Mapping[str, object]) -> str:
    canonical = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def freeze_record(
    fp: Mapping[str, object], calibrations: int, *, require_holdout: bool = False
) -> dict[str, object]:
    """``holdout_required``: after any calibration, or when the owner asks for it explicitly
    (candidate 2: the design used the old questions, which are now dev)."""
    return {
        "format": FROZEN_FORMAT,
        "version": 1,
        "created_utc": _now(),
        "fingerprint_sha256": fingerprint_sha256(fp),
        "calibration_iterations": calibrations,
        "holdout_required": require_holdout or calibrations > 0,
        "fingerprint": dict(fp),
    }


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def prepare_review_dir(directory: Path, forbidden_roots: Sequence[Path]) -> Path:
    """The private review directory: 0700, outside every forbidden root, never a symlink."""
    target = directory.absolute()
    resolved = target.resolve()
    for root in forbidden_roots:
        if _inside(resolved, root.resolve()):
            raise UsageProblem(
                "--review-dir must be outside this repository and the indexed one; use mktemp -d"
            )
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = target.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise UsageProblem("--review-dir is not a plain directory")
    os.chmod(target, 0o700)
    for sub in ("state", "questions"):
        (target / sub).mkdir(mode=0o700, exist_ok=True)
        os.chmod(target / sub, 0o700)
    return target


def write_private(path: Path, text: str) -> None:
    """Atomic 0600 write: a temporary file in the same directory, then ``os.replace``."""
    temporary = path.with_name(f".{path.name}.tmp")
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        view = memoryview(text.encode("utf-8"))
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)
    os.chmod(path, 0o600)


def load_state(review: Path, question_id: str, fp_sha: str) -> QuestionResult | None:
    """The stored result of a question, only if it was produced with the same fingerprint."""
    path = review / "state" / f"{question_id}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError):
        return None  # a damaged state is simply recomputed
    if not isinstance(raw, dict) or raw.get("fingerprint_sha256") != fp_sha:
        return None
    return QuestionResult.from_dict(raw["result"])


def save_state(review: Path, result: QuestionResult, fp_sha: str) -> None:
    body = {"fingerprint_sha256": fp_sha, "result": result.to_dict()}
    write_private(review / "state" / f"{result.id}.json", json.dumps(body, indent=1) + "\n")


def review_text(
    question: GenerationQuestion,
    result: QuestionResult,
    answer: Answer | None,
    prompt: Prompt | None,
) -> str:
    """The owner's review file for one question (control characters escaped)."""
    from src.indexing.search import sanitize

    lines = [
        f"=== {question.id} [{question.split}, {question.kind}, {question.lang}, mode "
        f"{question.mode.value}] status {result.status or '-'} error {result.error or '-'}",
        f"expected files: {', '.join(question.expected_files) or '(none: no_answer)'}",
        f"expected file in context: {result.expected_in_context}; cited: {result.expected_cited}",
        "--- question",
        sanitize(question.query),
        "--- answer (as shown)",
        sanitize(answer.text) if answer is not None else "(no answer: the run failed)",
        "--- what the model saw (user part of the prompt)",
        sanitize(prompt.user) if prompt is not None else "(the model was not called)",
    ]
    return "\n".join(lines) + "\n"


def update_marks_template(review: Path, ids: Sequence[str]) -> None:
    """``marks.json``: one entry per ID; existing marks are kept, missing IDs are added."""
    path = review / "marks.json"
    entries: dict[str, dict[str, object]] = {}
    if path.exists():
        try:
            for entry in json.loads(path.read_text(encoding="utf-8")):
                entries[str(entry["id"])] = entry
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            raise UsageProblem("marks.json is not a list of {id, correct, grounded}") from None
    for question_id in ids:
        entries.setdefault(question_id, {"id": question_id, "correct": None, "grounded": None})
    ordered = [entries[i] for i in ids] + [e for k, e in entries.items() if k not in ids]
    write_private(path, json.dumps(ordered, indent=1) + "\n")


def read_marks(review: Path, ids: Sequence[str]) -> dict[str, Mark]:
    """The owner's marks; every ID needs both booleans (an expected abstention too)."""
    try:
        raw = json.loads((review / "marks.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise UsageProblem("cannot read marks.json in --review-dir") from None
    marks: dict[str, Mark] = {}
    for entry in raw if isinstance(raw, list) else []:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("correct"), bool)
            and isinstance(entry.get("grounded"), bool)
        ):
            marks[str(entry.get("id"))] = Mark(entry["correct"], entry["grounded"])
    missing = [i for i in ids if i not in marks]
    if missing:
        raise UsageProblem(f"marks.json lacks true/false marks for {len(missing)} IDs: {missing}")
    return marks


def verdict_record(
    results: Sequence[QuestionResult],
    marks: Mapping[str, Mark],
    frozen: Mapping[str, object],
) -> dict[str, object]:
    """Aggregates, counts and booleans only (never a question, an answer or per-ID holdout)."""
    overall = score(results, marks)
    holdout = score([r for r in results if r.split == "holdout"], marks)
    dev = score([r for r in results if r.split == "dev"], marks)
    raw_calibrations = frozen.get("calibration_iterations", 0)
    calibrations = raw_calibrations if isinstance(raw_calibrations, int) else 0
    holdout_required = calibrations > 0 or frozen.get("holdout_required") is True
    passed = all_met(overall) and (all_met(holdout) or not holdout_required)
    return {
        "format": VERDICT_FORMAT,
        "version": 1,
        "created_utc": _now(),
        "fingerprint_sha256": frozen.get("fingerprint_sha256"),
        "calibration_iterations": calibrations,
        "holdout_required": holdout_required,
        "questions": {
            "all": len(results),
            "dev": sum(r.split == "dev" for r in results),
            "holdout": sum(r.split == "holdout" for r in results),
        },
        "all": {name: m.to_dict() for name, m in overall.items()},
        "holdout": {name: m.to_dict() for name, m in holdout.items()},
        "dev": {name: m.to_dict() for name, m in dev.items()},
        "diagnostics_all": diagnostics(results),
        "checks": {
            "all_targets_met": all_met(overall),
            "holdout_targets_met": all_met(holdout),
        },
        "passed": passed,
    }


# --- rendering ---------------------------------------------------------------------------------


def _yn(flag: bool) -> str:
    return "yes" if flag else "no"


def render_line(r: QuestionResult) -> str:
    """One dev line: no text, only the ID and metadata."""
    outcome = r.error or r.status or "-"
    python = "-" if not _python_applies(r) else ("ok" if _python_ok(r) else "FAIL")
    return (
        f"{r.id:<16} {r.kind:<10} {r.lang} {r.mode:<7} {outcome:<18} "
        f"in_context {_yn(r.expected_in_context):<3} cited {_yn(r.expected_cited):<3} "
        f"invalid {r.invalid_citations} python {python:<4} "
        f"warnings {','.join(r.warnings) or '-'} {r.seconds:.0f}s"
    )


def render_metrics(label: str, metrics: Mapping[str, Metric]) -> list[str]:
    lines = [f"{label}:"]
    for m in metrics.values():
        value = "-" if m.value is None else f"{m.value:.3f}"
        state = {True: "OK", False: "NO", None: "--"}[m.met]
        lines.append(f"  [{state}] {m.name:<20} {m.passed}/{m.total} = {value}  target {m.target}")
    return lines


# --- CLI ---------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation.generation",
        description="Run the owner's generation questions through the real pipeline and judge "
        "them (metadata on stdout; text only in the private --review-dir).",
    )
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    parser.add_argument("--review-dir", type=Path, help="private directory outside both repos")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--freeze", action="store_true", help="record the current fingerprint")
    action.add_argument("--judge", action="store_true", help="score with the owner's marks")
    action.add_argument(
        "--check-frozen",
        action="store_true",
        help="compare the current fingerprint with --frozen, part by part (no question is run "
        "and the golden file is not read)",
    )
    parser.add_argument(
        "--calibrations",
        type=int,
        default=0,
        help=f"with --freeze: calibration iterations done on dev (0-{MAX_CALIBRATIONS})",
    )
    parser.add_argument(
        "--require-holdout",
        action="store_true",
        help="with --freeze: the holdout must also meet every target, even without calibrations",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing record")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--verdict", type=Path, default=DEFAULT_VERDICT)
    parser.add_argument("--repo", type=Path, help="repository root (default: REPO_PATH)")
    parser.add_argument("--rules-file", type=Path, help="ingestion rules")
    return parser


def _fail(out: TextIO, code: int, reason: str | Exception) -> int:
    logger.error(
        "generation_eval.failed",
        extra={"component": _COMPONENT, "exit_code": code, "error_type": type(reason).__name__},
    )
    out.write(f"[FAIL] generation evaluation: {reason}\nRESULT: FAIL (exit {code})\n")
    return code


def _write_new(path: Path, record: Mapping[str, object], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise InputMismatch(f"{path.name} exists; pass --overwrite to replace it")
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_frozen(path: Path, fp_sha: str) -> dict[str, object]:
    try:
        frozen = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise InputMismatch(
            f"{path.name} does not exist: the holdout runs only with a frozen fingerprint"
        ) from None
    except (OSError, json.JSONDecodeError):
        raise InputMismatch(f"{path.name} is unreadable") from None
    if not isinstance(frozen, dict) or frozen.get("format") != FROZEN_FORMAT:
        raise InputMismatch(f"{path.name} is not a {FROZEN_FORMAT} record")
    if frozen.get("fingerprint_sha256") != fp_sha:
        raise InputMismatch(
            "the current fingerprint differs from the frozen one (code, settings, models, "
            "index, corpus or questions changed)"
        )
    return frozen


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    llm: LocalLLM | None = None,
    model_digest: str | None = None,
) -> int:
    """CLI entry point (``llm`` and ``model_digest`` are injected by tests)."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    args = _parser().parse_args(argv)
    configure_logging()
    out = stdout if stdout is not None else sys.stdout
    if not 0 <= args.calibrations <= MAX_CALIBRATIONS:
        return _fail(out, EXIT_USAGE, f"--calibrations must be 0..{MAX_CALIBRATIONS}")
    if not (args.freeze or args.check_frozen) and args.review_dir is None:
        return _fail(out, EXIT_USAGE, "--review-dir is required (a private directory)")
    from src.indexing.build_index import ExitCode, exit_code_for

    try:
        config = importlib.import_module("src.config")
        repo: Path = args.repo if args.repo is not None else config.REPO_PATH
        rules: Path = args.rules_file if args.rules_file is not None else config.INGEST_IGNORE_FILE
        allowed: frozenset[str] = config.LOCAL_ALLOWED_HOSTS
        settings = GenerationSettings.from_config()
        # --check-frozen never opens the golden file: the questions' sha256 comes from the record
        golden = (
            None
            if args.check_frozen
            else parse_generation_golden(args.golden.read_bytes(), settings=settings)
        )
    except ConfigurationError as error:
        return _fail(out, ExitCode.CONFIGURATION, error)
    except OSError as error:
        return _fail(out, EXIT_USAGE, f"cannot read the golden file ({type(error).__name__})")
    except GoldenQueriesError as error:
        return _fail(out, EXIT_USAGE, error)
    with NetworkGuard(allowed_hosts=allowed) as guard:
        try:
            if golden is None:
                code = _check_frozen(args.frozen, settings, repo, rules, out, llm, model_digest)
            else:
                code = _run(args, golden, settings, repo, rules, out, llm, model_digest)
        except (InputMismatch, StaleIndexError) as error:
            code = (
                _fail(out, EXIT_MISMATCH, error)
                if isinstance(error, InputMismatch)
                else (_fail(out, int(exit_code_for(error)), error))
            )
        except (UsageProblem, InvalidQueryError) as error:
            code = _fail(out, EXIT_USAGE, error)
        except LocalStackError as error:  # infrastructure: abort without scoring
            code = _fail(out, int(exit_code_for(error)), error)
    if guard.violations:
        first = guard.violations[0]
        blocked = ExternalNetworkAccessError(first.operation, first.destination)
        return _fail(out, ExitCode.EXTERNAL_NETWORK, blocked)
    return code


def _run(
    args: argparse.Namespace,
    golden: GenerationGolden,
    settings: GenerationSettings,
    repo: Path,
    rules: Path,
    out: TextIO,
    injected_llm: LocalLLM | None,
    injected_digest: str | None,
) -> int:
    from src.generation.answer import answer_question
    from src.generation.llm import OllamaLLM, get_llm
    from src.indexing.build_index import load_index_with_report
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.ingestion.repo_head import read_head

    head = read_head(repo)
    if golden.corpus_commit != head:
        raise InputMismatch("the questions' corpus_commit is not the repository's HEAD")
    nodes = chunk_documents(load_repository(repo, rules_file=rules))
    loaded = load_index_with_report(nodes, repo_path=repo)
    try:
        model = get_llm() if injected_llm is None else injected_llm
        digest = model.model_digest if isinstance(model, OllamaLLM) else injected_digest
        fp = fingerprint(
            settings=settings,
            model_digest=digest,
            embedder_digest=loaded.manifest.embedder.digest,
            node_digest=loaded.manifest.node_digest,
            corpus_head=head,
            questions_sha256=golden.sha256,
        )
        fp_sha = fingerprint_sha256(fp)
        if args.freeze:
            record = freeze_record(fp, args.calibrations, require_holdout=args.require_holdout)
            _write_new(args.frozen, record, args.overwrite)
            out.write(f"frozen fingerprint {fp_sha}\nRESULT: OK (frozen)\n")
            return EXIT_PASS
        review = prepare_review_dir(args.review_dir, [_PROJECT_ROOT, repo])
        if args.judge:
            return _judge(args, golden, review, fp_sha, out)
        if args.split != "dev":
            _read_frozen(args.frozen, fp_sha)
        questions = golden.in_split(args.split)
        capture = CapturingLLM(model)

        def answer_fn(question: GenerationQuestion, chosen: LocalLLM) -> Answer:
            return answer_question(
                loaded.index,
                nodes,
                question.query,
                mode=question.mode,
                llm=chosen,
                settings=settings,
            )

        results: list[QuestionResult] = []
        update_marks_template(review, [q.id for q in questions])
        for question in questions:
            if not loaded.is_current():
                raise StaleIndexError("the index changed during the evaluation; run it again")
            stored = load_state(review, question.id, fp_sha)
            if stored is None:
                stored, answer = run_question(question, answer_fn, capture)
                write_private(
                    review / "questions" / f"{question.id}.txt",
                    review_text(question, stored, answer, capture.prompt),
                )
                save_state(review, stored, fp_sha)
            logger.info(
                "generation_eval.question",
                extra={"component": _COMPONENT, "id": question.id, "seconds": stored.seconds},
            )
            results.append(stored)
        return _report_run(args.split, results, fp_sha, out)
    finally:
        loaded.close()


def part_digest(value: object) -> str:
    """An 8-character digest of one fingerprint part (canonical JSON), safe to print."""
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]


def _check_frozen(
    frozen_path: Path,
    settings: GenerationSettings,
    repo: Path,
    rules: Path,
    out: TextIO,
    injected_llm: LocalLLM | None,
    injected_digest: str | None,
) -> int:
    """``--check-frozen``: the current fingerprint against the frozen record, part by part."""
    from src.generation.llm import OllamaLLM, get_llm
    from src.indexing.build_index import load_index_with_report
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.ingestion.repo_head import read_head

    try:
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise InputMismatch(f"{frozen_path.name} does not exist") from None
    except (OSError, json.JSONDecodeError):
        raise InputMismatch(f"{frozen_path.name} is unreadable") from None
    kept = frozen.get("fingerprint") if isinstance(frozen, dict) else None
    if not isinstance(frozen, dict) or frozen.get("format") != FROZEN_FORMAT:
        raise InputMismatch(f"{frozen_path.name} is not a {FROZEN_FORMAT} record")
    if not isinstance(kept, dict) or not isinstance(kept.get("questions_sha256"), str):
        raise InputMismatch(f"{frozen_path.name} holds no fingerprint with the questions' sha256")
    head = read_head(repo)
    nodes = chunk_documents(load_repository(repo, rules_file=rules))
    loaded = load_index_with_report(nodes, repo_path=repo)
    try:
        model = get_llm() if injected_llm is None else injected_llm
        digest = model.model_digest if isinstance(model, OllamaLLM) else injected_digest
        current = fingerprint(
            settings=settings,
            model_digest=digest,
            embedder_digest=loaded.manifest.embedder.digest,
            node_digest=loaded.manifest.node_digest,
            corpus_head=head,
            questions_sha256=kept["questions_sha256"],
        )
    finally:
        loaded.close()
    lines: list[str] = []
    same = True
    for part in sorted(set(current) | set(kept)):
        ok = part in current and part in kept and current[part] == kept[part]
        same = same and ok
        now = part_digest(current[part]) if part in current else "-"
        then = part_digest(kept[part]) if part in kept else "-"
        lines.append(f"  {'✔' if ok else '✖'} {part:<24} current {now}  frozen {then}")
    sha = fingerprint_sha256(current)
    same = same and sha == frozen.get("fingerprint_sha256")
    lines.append(f"fingerprint {sha} (frozen {str(frozen.get('fingerprint_sha256'))[:8]}…)")
    if same:
        lines.append("RESULT: OK (the current fingerprint equals the frozen one)")
    else:
        lines.append(f"RESULT: FAIL (exit {EXIT_MISMATCH}: the fingerprint differs; see ✖)")
    out.write("\n".join(lines) + "\n")
    logger.info(
        "generation_eval.check_frozen",
        extra={"component": _COMPONENT, "matches": same, "fingerprint": sha[:12]},
    )
    return EXIT_PASS if same else EXIT_MISMATCH


def _report_run(split: str, results: Sequence[QuestionResult], fp_sha: str, out: TextIO) -> int:
    dev = [r for r in results if r.split == "dev"]
    held = [r for r in results if r.split == "holdout"]
    lines = [render_line(r) for r in dev]
    if dev:
        lines += render_metrics(f"dev ({len(dev)} questions, automatic targets)", score(dev))
    if held:
        lines += render_metrics(f"holdout ({len(held)} questions, aggregates only)", score(held))
    if split == "all":
        lines += render_metrics(f"all ({len(results)} questions)", score(results))
    lines.append(f"fingerprint {fp_sha}")
    lines.append(f"RESULT: OK (run complete: {len(results)} questions; judge with --judge)")
    out.write("\n".join(lines) + "\n")
    return EXIT_PASS


def _judge(
    args: argparse.Namespace,
    golden: GenerationGolden,
    review: Path,
    fp_sha: str,
    out: TextIO,
) -> int:
    frozen = _read_frozen(args.frozen, fp_sha)
    ids = [q.id for q in golden.questions]
    results = []
    for question_id in ids:
        stored = load_state(review, question_id, fp_sha)
        if stored is None:
            raise InputMismatch(
                "a question has no result with the frozen fingerprint; run --split all first"
            )
        results.append(stored)
    marks = read_marks(review, ids)
    record = verdict_record(results, marks, frozen)
    _write_new(args.verdict, record, args.overwrite)
    lines = render_metrics(f"all ({len(results)} questions)", score(results, marks))
    held = [r for r in results if r.split == "holdout"]
    lines += render_metrics("holdout (aggregates)", score(held, marks))
    passed = bool(record["passed"])
    lines.append(f"holdout required: {record['holdout_required']}")
    lines.append(f"RESULT: {'PASS' if passed else 'FAIL'} (key test of generation)")
    out.write("\n".join(lines) + "\n")
    return EXIT_PASS if passed else EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
