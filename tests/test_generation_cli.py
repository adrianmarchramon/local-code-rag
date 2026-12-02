"""Phase 5, Steps 6-7 (B3): the answer CLI and ``make ask``, on a synthetic repository.

The fake embedder and the fake LLM replace Ollama; the question carries a sentinel that must
never reach the logs (the answer streams to stdout by design, so the sentinel's absence is
checked where content must not appear: logs, errors and the dry run's summary).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Iterator
from io import StringIO
from pathlib import Path

import pytest
from fake_llm import FakeLLM, FakePartial
from synthetic_generation_repo import QUESTION, TARGET, IndexedRepo, index_repo, n_of

from src.errors import ConfigurationError, GenerationTimeoutError, InvalidResponseError
from src.generation import cli
from src.generation.render import NO_RESULTS_TEXT
from src.generation.types import GenerationSettings, Prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "zqsentinelcli6303"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    yield from index_repo(tmp_path, monkeypatch)


class TtyInput(StringIO):
    def isatty(self) -> bool:
        return True


def _cite(prompt: Prompt) -> str:
    return f"It adds 273.15 \x1b[31m [{n_of(prompt, TARGET)}]."


def _run(
    repo: IndexedRepo,
    *args: str,
    llm: FakeLLM | None = None,
    question: str | None = QUESTION,
    stdin: StringIO | None = None,
) -> tuple[int, str, str]:
    out, err = StringIO(), StringIO()
    argv = [question] if question is not None else []
    code = cli.main(
        [*argv, "--repo", str(repo.root), "--rules-file", str(repo.rules), *args],
        stdout=out,
        stderr=err,
        stdin=stdin,
        llm=llm if llm is not None else FakeLLM([_cite]),
    )
    return code, out.getvalue(), err.getvalue()


def test_an_answer_streams_escaped_with_its_footer_and_result(repo: IndexedRepo) -> None:
    code, out, err = _run(repo)

    assert code == 0
    assert out.startswith("It adds 273.15 \\x1b[31m [")  # control characters escaped
    assert "\x1b" not in out
    assert f"`{TARGET}:1-3` (cited)" in out
    assert "Warnings:" not in out
    assert out.endswith("RESULT: OK (answered; 5 sources; mode explain; retrieval vector)\n")
    assert err.startswith(cli.SLOW_NOTICE)


def test_the_question_can_come_from_stdin_or_a_terminal(repo: IndexedRepo) -> None:
    piped = _run(repo, question="-", stdin=StringIO(QUESTION + "\n"))
    asked = _run(repo, question="-", stdin=TtyInput(QUESTION + "\nignored second line\n"))

    assert piped[0] == 0
    assert asked[0] == 0
    assert "Question (one line): " in asked[2]


def test_show_prompt_is_a_dry_run_that_never_calls_the_model(repo: IndexedRepo) -> None:
    llm = FakeLLM()

    code, out, err = _run(repo, "--show-prompt", "--mode", "code", llm=llm)

    assert code == 0
    assert llm.calls == 0
    assert out.startswith("=== prompt (mode code; snippets 5; omitted 0;")  # 1,600-token budget
    assert "=== system ===\nYou answer questions" in out
    assert "Assumptions" in out  # the code-mode rules
    assert out.endswith(
        "=== end of prompt (the model was not called) ===\n"
        "RESULT: OK (dry run; the model was not called)\n"
    )
    assert cli.SLOW_NOTICE not in err


def test_a_filter_without_results_abstains_without_the_model(repo: IndexedRepo) -> None:
    llm = FakeLLM()

    code, out, _ = _run(repo, "--language", "python", "--file", "docs/notes.md", llm=llm)
    dry_code, dry_out, _ = _run(
        repo, "--language", "python", "--file", "docs/notes.md", "--show-prompt", llm=llm
    )

    assert code == 0
    assert out.startswith(NO_RESULTS_TEXT)
    assert "RESULT: OK (abstained; 0 sources" in out
    assert dry_code == 0
    assert dry_out.startswith("No snippet was retrieved")
    assert llm.calls == 0


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        (("--file", "src/absent.py"), "file_path is not a file of the index"),
        (("--directory", "nowhere"), "directory is not a directory of the index"),
        (("--language", "cobol"), "Unknown language"),
    ],
)
def test_filter_errors_exit_2(repo: IndexedRepo, args: tuple[str, str], fragment: str) -> None:
    llm = FakeLLM()

    code, out, _ = _run(repo, *args, llm=llm)

    assert code == 2
    assert fragment in out
    assert out.endswith("RESULT: FAIL (exit 2 USAGE)\n")
    assert llm.calls == 0


@pytest.mark.parametrize(
    ("question", "code", "name"),
    [("   ", 2, "USAGE"), ("x" * 2001, 41, "CONTEXT_BUDGET")],
)
def test_bad_questions_fail_before_anything_is_loaded(
    repo: IndexedRepo, monkeypatch: pytest.MonkeyPatch, question: str, code: int, name: str
) -> None:
    from src.ingestion import loader

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("nothing may be loaded for an unusable question")

    monkeypatch.setattr(loader, "load_repository", forbidden)

    exit_code, out, err = _run(repo, question=question)

    assert exit_code == code
    assert out.endswith(f"RESULT: FAIL (exit {code} {name})\n")
    assert cli.SLOW_NOTICE not in err


def test_a_stale_index_exits_35(repo: IndexedRepo) -> None:
    (repo.root / TARGET).write_text("def celsius_to_kelvin(value):\n    return value\n")

    code, out, _ = _run(repo)

    assert code == 35
    assert out.endswith("RESULT: FAIL (exit 35 INDEX_STALE)\n")


def test_a_deadline_with_partial_text_is_marked_incomplete_and_exits_40(
    repo: IndexedRepo,
) -> None:
    llm = FakeLLM([FakePartial("It adds 273.15", GenerationTimeoutError("total deadline"))])

    code, out, _ = _run(repo, llm=llm)

    assert code == 40
    assert out.startswith("It adds 273.15")
    assert "\n[INCOMPLETE] The answer above is partial and must not be used.\n" in out
    assert out.endswith("RESULT: FAIL (exit 40 GENERATION_TIMEOUT)\n")


def test_an_invalid_response_exits_42(repo: IndexedRepo) -> None:
    code, out, _ = _run(repo, llm=FakeLLM([InvalidResponseError("blank")]))

    assert code == 42
    assert "[INCOMPLETE]" not in out
    assert out.endswith("RESULT: FAIL (exit 42 INVALID_RESPONSE)\n")


def test_ctrl_c_closes_marks_incomplete_and_exits_130(repo: IndexedRepo) -> None:
    code, out, _ = _run(repo, llm=FakeLLM([FakePartial("It adds", KeyboardInterrupt())]))

    assert code == cli.INTERRUPTED == 130
    assert "\n[INCOMPLETE] Interrupted: the answer above is partial.\n" in out
    assert out.endswith("RESULT: FAIL (exit 130 INTERRUPTED)\n")


def test_a_non_loopback_connection_exits_14(repo: IndexedRepo) -> None:
    def leak(prompt: Prompt) -> str:
        socket.create_connection(("203.0.113.9", 9), timeout=0.01)
        return "unreachable"

    code, out, _ = _run(repo, llm=FakeLLM([leak]))

    assert code == 14
    assert out.endswith("RESULT: FAIL (exit 14 EXTERNAL_NETWORK)\n")


def test_a_configuration_error_exits_10(repo: IndexedRepo, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> GenerationSettings:
        raise ConfigurationError("bad settings")

    monkeypatch.setattr(GenerationSettings, "from_config", staticmethod(broken))

    code, out, _ = _run(repo)

    assert code == 10
    assert out.endswith("RESULT: FAIL (exit 10 CONFIGURATION)\n")


def test_every_run_logs_its_identity_and_never_the_content(
    repo: IndexedRepo, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    _run(repo, question=f"{QUESTION} {SENTINEL}", llm=FakeLLM([f"It adds {SENTINEL} [1]."]))

    (run,) = [r.__dict__ for r in caplog.records if r.getMessage() == "generation.run"]
    assert run["node_digest"] == repo.loaded.manifest.node_digest
    assert run["index_generation"] == repo.loaded.generation
    assert run["retrieval_mode"] == "vector"
    assert "corpus_head" in run
    assert all(SENTINEL not in json.dumps(r.__dict__, default=str) for r in caplog.records)


def test_the_answer_module_runs_the_cli() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "src.generation.answer", "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
        env={**os.environ, "ORT_DISABLE_TELEMETRY": "1"},
        timeout=120,
    )

    assert "usage: python -m src.generation.cli" in done.stdout
    assert "--show-prompt" in done.stdout


@pytest.mark.parametrize(
    ("target", "module", "flags"),
    [
        ("ask", "src.generation.cli", "ASK_FLAGS=--mode code"),
        ("search", "src.indexing.search", "SEARCH_FLAGS=--top-k 5"),
        ("retrieve", "src.retrieval.cli", "RETRIEVE_FLAGS=--mode vector"),
    ],
)
def test_make_targets_take_the_question_by_stdin_untouched(
    tmp_path: Path, target: str, module: str, flags: str
) -> None:
    """A question with backticks, $ and $(...) reaches the CLI intact; nothing runs."""
    marker = tmp_path / "executed"
    question = f"why `touch {marker}` and $HOME and $(touch {marker}) {SENTINEL}?"
    stub = tmp_path / "stub.sh"
    stub.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$@" > "$STUB_ARGS"\ncat > "$STUB_STDIN"\n', encoding="utf-8"
    )
    make = shutil.which("make")
    assert make is not None  # fails, never skips, without make
    env = {
        **os.environ,
        "STUB_ARGS": str(tmp_path / "args"),
        "STUB_STDIN": str(tmp_path / "stdin"),
    }

    subprocess.run(  # noqa: S603 (fixed argv; the question goes through stdin only)
        [make, "-s", "-C", str(REPO_ROOT), target, f"UV_RUN=sh {stub}", flags],
        input=question,
        text=True,
        check=True,
        env=env,
        timeout=60,
    )

    assert (tmp_path / "stdin").read_text(encoding="utf-8") == question
    args = (tmp_path / "args").read_text(encoding="utf-8").splitlines()
    assert args == ["python", "-m", module, "-", *flags.split("=", 1)[1].split()]
    assert not marker.exists()
