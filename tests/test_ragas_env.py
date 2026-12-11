"""Phase 7, B2: environment and logger hygiene of a RAGAS evaluation (no ragas imported)."""

from __future__ import annotations

import io
import logging
import stat
import sys
import types
from pathlib import Path

import pytest

from src.errors import EvaluationEnvironmentError
from src.evaluation import ragas_env
from src.indexing.build_index import ExitCode, exit_code_for
from src.logging_config import configure_logging

SENTINEL = "SENTINEL_env_2b7"


@pytest.mark.parametrize(
    "name",
    [
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_TRACING",
        "LANGSMITH_API_KEY",
        "HF_ENDPOINT",
        "HF_TOKEN",
        "openai_api_key",
    ],
)
def test_each_family_is_refused_by_name_never_by_value(name: str) -> None:
    env = {"PATH": "/usr/bin", name: f"{SENTINEL}-value"}

    with pytest.raises(EvaluationEnvironmentError) as caught:
        ragas_env.check_inherited(env)

    assert name in str(caught.value)
    assert SENTINEL not in str(caught.value)
    assert exit_code_for(caught.value) is ExitCode.CONFIGURATION


def test_a_clean_environment_passes() -> None:
    ragas_env.check_inherited({"PATH": "/usr/bin", "HOME": "/home/x", "OLLAMA_NO_CLOUD": "1"})


def test_the_inherited_check_runs_before_anything_is_written(tmp_path: Path) -> None:
    env = {"HF_ENDPOINT": "http://203.0.113.9"}

    with pytest.raises(EvaluationEnvironmentError):
        ragas_env.prepare_runtime(tmp_path / "private", env)

    assert env == {"HF_ENDPOINT": "http://203.0.113.9"}
    assert not (tmp_path / "private").exists()


def test_the_runtime_values_are_written_in_private_directories(tmp_path: Path) -> None:
    env: dict[str, str] = {"PATH": "/usr/bin"}

    ragas_env.prepare_runtime(tmp_path / "private", env)

    assert env["RAGAS_DO_NOT_TRACK"] == "true"
    assert env["TQDM_DISABLE"] == "1"
    assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "1"
    for key in ("HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "HF_HOME"):
        path = Path(env[key])
        assert path.is_relative_to(tmp_path / "private")
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
    assert "src.config" in sys.modules  # imported before HOME changed


def test_an_already_imported_ragas_must_have_its_analytics_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = types.ModuleType("ragas._analytics")
    fake.do_not_track = lambda: False  # type: ignore[attr-defined]  # test double
    monkeypatch.setitem(sys.modules, "ragas._analytics", fake)

    with pytest.raises(EvaluationEnvironmentError, match="start a new process"):
        ragas_env.verify_ragas_telemetry_off({"RAGAS_DO_NOT_TRACK": "true"})

    fake.do_not_track = lambda: True  # type: ignore[attr-defined]  # test double
    ragas_env.verify_ragas_telemetry_off({"RAGAS_DO_NOT_TRACK": "true"})
    with pytest.raises(EvaluationEnvironmentError, match="must be true"):
        ragas_env.verify_ragas_telemetry_off({"RAGAS_DO_NOT_TRACK": "1"})


@pytest.mark.parametrize(
    "name",
    [
        "ragas.metrics.collections",
        "langchain_core.callbacks",
        "openai._base_client",
        "instructor",
        "datasets.load",
        "langsmith.client",
        "httpx",
        "TENACITYRetry[generate]",
    ],
)
def test_third_party_records_are_withheld_even_at_debug(name: str) -> None:
    sink = io.StringIO()
    configure_logging(logging.DEBUG, stream=sink)
    library = logging.getLogger(name)
    previous = library.level
    try:
        ragas_env.contain_third_party_loggers()
        library.setLevel(logging.DEBUG)  # a library that lowers its own level after us
        try:
            raise ValueError(f"{SENTINEL} in an exception")
        except ValueError:
            library.warning("prompt: %s", f"{SENTINEL} in args", exc_info=True)
        library.debug(f"{SENTINEL} at debug")
        logging.getLogger("src.evaluation.judge").info("judge.call", extra={"outcome": "ok"})
    finally:
        library.setLevel(previous)
        configure_logging()

    text = sink.getvalue()
    assert SENTINEL not in text
    assert ragas_env.WITHHELD in text
    assert '"event": "judge.call"' in text  # the project's own records are untouched


def test_containing_twice_installs_one_filter_per_handler() -> None:
    configure_logging(logging.INFO, stream=io.StringIO())
    try:
        ragas_env.contain_third_party_loggers()
        ragas_env.contain_third_party_loggers()
        for handler in logging.getLogger().handlers:
            names = [getattr(f, "name", None) for f in handler.filters]
            assert names.count(ragas_env.FILTER_NAME) == 1
        assert logging.getLogger("ragas").level == logging.WARNING
    finally:
        configure_logging()
