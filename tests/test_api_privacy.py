"""Phase 6, B5: nothing of a request reaches a log or a body, nothing leaves the process.

* sentinels in a valid question, an invalid one, the answer and an exception message never
  appear in the JSON logs (DEBUG, Uvicorn/Starlette/FastAPI included) or in an error body;
* a fresh interpreter under the network guard imports the API and the UI, creates the app,
  runs its lifespan (fake LLM, synthetic index) and serves requests with no attempt to leave;
* a hostile environment (FastAPI's OpenTelemetry auto-configuration, proxies, a ``.env``) has
  no effect; the launcher runs Uvicorn with the audited settings and reports failures plainly.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from api_support import PacedLLM, make_app, running, stream
from synthetic_generation_repo import QUESTION, IndexedRepo, index_repo

from src.api import __main__ as launcher
from src.api.logs import install as install_scrubber
from src.api.settings import ApiSettings, load_api_settings
from src.indexing.build_index import ExitCode
from src.logging_config import configure_logging

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "SENTINEL_privacy_0f4"


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    yield from index_repo(tmp_path, monkeypatch)


@pytest.fixture
def json_logs() -> Iterator[io.StringIO]:
    sink = io.StringIO()
    configure_logging(logging.DEBUG, stream=sink)
    install_scrubber()
    for name in ("uvicorn", "uvicorn.error", "starlette", "fastapi", "asyncio"):
        logging.getLogger(name).setLevel(logging.DEBUG)
    try:
        yield sink
    finally:
        configure_logging()


@pytest.mark.anyio
async def test_no_request_content_reaches_a_log_or_an_error_body(
    indexed: IndexedRepo, json_logs: io.StringIO
) -> None:
    llm = PacedLLM(pieces=("It adds ", f"273.15 {SENTINEL} ", "[1]."))
    app = make_app(indexed, llm)
    async with running(app) as client:
        answered = await stream(app, {"question": f"{QUESTION} {SENTINEL}"})
        too_long = await client.post("/ask", json={"question": SENTINEL * 200})
        invalid = await client.post("/ask", json={"question": SENTINEL, "mode": SENTINEL})
        foreign = await client.get("/health", headers={"host": f"{SENTINEL}.example"})
        filtered = await stream(app, {"question": QUESTION, "file_path": f"{SENTINEL}.py"})

    assert answered.kinds()[-1] == "final"  # the sentinel answer did go through
    assert SENTINEL in answered.tokens()
    for response in (too_long, invalid, foreign):
        assert SENTINEL not in response.text
    assert filtered.events[-1]["event"] == "error"
    assert SENTINEL not in json.dumps(filtered.events)
    logs = json_logs.getvalue()
    assert '"event": "api.ask"' in logs  # the logs were captured
    assert SENTINEL not in logs


_FRESH = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path

    repo_root, work = sys.argv[1], Path(sys.argv[2])
    sys.path[:0] = [repo_root, repo_root + "/tests", repo_root + "/ui"]
    from src.network_guard import NetworkGuard

    with NetworkGuard() as guard:
        import anyio, httpx
        import api_client, chat_render  # the UI modules
        from fake_embedding import FakeEmbedding
        from fake_llm import FakeLLM
        from src import config
        from src.api.main import Deps, create_app
        from src.api.settings import ApiSettings
        from src.api.state import ServingResources
        from src.indexing import loading
        from src.indexing.build_index import build_index_with_report
        from src.indexing.loading import load_index_with_report
        from src.indexing.vector_store import ChromaIndexStore
        from src.ingestion.chunker import chunk_documents
        from src.ingestion.loader import load_repository
        from src.retrieval.retriever import build_retriever

        root = work / "repo"
        (root / "pkg").mkdir(parents=True)
        (root / "pkg" / "units.py").write_text(
            "def celsius_to_kelvin(value):\\n    return value + 273.15\\n"
        )
        rules = work / "rules"
        rules.write_text("")
        store = ChromaIndexStore(work / "vs", "code")
        build_index_with_report(root, store, FakeEmbedding(), rules_file=rules)
        config.VECTOR_STORE_DIR = work / "vs"
        loading.get_embedding_model = FakeEmbedding
        nodes = chunk_documents(load_repository(root, rules_file=rules))

        def load():
            loaded = load_index_with_report(nodes, repo_path=root)
            pipeline = build_retriever(loaded.index, nodes)
            llm = FakeLLM(["It adds [1]."])
            return ServingResources(nodes, loaded, pipeline, llm, ("python",))

        app = create_app(ApiSettings(), deps=Deps(load=load, repo=root, rules=rules))

        async def main():
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                base = "http://127.0.0.1:8000"
                async with httpx.AsyncClient(transport=transport, base_url=base) as c:
                    health = (await c.get("/health")).status_code
                    info = (await c.get("/info")).status_code
                    ask = await c.post("/ask", json={"question": "how is a value converted?"})
                    return health, info, ask.status_code, ask.text.strip().splitlines()[-1]

        health, info, ask, last = anyio.run(main)
    violations = [repr(v) for v in guard.violations]
    final = json.loads(last)["event"]
    print(json.dumps({"violations": violations, "statuses": [health, info, ask], "final": final}))
    """
)


def test_a_fresh_interpreter_serves_under_the_guard_with_no_attempt_to_leave(
    tmp_path: Path,
) -> None:
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "LC_ALL": "C.UTF-8",
           "ORT_DISABLE_TELEMETRY": "1"}  # fmt: skip
    # S603: trusted input only (this interpreter, a constant script, repo-controlled args).
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", _FRESH, str(REPO_ROOT), str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report == {"violations": [], "statuses": [200, 200, 200], "final": "final"}
    assert not (tmp_path / ".streamlit").exists()  # nothing written to HOME


@pytest.mark.anyio
async def test_fastapi_telemetry_stays_off_in_a_hostile_environment(
    indexed: IndexedRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://203.0.113.10:4318")
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "otlp")
    monkeypatch.setenv("HTTPS_PROXY", "http://203.0.113.10:3128")
    app = make_app(indexed, PacedLLM())

    async with running(app):
        out = await stream(app, {"question": QUESTION})

    assert out.kinds()[-1] == "final"
    assert app._native_telemetry.enabled() is False  # FastAPI's own switch
    assert app._telemetry["auto_configure"] is False


def test_a_dotenv_file_in_the_working_directory_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("API_HOST=0.0.0.0\nAPI_ENABLE_INDEX=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for name in ("API_HOST", "API_ENABLE_INDEX"):
        monkeypatch.delenv(name, raising=False)

    settings = load_api_settings()
    launcher.server_config(object(), settings)  # Uvicorn would load an env_file here

    assert (settings.host, settings.enable_index) == ("127.0.0.1", False)
    assert "API_HOST" not in os.environ
    assert "API_ENABLE_INDEX" not in os.environ


def test_uvicorn_runs_with_the_audited_settings() -> None:
    config = launcher.server_config(object(), ApiSettings())

    assert (config.host, config.port) == ("127.0.0.1", 8000)
    assert config.loop == "asyncio"  # "auto" would pick uvloop, outside the guard's reach
    assert config.log_config is None
    assert config.access_log is False
    assert config.proxy_headers is False
    assert config.server_header is False
    assert config.reload is False


def test_the_launcher_refuses_a_bad_host_before_loading_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_HOST", "0.0.0.0")  # noqa: S104
    out = StringIO()

    code = launcher.main([], stdout=out)

    assert code == 10
    assert out.getvalue().endswith("RESULT: FAIL (exit 10 CONFIGURATION)\n")
    assert "0.0.0.0" not in out.getvalue()  # noqa: S104  # the refused value is not echoed


def test_the_launcher_reports_a_failed_start_up_with_its_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn

    from src.api import main as api_main

    class App:
        class state:  # noqa: N801  # mimics app.state
            startup_failure = ExitCode.INDEX_STALE

    monkeypatch.delenv("API_HOST", raising=False)
    monkeypatch.setattr(api_main, "create_app", lambda settings: App())
    monkeypatch.setattr(uvicorn.Server, "run", lambda self: None)
    out = StringIO()

    code = launcher.main([], stdout=out)

    assert code == 35
    assert out.getvalue().splitlines() == [
        "[FAIL] api: The index no longer matches the repository or was replaced; restart the "
        "service (after `make index` if the repository changed).",
        "RESULT: FAIL (exit 35 INDEX_STALE)",
    ]
    configure_logging()


def _failing_app(record: ExitCode | None) -> Any:
    """An app whose lifespan fails as ``create_app``'s does: it records the code, then raises."""
    from contextlib import asynccontextmanager

    from starlette.applications import Starlette

    @asynccontextmanager
    async def lifespan(app: Starlette) -> Any:
        app.state.startup_failure = record
        if app.state.startup_failure is record:  # always: keeps the yield reachable for mypy
            raise RuntimeError("start-up failed")
        yield  # pragma: no cover  # makes this an async generator

    return Starlette(lifespan=lifespan)


def test_a_failed_start_up_through_the_real_uvicorn_reports_the_recorded_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Phase 8, H26: Uvicorn 0.54 ends a failed lifespan with sys.exit(3) inside
    # Server.startup; the test above replaces Server.run, so it could not see that.
    from src.api import main as api_main

    monkeypatch.delenv("API_HOST", raising=False)
    monkeypatch.setattr(api_main, "create_app", lambda settings: _failing_app(ExitCode.INDEX_STALE))
    out = StringIO()

    code = launcher.main(["--log-level", "warning"], stdout=out)

    assert code == 35
    assert out.getvalue().splitlines()[-1] == "RESULT: FAIL (exit 35 INDEX_STALE)"
    assert out.getvalue().startswith("[FAIL] api: The index no longer matches the repository")
    configure_logging()


def test_uvicorns_exit_is_left_alone_when_the_lifespan_recorded_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api import main as api_main

    monkeypatch.delenv("API_HOST", raising=False)
    monkeypatch.setattr(api_main, "create_app", lambda settings: _failing_app(None))
    out = StringIO()

    with pytest.raises(SystemExit) as raised:
        launcher.main(["--log-level", "warning"], stdout=out)

    assert raised.value.code == 3  # uvicorn.config.STARTUP_FAILURE
    assert out.getvalue() == ""
    configure_logging()


@pytest.mark.anyio
async def test_the_served_schema_names_no_external_host(indexed: IndexedRepo) -> None:
    async with running(make_app(indexed, PacedLLM())) as client:
        schema: Any = (await client.get("/openapi.json")).json()

    text = json.dumps(schema)
    assert "http://" not in text
    assert "https://" not in text
    assert set(schema["paths"]) == {"/health", "/info", "/ask", "/index"}
