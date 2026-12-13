"""Phase 6, B5: the real API and UI on loopback, the real model, a synthetic repository.

Marked ``integration`` (``make test-integration``): needs Ollama with the configured models,
``strace`` and free ports 8765/8501. Never the corpus, never the real index: a synthetic
repository indexed with the real embedder into a temporary store. At most two generations:
one answerable question through the UI's client, one question without an answer through the
chat script (``AppTest``) against the real API.

Evidence independent of the in-process guard: ``make api`` and ``make ui`` run under
``strace -f -e trace=network``; every destination they connect or send to must be loopback, no
DNS query may be made, both listen on 127.0.0.1 only (``ss``), and the UI writes nothing to its
temporary ``HOME``. A summary (aggregates only) is written to ``API_INTEGRATION_REPORT`` if set.

Phase 8: ``make ui`` runs ``ui/launcher.py``, and while it is traced the UI gets three websocket
handshakes (``ws_probe``): its own origin (accepted), a foreign ``Origin`` and a DNS-rebinding
pair (foreign ``Origin`` equal to a foreign ``Host``), both refused. Before the launcher, the
foreign ``Origin`` made Streamlit look up its IP on the internet (docs/decisions.md, 20.18).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import ws_probe
from synthetic_generation_repo import FILES

REPO_ROOT = Path(__file__).resolve().parents[1]
API_PORT = 8765
UI_PORT = 8501
ANSWERABLE = "How is a celsius value converted to kelvin? Cite the snippet."
UNANSWERABLE = "Which message broker does this project publish events to?"
pytestmark = pytest.mark.integration


def _tool(name: str) -> str:
    path = shutil.which(name)
    assert path is not None, f"{name} is required"
    return path


def _env(tmp: Path, **extra: str) -> dict[str, str]:
    uv = _tool("uv")
    cache = subprocess.run(  # noqa: S603  # the project's own uv, constant arguments
        [uv, "cache", "dir"], capture_output=True, text=True, check=True
    ).stdout.strip()
    home = tmp / "home"
    for sub in ("home", "xdg-cache", "xdg-config", "xdg-data", "hf"):
        (tmp / sub).mkdir(exist_ok=True)
    return {
        "PATH": f"{Path(uv).parent}:{Path(_tool('make')).parent}:/usr/bin:/bin",
        "HOME": str(home),
        "XDG_CACHE_HOME": str(tmp / "xdg-cache"),
        "XDG_CONFIG_HOME": str(tmp / "xdg-config"),
        "XDG_DATA_HOME": str(tmp / "xdg-data"),
        "HF_HOME": str(tmp / "hf"),
        "UV_CACHE_DIR": cache,  # uv's own cache (tooling), so the temporary HOME stays runtime-only
        "ORT_DISABLE_TELEMETRY": "1",
        "LC_ALL": "C.UTF-8",
        **extra,
    }


def _destinations(log: Path) -> dict[str, list[str]]:
    """Addresses the traced processes connected or sent to, and the ports they bound."""
    text = log.read_text(errors="replace")
    contacted: set[str] = set()
    for line in text.splitlines():
        if not re.search(r"\b(connect|sendto|sendmsg)\(", line):
            continue
        for address in re.findall(r'inet_addr\("([0-9.]+)"\)', line):
            contacted.add(address)
        for address in re.findall(r'inet_pton\(AF_INET6, "([0-9a-f:.]+)"', line):
            contacted.add(address)
    loopback = {a for a in contacted if a.startswith("127.") or a in {"::1", "::ffff:127.0.0.1"}}
    dns = sorted(set(re.findall(r"htons\(53\)", text)))
    bind = (
        r"bind\(\d+, \{sa_family=AF_INET6?, sin6?_port=htons\((\d+)\), "
        r'(?:sin_addr=inet_addr\("([0-9.]+)"\)'
        r'|[^}]*inet_pton\(AF_INET6, "([0-9a-f:.]+)"\))'
    )
    binds = sorted(set(re.findall(bind, text)))
    return {
        "non_loopback": sorted(contacted - loopback),
        "dns": dns,
        "binds": [":".join(b for b in bind if b) for bind in binds],
    }


def _wait_http(url: str, timeout: float) -> int:
    deadline = time.monotonic() + timeout
    with httpx.Client(trust_env=False, timeout=5) as client:
        while time.monotonic() < deadline:
            try:
                return client.get(url).status_code
            except httpx.HTTPError:
                time.sleep(0.5)
    raise AssertionError(f"{url} never answered")


def _listening(ports: tuple[int, ...]) -> list[str]:
    out = subprocess.run(  # noqa: S603  # ss, constant arguments
        [_tool("ss"), "-Htln"], capture_output=True, text=True, check=True
    ).stdout
    return sorted(
        line.split()[3]
        for line in out.splitlines()
        if any(line.split()[3].endswith(f":{port}") for port in ports)
    )


def _stop(process: subprocess.Popen[bytes]) -> int:
    """SIGINT to the whole process group (strace, make, uv and the server), as Ctrl+C would:
    a signal to strace alone detaches it and leaves the server running."""
    os.killpg(process.pid, signal.SIGINT)
    try:
        return process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        return process.wait(timeout=10)


def test_api_and_ui_serve_a_synthetic_repository_with_the_real_model_on_loopback_only(
    tmp_path: Path,
) -> None:
    assert _listening((API_PORT, UI_PORT)) == [], "ports 8765/8501 must be free"
    repo = tmp_path / "repo"
    for relative, text in FILES.items():
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (repo / relative).write_text(text, encoding="utf-8")
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    store = tmp_path / "vs"
    env = _env(
        tmp_path,
        REPO_PATH=str(repo),
        INGEST_IGNORE_FILE=str(rules),
        VECTOR_STORE_DIR=str(store),
        API_PORT=str(API_PORT),
    )
    report: dict[str, Any] = {}

    started = time.monotonic()
    built = subprocess.run(  # noqa: S603  # this interpreter and the project's module
        [sys.executable, "-m", "src.indexing.build_index", "--repo", str(repo),
         "--rules-file", str(rules)],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert built.returncode == 0, built.stdout[-500:]
    report["index_s"] = round(time.monotonic() - started, 1)

    strace, make = _tool("strace"), _tool("make")
    api_log, ui_log = tmp_path / "api.strace", tmp_path / "ui.strace"
    trace = [strace, "-f", "-qq", "-s", "256", "-e", "trace=network", "-o"]
    api = subprocess.Popen(  # noqa: S603  # strace + make api, constant arguments
        [*trace, str(api_log), make, "--no-print-directory", "api"],
        cwd=REPO_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )  # fmt: skip
    ui: subprocess.Popen[bytes] | None = None
    try:
        started = time.monotonic()
        assert _wait_http(f"http://127.0.0.1:{API_PORT}/health", 180) == 200
        report["api_ready_s"] = round(time.monotonic() - started, 1)

        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import api_client

        client = api_client.ApiClient(f"http://127.0.0.1:{API_PORT}")
        started = time.monotonic()
        events = list(client.ask(ANSWERABLE, "explain", None))
        report["answer_s"] = round(time.monotonic() - started, 1)
        final = events[-1]
        assert isinstance(final, api_client.Finished), type(final).__name__
        tokens = "".join(e.text for e in events if isinstance(e, api_client.Token))
        assert tokens == final.result.answer
        report["answer"] = {
            "status": final.result.status,
            "warnings": list(final.result.warnings),
            "cited": sum(s.cited for s in final.result.sources),
            "kinds": sorted({type(e).__name__ for e in events}),
        }

        from streamlit.testing.v1 import AppTest

        os.environ["API_URL"] = f"http://127.0.0.1:{API_PORT}"
        try:
            app = AppTest.from_file(str(REPO_ROOT / "ui" / "app.py"), default_timeout=600)
            app.run()
            started = time.monotonic()
            app.chat_input[0].set_value(UNANSWERABLE).run()
            report["ui_answer_s"] = round(time.monotonic() - started, 1)
        finally:
            del os.environ["API_URL"]
        assert not app.exception
        assert [e.value for e in app.error] == []
        assert len(app.chat_message) == 2
        report["ui"] = {
            "info": [str(i.value)[:40] for i in app.info],
            "warnings": [str(w.value)[:40] for w in app.warning],
        }

        ui = subprocess.Popen(  # noqa: S603  # strace + make ui, constant arguments
            [*trace, str(ui_log), make, "--no-print-directory", "ui"],
            cwd=REPO_ROOT, env={**env, "API_URL": f"http://127.0.0.1:{API_PORT}"},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )  # fmt: skip
        assert _wait_http(f"http://127.0.0.1:{UI_PORT}/_stcore/health", 120) == 200
        report["ui_ws"] = ws_probe.probes(UI_PORT)  # traced: no lookup may follow
        time.sleep(30)  # idle, as the owner's A7 will leave it
        with httpx.Client(trust_env=False, timeout=10) as browserless:
            report["ui_http"] = [
                browserless.get(f"http://127.0.0.1:{UI_PORT}{p}").status_code
                for p in ("/", "/_stcore/health")
            ]
        report["listening"] = _listening((API_PORT, UI_PORT))
    finally:
        if ui is not None:
            report["ui_exit"] = _stop(ui)
        report["api_exit"] = _stop(api)
        deadline = time.monotonic() + 30
        while _listening((API_PORT, UI_PORT)) and time.monotonic() < deadline:
            time.sleep(0.5)
        report["left_listening"] = _listening((API_PORT, UI_PORT))

    report["api_trace"] = _destinations(api_log)
    report["ui_trace"] = _destinations(ui_log)
    report["home_files"] = sorted(
        str(p.relative_to(tmp_path))
        for sub in ("home", "xdg-cache", "xdg-config", "xdg-data", "hf")
        for p in (tmp_path / sub).rglob("*") if p.is_file()
    )  # fmt: skip
    if os.environ.get("API_INTEGRATION_REPORT"):
        Path(os.environ["API_INTEGRATION_REPORT"]).write_text(json.dumps(report, indent=1))

    assert report["left_listening"] == []  # both stopped on Ctrl+C
    assert report["listening"] == [f"127.0.0.1:{UI_PORT}", f"127.0.0.1:{API_PORT}"]
    assert report["ui_http"] == [200, 200]
    assert report["ui_ws"] == {"own_origin": 101, "foreign_origin": 403, "rebinding": 403}
    assert report["api_trace"]["non_loopback"] == []
    assert report["ui_trace"]["non_loopback"] == []
    assert report["api_trace"]["dns"] == []
    assert report["ui_trace"]["dns"] == []
    assert all(
        b.startswith(("8765:127.0.0.1", "8501:127.0.0.1")) or b.startswith("0:")
        for b in report["api_trace"]["binds"] + report["ui_trace"]["binds"]
    )
    assert not any(".streamlit" in f or "credentials" in f for f in report["home_files"])
    assert report["answer"]["status"] in {"answered", "abstained"}
