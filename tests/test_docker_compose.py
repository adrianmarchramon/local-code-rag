"""Phase 8, B5: the Compose stack, run for real in the test project ``lcr-test`` (marker ``docker``,
``make test-docker``; outside ``make check``).

A synthetic five-file repository is prepared (``make docker-prepare``), served, questioned
through the UI container's own API client, re-indexed and broken on purpose. Privacy criterion 5
is checked where a test can check it:

* 5b: from ``ollama`` and ``api``, external DNS and TCP fail; the same probe on a normal Docker
  network succeeds (the positive control: one DNS lookup of example.com and one TCP handshake
  with 1.1.1.1:443, no payload, per run);
* 5d/5h: a capture inside each service's network namespace (``tests/netns_sniffer.py``) during a
  question: no external packet and no name but the project's own sent to the resolver, with
  local packets seen (the capture works);
* 5f: the stack adds listening sockets on 127.0.0.1 only;
* 5g: proxies injected by Docker's client configuration, ``OLLAMA_HOST``, ``OPENAI_*`` and extra
  variables in the env file change nothing, and the injected proxies are visible (the hostile
  environment was real); foreign ``Host``/``Origin`` are refused;
* the logs hold no question, answer or code.

The first run on a machine downloads what the preparation announces (images, packages, models).
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
import ws_probe
from stack_support import (
    API_IMAGE,
    EVENT,
    OVERRIDE,
    PROJECT,
    SERVICES,
    UI_PORT,
    Stack,
    readable_tree,
    run,
    sentinels,
    sniffing,
    tcp_listeners,
)
from synthetic_generation_repo import FILES, QUESTION, TARGET

pytestmark = pytest.mark.docker

ALLOWED_NAMES: Final = {"api", "ollama"}  # the only names the services may look up
PROXY: Final = "http://proxy.invalid:3128"
HOSTILE: Final = ("evil.invalid", "sk-hostile", "proxy.invalid")
EGRESS_PROBE: Final = (
    "if getent ahostsv4 example.com >/dev/null 2>&1; then echo dns=ok; else echo dns=fail; fi; "
    'if timeout 5 bash -c "exec 3<>/dev/tcp/1.1.1.1/443" 2>/dev/null; '
    "then echo tcp=ok; else echo tcp=fail; fi"
)
ASK: Final = """
import json, sys
sys.path.insert(0, 'ui')
import api_client
events = list(api_client.ApiClient('http://api:8000').ask(sys.argv[1], 'explain', None))
final = events[-1]
assert isinstance(final, api_client.Finished), type(final).__name__
tokens = ''.join(e.text for e in events if isinstance(e, api_client.Token))
r = final.result
print(json.dumps({'status': r.status, 'cited': sum(s.cited for s in r.sources),
                  'tokens_equal_answer': tokens == r.answer, 'answer': r.answer}))
"""
INFO: Final = (
    "import sys; sys.path.insert(0, 'ui'); import api_client; "
    "api_client.ApiClient('http://api:8000').info(); print('info ok')"
)
HEALTH: Final = (
    "import json, urllib.request as u; "
    "print(json.dumps(json.load(u.build_opener(u.ProxyHandler({}))"
    ".open('http://127.0.0.1:8000/health', timeout=5))))"
)
STATUS: Final = """
import urllib.request as u, urllib.error as e
opener = u.build_opener(u.ProxyHandler({}))
def status(path, host=None):
    request = u.Request('http://127.0.0.1:8000' + path, headers={'Host': host} if host else {})
    try:
        return opener.open(request, timeout=5).status
    except e.HTTPError as error:
        return error.code
print(status('/docs'), status('/redoc'), status('/health', 'rebind.example'))
"""
_kept: dict[str, str] = {}  # outputs kept in memory between tests (never written anywhere)


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    workdir = tmp_path_factory.mktemp("lcr-test")
    repo = workdir / "repo"
    for rel, text in FILES.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    readable_tree(repo)
    override = workdir / "test.override.yml"
    override.write_text(OVERRIDE, encoding="utf-8")
    created = Stack(workdir=workdir, repo=repo, env_file=workdir / "env", override=override)
    first = created.make("docker-prepare", repo=True)
    _kept["first-preparation"] = first.stdout + first.stderr
    assert first.returncode == 0, first.stderr[-3000:]
    try:
        yield created
    finally:
        created.make("docker-down")  # containers and networks; volumes and images stay


def _lines(output: str, prefix: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith(prefix)]


def _wait_until_exited(stack: Stack, service: str, timeout_s: float = 240) -> str:
    deadline = time.monotonic() + timeout_s
    state = ""
    while time.monotonic() < deadline:
        state = stack.inspect(service, "{{.State.Status}} {{.RestartCount}} {{.State.ExitCode}}")
        status, restarts, _ = state.split()
        if status == "exited" and int(restarts) >= 3:
            return state.strip()
        time.sleep(2)
    raise AssertionError(f"{service} did not settle: {state}")


def test_the_preparation_indexes_only_after_the_route_out_is_gone(stack: Stack) -> None:
    output = _kept["first-preparation"]
    steps = output.splitlines()
    mounted = steps.index(
        "step 6-7: mounting the repository read-only and checking that every file can be read"
    )
    if any("temporary route out" in line for line in steps):  # this run downloaded models
        removed = next(i for i, s in enumerate(steps) if s.startswith("step 5: removed"))
        assert removed < mounted
    else:
        assert "step 4: all three models are present; no route out is opened" in steps
    assert run(["docker", "network", "ls", "-q", "--filter", f"name={PROJECT}_egress"]).stdout == ""
    assert stack.env_file.read_text(encoding="utf-8") == (
        "# Written by make docker-prepare: the repository docker compose mounts, read-only.\n"
        f"LCR_REPO_PATH='{stack.repo}'\n"
    )
    assert len(_lines(output, "model ")) == 3
    assert all(line.endswith("(as evaluated)") for line in _lines(output, "model "))
    assert "RESULT: OK (exit 0 OK)" in steps


def test_a_second_preparation_opens_no_route_out(stack: Stack) -> None:
    second = stack.make("docker-prepare")  # no REPO: the one in the env file
    assert second.returncode == 0, second.stderr[-3000:]
    assert "step 4: all three models are present; no route out is opened" in second.stdout
    assert "egress" not in second.stdout + second.stderr
    assert _lines(second.stdout, "Indexed: ") == [
        f"Indexed: {len(FILES)} documents -> {len(FILES)} nodes "
        f"({len(FILES)} reused, 0 embedded, 0 removed)"
    ]


def test_up_starts_healthy_without_pulling_or_building_and_listens_on_loopback_only(
    stack: Stack,
) -> None:
    stack.compose("down")
    images = run(["docker", "images", "-q", "--no-trunc"]).stdout
    before = tcp_listeners()

    up = stack.compose("up", "-d", "--wait")

    assert stack.health() == dict.fromkeys(SERVICES, "healthy")
    assert not {"Pulling", "Building", "Built"} & set((up.stdout + up.stderr).split())
    assert run(["docker", "images", "-q", "--no-trunc"]).stdout == images
    added = tcp_listeners() - before
    assert f"127.0.0.1:{UI_PORT}" in added
    assert all(address.startswith("127.") for address in added), added
    ports = {s: run(["docker", "port", stack.container(s)]).stdout.strip() for s in SERVICES}
    assert ports == {"ollama": "", "api": "", "ui": f"8501/tcp -> 127.0.0.1:{UI_PORT}"}  # no UDP


def test_the_api_serves_a_current_index_no_docs_and_only_its_own_host(stack: Stack) -> None:
    health = json.loads(stack.python("api", HEALTH))
    assert health == {"status": "ok", "index_loaded": True, "index_current": True}
    assert stack.python("api", STATUS).split() == ["404", "404", "400"]


def test_the_ui_websocket_accepts_only_its_own_origin(stack: Stack) -> None:
    assert ws_probe.probes(UI_PORT) == {"own_origin": 101, "foreign_origin": 403, "rebinding": 403}


def test_ollama_and_the_api_cannot_reach_outside_and_the_probe_can(stack: Stack) -> None:
    for service in ("ollama", "api"):
        probe = stack.compose("exec", "-T", service, "bash", "-c", EGRESS_PROBE).stdout
        assert probe.split() == ["dns=fail", "tcp=fail"], service
    control = run(
        ["docker", "run", "--rm", "--network", "bridge", "--cap-drop", "ALL",
         "--security-opt", "no-new-privileges:true", "--entrypoint", "bash", API_IMAGE,
         "-c", EGRESS_PROBE]
    ).stdout  # fmt: skip
    assert control.split() == ["dns=ok", "tcp=ok"]  # the positive control


def test_a_question_is_answered_with_citations_and_nothing_leaves_the_project(
    stack: Stack,
) -> None:
    with sniffing(stack, SERVICES) as reports:
        out = stack.python("ui", ASK, QUESTION)
    result = json.loads(out.strip().splitlines()[-1])
    _kept["question"] = result.pop("answer")
    assert result == {"status": "answered", "cited": result["cited"], "tokens_equal_answer": True}
    assert result["cited"] >= 1
    assert set(reports) == set(SERVICES)
    for service, report in reports.items():
        assert report.external == 0, (service, report.external_peers)
        assert report.dns_names <= ALLOWED_NAMES, (service, sorted(report.dns_names))
        assert report.local > 0, service  # the capture saw the traffic
    assert "api" in reports["ui"].dns_names  # and the lookups
    assert "ollama" in reports["api"].dns_names


def test_the_logs_hold_no_question_answer_or_code(stack: Stack) -> None:
    logs = stack.compose("logs", "--no-color").stdout
    assert {"api.started", "ingestion.loaded", "index.loaded"} <= set(EVENT.findall(logs))
    lowered = logs.lower()
    hidden = sentinels(QUESTION, _kept["question"], stack.repo)
    assert len(hidden) > 10
    assert sorted(s for s in hidden if s in lowered) == []


def test_telemetry_is_off_in_every_container(stack: Stack) -> None:
    assert stack.environment("ollama")["OLLAMA_NO_CLOUD"] == "1"
    for service in ("api", "ui"):
        assert stack.environment(service)["ORT_DISABLE_TELEMETRY"] == "1", service
    gather = stack.python(
        "ui",
        "from streamlit import config; config.get_config_options(force_reparse=True); "
        "print(config.get_option('browser.gatherUsageStats'))",
    )
    assert gather.strip() == "False"


def test_a_hostile_environment_changes_nothing(stack: Stack, tmp_path: Path) -> None:
    docker_config = tmp_path / "docker-config"
    docker_config.mkdir()
    proxies = {"httpProxy": PROXY, "httpsProxy": PROXY, "allProxy": "socks5://proxy.invalid:1080"}
    (docker_config / "config.json").write_text(json.dumps({"proxies": {"default": proxies}}))
    hostile_env = tmp_path / "hostile.env"
    hostile_env.write_text(
        stack.env_file.read_text(encoding="utf-8")
        + "OLLAMA_BASE_URL=http://evil.invalid:11434\nOPENAI_API_KEY=sk-hostile\n"
        + f"HTTPS_PROXY={PROXY}\nAPI_TRUSTED_HOSTS=evil.invalid\n",
        encoding="utf-8",
    )
    shell = {
        "DOCKER_CONFIG": str(docker_config),
        "OLLAMA_HOST": "http://evil.invalid:11434",
        "OPENAI_API_KEY": "sk-hostile",
        "OPENAI_BASE_URL": "http://evil.invalid/v1",
        "HTTP_PROXY": PROXY,
        "HTTPS_PROXY": PROXY,
        "ALL_PROXY": PROXY,
    }
    hostile = dataclasses.replace(stack, env_file=hostile_env)
    try:
        hostile.compose("up", "-d", "--wait", "--force-recreate", env=shell)
        assert stack.health() == dict.fromkeys(SERVICES, "healthy")  # the API verified its models
        assert stack.environment("ollama")["HTTP_PROXY"] == PROXY  # Docker did inject them
        for service in ("api", "ui"):  # ...except where compose.yaml declares them empty (H27)
            env = stack.environment(service)
            proxies = {k: v for k, v in env.items() if k.lower().endswith("_proxy")}
            assert len(proxies) == 10, service
            assert set(proxies.values()) == {""}, service
        for service in SERVICES:
            env = stack.environment(service)
            leaked = {k for k, v in env.items() if any(h in v for h in HOSTILE[:2])}
            assert leaked == set(), service
            assert not [k for k in env if k.startswith("OPENAI_")], service
        api = stack.environment("api")
        assert (api["OLLAMA_BASE_URL"], api["API_TRUSTED_HOSTS"]) == ("http://ollama:11434", "api")
        with sniffing(stack, ("ui", "api")) as reports:
            assert stack.python("ui", INFO).strip() == "info ok"
            json.loads(stack.python("api", HEALTH))
        assert set(reports) == {"ui", "api"}
        for service, report in reports.items():
            assert report.external == 0, (service, report.external_peers)
            assert report.dns_names <= ALLOWED_NAMES, (service, sorted(report.dns_names))
    finally:
        stack.compose("up", "-d", "--wait", "--force-recreate")
    assert not any(HOSTILE[0] in v for v in stack.environment("api").values())


def test_reindexing_serves_the_change_whatever_the_shell_exports(
    stack: Stack, tmp_path: Path
) -> None:
    target = stack.repo / TARGET
    target.write_text(
        target.read_text(encoding="utf-8")
        + "\n\ndef rankine(kelvin: float) -> float:\n    return kelvin * 1.8\n",
        encoding="utf-8",
    )
    elsewhere = tmp_path / "another-repository"
    elsewhere.mkdir()

    reindex = stack.make("docker-reindex", env={"LCR_REPO_PATH": str(elsewhere)})

    assert reindex.returncode == 0, reindex.stderr[-3000:]
    assert any(
        line.startswith("warning: LCR_REPO_PATH is set") for line in reindex.stdout.splitlines()
    )
    assert _lines(reindex.stdout, "Indexed: ")[0].endswith("(5 reused, 1 embedded, 0 removed)")
    assert "the API is serving the new index" in reindex.stdout
    assert json.loads(stack.python("api", HEALTH))["index_current"] is True


def test_unreadable_paths_stop_the_reindex_and_leave_the_api_stopped(stack: Stack) -> None:
    hidden_file = stack.repo / "src" / "storage" / "ledger.py"
    hidden_dir = stack.repo / "docs"
    hidden_file.chmod(0o600)
    hidden_dir.chmod(0o700)
    try:
        failed = stack.make("docker-reindex")
    finally:
        hidden_file.chmod(0o644)
        hidden_dir.chmod(0o755)
    assert failed.returncode != 0
    assert (
        "[FAIL] unreadable: 1 files and 1 directories cannot be read by this user; "
        "make them readable and run it again"
    ) in failed.stdout
    assert "RESULT: FAIL (unreadable paths) (exit 22 UNREADABLE)" in failed.stdout
    assert "error: the container's user (UID 10001) cannot read" in failed.stderr
    assert "the API is stopped until the repository is indexed" in failed.stderr
    assert stack.health()["api"] == "exited"

    again = stack.make("docker-reindex")
    assert again.returncode == 0, again.stderr[-3000:]
    stack.compose("up", "-d", "--wait")
    assert stack.health() == dict.fromkeys(SERVICES, "healthy")


def test_a_changed_repository_stops_the_api_with_exit_35_until_reindexed(stack: Stack) -> None:
    target = stack.repo / TARGET
    target.write_text(target.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    stack.compose("restart", "api")

    state = _wait_until_exited(stack, "api")

    assert state.split()[2] == "35"  # H26: the recorded code, not uvicorn's 3
    logs = stack.compose("logs", "--no-color", "api").stdout
    assert "RESULT: FAIL (exit 35 INDEX_STALE)" in logs
    assert stack.make("docker-reindex").returncode == 0
    stack.compose("up", "-d", "--wait")
    assert stack.health() == dict.fromkeys(SERVICES, "healthy")
