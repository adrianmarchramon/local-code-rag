"""Phase 8, B4-B5: static rules for ``compose.yaml``, its overrides, ``docker/prepare.sh`` and
the Docker targets (in ``make check``: no Docker, no network).

What they hold: only the UI is published, on 127.0.0.1 literally; Ollama and the API live on an
``internal`` network; every image is pinned and never pulled or built by ``up``; each service
receives a closed list of environment variables; the repository is mounted read-only and only
from ``.env``; the route out exists only in the provisioning override, which never mounts the
repository; nothing removes volumes; the host needs no uv, Python or Ollama.
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from compose_support import (
    BUILD_OVERRIDE,
    COMPOSE,
    PREPARE_SCRIPT,
    PROVISION_OVERRIDE,
    ROOT,
    ComposeFile,
    load,
)

OLLAMA_IMAGE = (
    "ollama/ollama:0.34.0@sha256:684d8674b4315fa18f4f0e973a118ec2652ed96f67563277839985175858e0ba"
)
REPO_SOURCE = re.compile(r"\$\{LCR_REPO_PATH:\?[^}]+\}")
API_ENV = {
    "OLLAMA_BASE_URL": "http://ollama:11434",
    "LOCAL_ALLOWED_HOSTS": "ollama",
    "API_HOST": "0.0.0.0",  # noqa: S104  # inside the internal network only; never published
    "API_ALLOW_NON_LOOPBACK": "1",
    "API_TRUSTED_HOSTS": "api",
    "REPO_PATH": "/repo",
    "VECTOR_STORE_DIR": "/data/index",
    "HOME": "/home/app",
}
UI_OWN_ENV = {"API_URL": "http://api:8000", "API_ALLOW_NON_LOOPBACK": "1", "HOME": "/home/app"}
PROXY_NAMES = ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY")
NO_PROXY = {name: "" for upper in PROXY_NAMES for name in (upper, upper.lower())}
DESTRUCTIVE = re.compile(r"down\s+[^\n]*-v\b|--volumes\b|\bprune\b|\brmi\b|volume\s+rm\b")


@pytest.fixture(scope="module")
def compose() -> ComposeFile:
    return load(COMPOSE)


def _makefile() -> str:
    return (ROOT / "Makefile").read_text(encoding="utf-8")


def _make_ui_env() -> dict[str, str]:
    block = _makefile().split("UI_ENV := ", 1)[1].split("\n.PHONY", 1)[0].replace("\\\n", " ")
    return dict(word.split("=", 1) for word in shlex.split(block))


def test_the_project_is_named_and_has_the_three_services(compose: ComposeFile) -> None:
    assert compose.name == "local-code-rag"
    assert set(compose.services) == {"ollama", "api", "ui"}
    assert compose.keys == {"name", "x-hardened", "x-no-proxy", "services", "networks", "volumes"}


def test_only_the_ui_is_published_and_only_on_loopback(compose: ComposeFile) -> None:
    published = {name: s.ports for name, s in compose.services.items() if s.ports}
    assert published == {"ui": ("127.0.0.1:8501:8501",)}
    assert all("expose" not in s.keys for s in compose.services.values())


def test_ollama_and_the_api_live_only_on_the_internal_network(compose: ComposeFile) -> None:
    assert compose.networks == {"internal": {"internal": True}, "front": {}}
    assert {n: s.networks for n, s in compose.services.items()} == {
        "ollama": ("internal",),
        "api": ("internal",),
        "ui": ("internal", "front"),
    }
    assert all("network_mode" not in s.keys for s in compose.services.values())


def test_images_are_pinned_and_up_never_pulls_or_builds(compose: ComposeFile) -> None:
    services = compose.services
    assert services["ollama"].image == OLLAMA_IMAGE
    assert services["api"].image == "local-code-rag-api:local"
    assert services["ui"].image == "local-code-rag-ui:local"
    assert {s.pull_policy for s in services.values()} == {"never"}
    assert all(not s.build for s in services.values())
    assert OLLAMA_IMAGE in PREPARE_SCRIPT.read_text(encoding="utf-8")


def test_each_service_gets_exactly_its_closed_list_of_variables(compose: ComposeFile) -> None:
    services = compose.services
    assert services["ollama"].environment == {"OLLAMA_NO_CLOUD": "1"}
    assert services["api"].environment == {**NO_PROXY, **API_ENV}  # empty: never injected (H27)
    ui = services["ui"].environment
    streamlit = {k: v for k, v in ui.items() if k.startswith("STREAMLIT_")}
    assert {k: v for k, v in ui.items() if k not in streamlit} == {**NO_PROXY, **UI_OWN_ENV}
    expected = {**_make_ui_env(), "STREAMLIT_SERVER_ADDRESS": "0.0.0.0"}  # noqa: S104
    assert streamlit == expected  # make ui and the container cannot drift apart
    assert all("env_file" not in s.keys for s in services.values())
    assert "OLLAMA_DEBUG" not in compose.text


def test_the_only_interpolation_is_the_repository_path(compose: ComposeFile) -> None:
    assert re.findall(r"\$\{[^}]*\}", compose.text) == REPO_SOURCE.findall(compose.text)
    assert len(REPO_SOURCE.findall(compose.text)) == 1
    for override in (BUILD_OVERRIDE, PROVISION_OVERRIDE):
        assert "${" not in override.read_text(encoding="utf-8"), override.name


def test_mounts_repo_read_only_from_env_and_never_the_verified_index(
    compose: ComposeFile,
) -> None:
    mounts = {n: s.mounts for n, s in compose.services.items()}
    repo, index = mounts["api"]
    assert (repo.type, repo.target, repo.read_only, repo.create_host_path) == (
        "bind", "/repo", True, False,
    )  # fmt: skip
    assert REPO_SOURCE.fullmatch(repo.source)
    assert (index.type, index.source, index.target) == ("volume", "index", "/data/index")
    assert [(m.type, m.source, m.target) for m in mounts["ollama"]] == [
        ("volume", "models", "/root/.ollama")
    ]
    assert mounts["ui"] == ()
    assert compose.volumes == {"models", "index"}
    code = "\n".join(
        line for line in compose.text.splitlines() if not line.lstrip().startswith("#")
    )
    for forbidden in ("data/vector_store", "eval/", "docs-ui", ".git"):
        assert forbidden not in code, forbidden


def test_every_service_is_hardened(compose: ComposeFile) -> None:
    for service in compose.services.values():
        assert service.cap_drop == ("ALL",), service.name
        assert service.security_opt == ("no-new-privileges:true",), service.name
        assert service.restart == "on-failure:3", service.name  # a crash loop stays visible
        assert "privileged" not in service.keys, service.name
        assert "user" not in service.keys, service.name  # the images' USER 10001 stays
    for name in ("api", "ui"):
        service = compose.services[name]
        assert service.read_only, name
        tmpfs = ("/tmp", "/home/app:uid=10001,gid=10001,mode=0700")  # noqa: S108  # in-container
        assert service.tmpfs == tmpfs, name


def test_health_checks_read_the_body_and_gate_the_start_order(compose: ComposeFile) -> None:
    services = compose.services
    pinned = ("CMD", "env", "OLLAMA_HOST=127.0.0.1:11434", "ollama", "list")
    assert services["ollama"].healthcheck == pinned  # never proxied (Docker-injected proxies)
    api = " ".join(services["api"].healthcheck)
    ui = " ".join(services["ui"].healthcheck)
    for needed in (
        "ProxyHandler({})",
        "127.0.0.1:8000/health",
        "b.get('status') == 'ok'",
        "b.get('index_current') is True",
    ):
        assert needed in api, needed
    for needed in ("ProxyHandler({})", "127.0.0.1:8501/_stcore/health"):
        assert needed in ui, needed
    assert services["api"].depends_on == {"ollama": "service_healthy"}
    assert services["ui"].depends_on == {"api": "service_healthy"}


def test_the_gpu_block_is_commented_and_says_not_tested(compose: ComposeFile) -> None:
    assert "GPU (NVIDIA): not tested" in compose.text
    assert "# deploy:" in compose.text
    assert all("deploy" not in s.keys for s in compose.services.values())


def test_the_build_override_only_says_how_to_build() -> None:
    build = load(BUILD_OVERRIDE)
    assert build.keys == {"services"}
    for target in ("api", "ui"):
        service = build.services[target]
        assert service.keys == {"build"}
        assert service.build == {
            "context": ".",
            "dockerfile": "docker/Dockerfile",
            "target": target,
        }


def test_the_provisioning_override_opens_egress_for_ollama_only_and_never_mounts_the_repo() -> None:
    provision = load(PROVISION_OVERRIDE)
    assert set(provision.services) == {"ollama"}
    ollama = provision.services["ollama"]
    assert ollama.networks == ("internal", "egress")
    assert [(m.type, m.source, m.target, m.read_only) for m in ollama.mounts] == [
        ("bind", "./ollama/Modelfile", "/provision/Modelfile", True)
    ]
    assert provision.networks == {"egress": {}}  # a normal bridge: the only route out
    assert "LCR_REPO_PATH" not in provision.text


def test_nothing_removes_volumes_or_images() -> None:
    sources = {
        "Makefile": _makefile(),
        "prepare.sh": PREPARE_SCRIPT.read_text(encoding="utf-8"),
        "compose.yaml": COMPOSE.read_text(encoding="utf-8"),
    }
    for name, text in sources.items():
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        assert not DESTRUCTIVE.search(code), name


def test_the_preparation_needs_no_uv_python_or_ollama_on_the_host() -> None:
    lines = [
        line.strip()
        for line in PREPARE_SCRIPT.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for line in (line for line in lines if not line.startswith("say ")):  # messages
        assert not re.search(r"(^|[;&|(]\s*)uv\b", line), line
        if re.search(r"\bpython\b", line):
            assert re.search(r"run --rm --no-deps api python -m src\.", line), line
        assert "exec -T ollama ollama" not in line, line  # always through $OLLAMA_EXEC


def test_the_ollama_cli_is_always_pinned_to_loopback() -> None:
    script = PREPARE_SCRIPT.read_text(encoding="utf-8")
    assert 'OLLAMA_EXEC="exec -T -e OLLAMA_HOST=127.0.0.1:11434 ollama ollama"' in script
    assert 'o_cli() { c_run $OLLAMA_EXEC "$@"; }' in script
    assert 'OLLAMA_CLI="$cli $OLLAMA_EXEC"' in script
    code = [line for line in script.splitlines() if not line.lstrip().startswith("#")]
    assert not [line for line in code if re.search(r"\bollama (show|list|pull|create)\b", line)]


def test_the_preparation_removes_the_route_out_before_it_mounts_the_repository() -> None:
    script = PREPARE_SCRIPT.read_text(encoding="utf-8")
    prepare = script.split("    prepare)\n", 1)[1].split(";;", 1)[0]
    steps = [s.strip() for s in prepare.splitlines() if s.strip()]
    assert steps.index("provision_models") < steps.index("index_repository")
    provision = script.split("provision_models() {", 1)[1].split("\n}\n", 1)[0]
    assert provision.rstrip().endswith("assert_no_egress")
    assert 'docker network rm "$egress"' in provision
    assert "up -d --wait --no-deps ollama" in provision
    index = script.split("index_repository() {", 1)[1].split("\n}\n", 1)[0]
    first = next(s.strip() for s in index.splitlines() if s.strip())
    assert first == "assert_no_egress"
    assert "--fail-on-unreadable" in index
    check = script.split("assert_no_egress() {", 1)[1].split("\n}\n", 1)[0]
    assert 'docker network inspect "$egress"' in check  # the provisioning network is gone
    assert "for service in ollama api; do" in check  # and nothing that reads the repo has a route
    assert "com.docker.compose.service=$service" in check


def test_the_docker_targets_exist_and_the_network_header_names_them() -> None:
    makefile = _makefile()
    for target in (
        "docker-prepare",
        "docker-reindex",
        "docker-digests",
        "docker-down",
        "test-docker",
    ):
        assert re.search(rf"^{target}: ##", makefile, flags=re.MULTILINE), target
    header = makefile.split("\n\n", 1)[0]
    for target in ("install", "pull-models", "provision-reranker", "provision-docs-ui",
                   "docker-prepare", "test-docker"):  # fmt: skip
        assert re.search(rf"#\s+{target}\s", header), target
    running = " ".join(line.lstrip("# ") for line in header.splitlines())  # B8, 22.3
    assert "every build also contacts the image registries" in running
    assert "one positive control per run" in running
    assert "on its first run" not in running
    help_line = re.search(r"^docker-prepare: ## (.*)$", makefile, flags=re.MULTILINE)
    assert help_line is not None
    assert "every build contacts the image registries" in help_line.group(1)
    assert re.search(r"^COMPOSE_PROJECT \?= local-code-rag$", makefile, flags=re.MULTILINE)
    assert re.search(r"^DOCKER_ENV_FILE \?= \.env$", makefile, flags=re.MULTILINE)


def test_the_env_file_is_ignored_by_git_and_by_docker() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in gitignore
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "**/.env*" in dockerignore
    assert not [line for line in dockerignore if line.startswith("!") and ".env" in line]


# --- H28: this project's own directory is never mounted as the repository --------------------
REFUSED = "git-ignored data would be mounted into the containers"


def _reindex_in_a_copy(tmp_path: Path, repo: Path) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run a copy of the script, in a fake project under tmp_path, with a fake ``docker``."""
    project = tmp_path / "proj"
    (project / "docker").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PREPARE_SCRIPT, project / "docker" / "prepare.sh")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    called = tmp_path / "docker-called"
    called.unlink(missing_ok=True)
    fake = fake_bin / "docker"
    fake.write_text(f"#!/bin/sh\necho called >> '{called}'\nexit 97\n", encoding="utf-8")
    fake.chmod(0o755)
    env_file = tmp_path / "test.env"
    env_file.unlink(missing_ok=True)
    env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "REPO": str(repo),
        "DOCKER_ENV_FILE": str(env_file),
        "COMPOSE_PROJECT": "lcr-static",
        "MAKE": "false",
    }
    script = project / "docker" / "prepare.sh"
    done = subprocess.run(  # noqa: S603  # a copy of the project's own script, fixed arguments
        ["/bin/sh", str(script), "reindex"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return done, called


@pytest.mark.parametrize("where", ["the project", "inside it", "its parent", "the root"])
def test_the_preparation_refuses_this_projects_own_directory(tmp_path: Path, where: str) -> None:
    project = tmp_path / "proj"
    (project / "src").mkdir(parents=True)
    repo = {
        "the project": project,
        "inside it": project / "src",
        "its parent": tmp_path,
        "the root": Path("/"),
    }[where]
    done, called = _reindex_in_a_copy(tmp_path, repo)
    assert done.returncode == 1, done.stderr
    assert REFUSED in done.stderr
    assert not (tmp_path / "test.env").exists()  # refused before .env is written
    assert not called.exists()  # and before any Docker call


@pytest.mark.parametrize("name", ["proj-other", "with space"])
def test_any_other_directory_is_accepted_and_written_to_env(tmp_path: Path, name: str) -> None:
    repo = tmp_path / name  # "proj-other" shares the project's name as a prefix
    repo.mkdir()
    done, called = _reindex_in_a_copy(tmp_path, repo)
    assert REFUSED not in done.stderr
    assert (tmp_path / "test.env").read_text(encoding="utf-8") == (
        "# Written by make docker-prepare: the repository docker compose mounts, read-only.\n"
        f"LCR_REPO_PATH='{repo.resolve()}'\n"
    )
    assert called.exists()  # it went on to Docker (the fake one, which fails)


def test_step_5_says_restarting_only_after_a_route_out_was_opened() -> None:
    lines = [line.strip() for line in PREPARE_SCRIPT.read_text(encoding="utf-8").splitlines()]
    restarting = lines.index('say "step 5: restarting Ollama without a route out"')
    assert lines[restarting - 1] == 'if [ -n "$missing" ]; then'
    assert lines[restarting + 1 : restarting + 3] == [
        "else",
        'say "step 5: Ollama keeps running without a route out"',
    ]
