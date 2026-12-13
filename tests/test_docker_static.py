"""Phase 8, B3: static rules for ``docker/Dockerfile`` and ``.dockerignore`` (no Docker needed).

The images are reproducible and carry nothing private: every base pinned by digest, no
``# syntax=`` frontend download, one dependency group per image with uv's exact lock, an
allow-listed build context, root-owned code, a numeric non-root user and exec-form commands.
``tests/test_docker_images.py`` (marked ``docker``) checks the same things on real images.
"""

from __future__ import annotations

import json
import re

import pytest
from docker_support import (
    DOCKERFILE,
    Stage,
    dockerfile_stages,
    dockerignore_patterns,
    lineage,
    stage,
)

PINNED = re.compile(r"[a-z0-9./_-]+(:[\w.-]+)?@sha256:[0-9a-f]{64}")
PYTHON_BASE = (
    "python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34"
)
ALLOWED_SOURCES = {"pyproject.toml", "uv.lock", "./", "src/", "config/", "ui/", ".streamlit/"}
ALLOW_LIST = [
    "*",
    "!src/",
    "!ui/",
    "!config/",
    "!.streamlit/",
    "!pyproject.toml",
    "!uv.lock",
    "**/__pycache__",
    "**/*.py[cod]",
    "**/.env*",
    ".streamlit/secrets.toml",
]


@pytest.fixture(scope="module")
def text() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def stages(text: str) -> list[Stage]:
    return dockerfile_stages(text)


def _all(stages: list[Stage], keyword: str) -> list[tuple[str | None, str]]:
    return [(s.name, i.args) for s in stages for i in s.instructions if i.keyword == keyword]


def test_no_syntax_directive_so_no_frontend_image_is_fetched(text: str) -> None:
    assert not re.search(r"^\s*#\s*syntax\s*=", text, flags=re.IGNORECASE | re.MULTILINE)


def test_every_image_is_pinned_by_digest_and_never_latest(stages: list[Stage]) -> None:
    names = {s.name for s in stages}
    images = [s.base for s in stages if s.base not in names]
    assert images, "no base image"
    for image in images:
        assert PINNED.fullmatch(image), image
        assert ":latest" not in image


def test_build_stages_and_final_images_share_the_same_python_base(stages: list[Stage]) -> None:
    for name in ("venv-api", "venv-ui", "code-api", "code-ui", "api", "ui"):
        assert lineage(stages, name)[-2:] == ["base", PYTHON_BASE], name


def test_only_allow_listed_paths_are_copied_and_never_the_whole_context(
    stages: list[Stage],
) -> None:
    assert _all(stages, "ADD") == []
    for name, args in _all(stages, "COPY"):
        words = [w for w in args.split() if not w.startswith("--")]
        if "--from=" in args:
            continue
        sources = words[:-1]
        assert sources, (name, args)
        assert set(sources) <= ALLOWED_SOURCES - {"./"}, (name, args)


def test_each_image_installs_exactly_its_own_group_from_the_lock(stages: list[Stage]) -> None:
    runs = {name: args for name, args in _all(stages, "RUN") if name in {"venv-api", "venv-ui"}}
    assert (
        "uv sync --frozen --no-default-groups --group api --no-install-project" in runs["venv-api"]
    )
    assert "uv sync --frozen --only-group ui --no-install-project" in runs["venv-ui"]
    for args in runs.values():
        assert args.split("&&")[0].split()[-2:] == ["umask", "022"], args
    env = " ".join(args for name, args in _all(stages, "ENV") if name == "venv")
    for setting in ("UV_PYTHON_DOWNLOADS=never", "UV_LINK_MODE=copy", "UV_COMPILE_BYTECODE=1"):
        assert setting in env


def test_final_images_take_only_the_venv_and_the_code(stages: list[Stage]) -> None:
    for final, venv, code in (("api", "venv-api", "code-api"), ("ui", "venv-ui", "code-ui")):
        copies = [i.args for i in stage(stages, final).instructions if i.keyword == "COPY"]
        assert copies == [f"--from={venv} /opt/venv /opt/venv", f"--from={code} /app /app"]


def test_the_code_is_root_owned_and_not_writable_by_the_app(stages: list[Stage]) -> None:
    for name in ("code-api", "code-ui"):
        instructions = stage(stages, name).instructions
        assert all("--chown" not in i.args for i in instructions if i.keyword == "COPY")
        assert instructions[-1].keyword == "RUN"
        assert instructions[-1].args == "chmod -R u=rwX,go=rX /app"


@pytest.mark.parametrize(
    ("name", "command"),
    [("api", ["python", "-m", "src.api"]), ("ui", ["python", "ui/launcher.py"])],
)
def test_final_images_run_as_a_numeric_user_in_exec_form(
    stages: list[Stage], name: str, command: list[str]
) -> None:
    instructions = stage(stages, name).instructions
    users = [i.args for i in instructions if i.keyword == "USER"]
    assert users == ["10001:10001"]
    commands = [i for i in instructions if i.keyword in {"CMD", "ENTRYPOINT"}]
    assert [c.keyword for c in commands] == ["CMD"]
    assert json.loads(commands[0].args) == command  # exec form, the hardened launchers


def test_the_base_sets_home_and_turns_onnxruntime_telemetry_off(stages: list[Stage]) -> None:
    env = " ".join(i.args for i in stage(stages, "base").instructions if i.keyword == "ENV")
    assert "ORT_DISABLE_TELEMETRY=1" in env
    assert "HOME=/home/app" in env
    assert "PYTHONDONTWRITEBYTECODE=1" in env


def test_no_private_data_or_swagger_files_are_mentioned(text: str) -> None:
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    for forbidden in ("eval/", "data/vector_store", "docs-ui", "provision", ".env", ".git"):
        assert forbidden not in code, forbidden


def test_dockerignore_is_the_allow_list() -> None:
    assert dockerignore_patterns() == ALLOW_LIST
