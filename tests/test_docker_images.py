"""Phase 8, B3: the build context and every layer of the two images (marked ``docker``).

Run with ``make test-docker``. The images are built as ``lcr-test-api:local`` and
``lcr-test-ui:local``; the first build downloads the pinned base images and the locked
packages, later builds come from the cache. Nothing here starts a service or touches a
network: the containers below run with ``--network none``.

* The build context, measured with ``FROM scratch`` + ``COPY . /`` (no image download), keeps
  only the allow-list, on a synthetic tree with sentinels outside *and inside* the allowed
  directories; without ``.dockerignore`` the sentinels appear (the positive control).
* Every layer (``docker save``), not just the final file system: no ``eval/``, ``data/``,
  ``.env``, ``.git``, bytecode caches of the app or Swagger UI files; the code is root-owned
  and not writable by the app; the installed distributions are exactly the group's lock set
  (H2), with no ``ragas``, ``langchain*`` or ``openai``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from docker_support import (
    DOCKERFILE,
    ROOT,
    Entry,
    docker,
    expected_packages,
    image_layers,
    installed_distributions,
)

pytestmark = pytest.mark.docker
TAGS = {"api": "lcr-test-api:local", "ui": "lcr-test-ui:local"}
APP_DIRS = {"api": {"app/src", "app/config"}, "ui": {"app/ui", "app/.streamlit"}}
SENTINELS = (
    "src/a.py", "src/sub/b.py", "src/__pycache__/x.cpython-311.pyc", "src/sub/c.pyc",
    "src/.env.local", "ui/app.py", "ui/.env", "config/ingest.ignore", ".streamlit/config.toml",
    ".streamlit/secrets.toml", "pyproject.toml", "uv.lock", "eval/SENTINEL",
    "data/vector_store/SENTINEL", ".env", ".env.example", ".git/HEAD", ".venv/SENTINEL",
    "README.md", "docs/x.md", "tests/x.py", "project_context/x.md", "docker/Dockerfile",
    "Makefile",
)  # fmt: skip
ADMITTED = {
    "src/a.py", "src/sub/b.py", "ui/app.py", "config/ingest.ignore", ".streamlit/config.toml",
    "pyproject.toml", "uv.lock",
}  # fmt: skip
HARDENED_RUN = (
    "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges", "--tmpfs", "/tmp", "--tmpfs", "/home/app",  # noqa: S108  # the container's own tmpfs
)  # fmt: skip


def _context_files(context: Path, out: Path) -> set[str]:
    """What the builder receives from ``context``: ``FROM scratch``, ``COPY . /``, local output."""
    dockerfile = out.parent / f"{out.name}.Dockerfile"
    dockerfile.write_text("FROM scratch\nCOPY . /\n", encoding="utf-8")
    docker("buildx", "build", "--quiet", "--output", f"type=local,dest={out}",
           "-f", str(dockerfile), str(context))  # fmt: skip
    return {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def built() -> dict[str, str]:
    for target, tag in TAGS.items():
        docker("buildx", "build", "--quiet", "-f", str(DOCKERFILE), "--target", target,
               "-t", tag, "--load", str(ROOT))  # fmt: skip
    return TAGS


@pytest.fixture(scope="module")
def layers(
    built: dict[str, str], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, list[list[Entry]]]:
    workdir = tmp_path_factory.mktemp("save")
    return {name: image_layers(tag, workdir) for name, tag in built.items()}


def test_the_context_is_the_allow_list_with_sentinels_inside_and_outside(tmp_path: Path) -> None:
    context = tmp_path / "ctx"
    for relative in SENTINELS:
        (context / relative).parent.mkdir(parents=True, exist_ok=True)
        (context / relative).write_text("sentinel\n", encoding="utf-8")
    (context / ".dockerignore").write_bytes((ROOT / ".dockerignore").read_bytes())
    assert _context_files(context, tmp_path / "with") == ADMITTED
    (context / ".dockerignore").unlink()  # the positive control: everything arrives
    assert _context_files(context, tmp_path / "without") == set(SENTINELS)


def test_the_real_context_holds_only_the_allowed_entries(tmp_path: Path) -> None:
    files = _context_files(ROOT, tmp_path / "real")
    assert {f.split("/", 1)[0] for f in files} == {
        "src", "ui", "config", ".streamlit", "pyproject.toml", "uv.lock",
    }  # fmt: skip
    assert not [f for f in files if "__pycache__" in f or f.endswith((".pyc", ".pyo"))]
    assert not [f for f in files if Path(f).name.startswith(".env") or "secrets" in f]


def _forbidden(entry: Entry, image: str) -> bool:
    parts = entry.path.split("/")
    if parts[0] == "app" and len(parts) > 1:
        top = "/".join(parts[:2])
        if top not in APP_DIRS[image]:
            return True
        if "__pycache__" in parts or entry.path.endswith((".pyc", ".pyo")):
            return True
    if parts[0] == "data" and entry.path not in {"data", "data/index"}:
        return True
    if parts[0] == "eval" or ".git" in parts or ".venv" in parts:
        return True
    name = parts[-1]
    return name.startswith(".env") or name in {
        "secrets.toml",
        "swagger-ui-bundle.js",
        "swagger-ui.css",
    }


@pytest.mark.parametrize("image", ["api", "ui"])
def test_no_layer_holds_private_data_or_swagger_files(
    layers: dict[str, list[list[Entry]]], image: str
) -> None:
    found = [e.path for layer in layers[image] for e in layer if _forbidden(e, image)]
    assert found == []


@pytest.mark.parametrize("image", ["api", "ui"])
def test_the_code_is_root_owned_and_read_only_for_the_app(
    layers: dict[str, list[list[Entry]]], image: str
) -> None:
    code = [e for layer in layers[image] for e in layer if e.path.startswith("app/")]
    assert code
    assert {e.uid for e in code} == {0}
    assert [e.path for e in code if e.mode & 0o022] == []


@pytest.mark.parametrize("image", ["api", "ui"])
def test_installed_packages_are_exactly_the_group_lock_set(
    layers: dict[str, list[list[Entry]]], image: str
) -> None:
    installed = installed_distributions([e for layer in layers[image] for e in layer])
    assert installed == expected_packages(image)
    assert not {n for n in installed if n in {"ragas", "openai"} or n.startswith("langchain")}


@pytest.mark.parametrize("image", ["api", "ui"])
def test_the_image_config_has_no_runtime_settings_or_proxies(
    built: dict[str, str], image: str
) -> None:
    config = json.loads(
        docker("image", "inspect", "--format", "{{json .Config}}", built[image]).stdout
    )
    assert config["User"] == "10001:10001"
    names = {item.split("=", 1)[0] for item in config["Env"]}
    assert names == {
        "PATH", "LANG", "GPG_KEY", "PYTHON_VERSION", "PYTHON_SHA256",
        "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED", "ORT_DISABLE_TELEMETRY", "HOME",
    }  # fmt: skip


def test_the_api_image_imports_its_app_offline_read_only_and_unprivileged(
    built: dict[str, str],
) -> None:
    probe = "import src.api.main, src.indexing.build_index, src.ingestion.loader; print('ok')"
    out = docker("run", *HARDENED_RUN, built["api"], "python", "-c", probe).stdout
    assert out.strip() == "ok"


def test_the_ui_image_has_streamlit_and_the_launcher_but_not_src(built: dict[str, str]) -> None:
    probe = (
        "import importlib.util as u, sys; sys.path.insert(0, 'ui'); import launcher, streamlit; "
        "print(u.find_spec('src') is None, u.find_spec('chromadb') is None)"
    )
    out = docker("run", *HARDENED_RUN, built["ui"], "python", "-c", probe).stdout
    assert out.strip() == "True True"
