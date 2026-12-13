"""Phase 6, B4: static rules for ui/ and the effective Streamlit configuration.

* ui/ never imports ``src``, never logs, never renders raw HTML (``unsafe_allow_html=True``,
  ``st.html``, ``components.html``), never shows an image (``st.image``), never reads an HTTP
  response's text, and every ``st.markdown`` call says ``unsafe_allow_html=False`` explicitly.
* The settings ``make ui`` runs with (``.streamlit/config.toml`` and its ``STREAMLIT_*``
  variables) are the hardened ones, read back through Streamlit's own configuration.
* Phase 8: ``make ui`` starts ``ui/launcher.py``, never ``streamlit run`` directly, and the
  websocket only accepts the loopback ``Host`` names (``server.allowedHosts``).
"""

from __future__ import annotations

import ast
import os
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UI = sorted((ROOT / "ui").glob("*.py"))
HARDENED = {
    "server.address": "127.0.0.1",
    "server.port": 8501,
    "server.headless": True,
    "server.showEmailPrompt": False,
    "server.fileWatcherType": "none",
    "server.runOnSave": False,
    "server.enableStaticServing": False,
    "browser.gatherUsageStats": False,
    "browser.serverAddress": "127.0.0.1",
    "client.toolbarMode": "minimal",
    "client.showErrorDetails": "type",
    "server.allowedHosts": ["127.0.0.1", "localhost"],  # Phase 8: DNS rebinding
}


def _calls(tree: ast.AST) -> list[ast.Call]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)]


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Name):
        return node.id
    return "?"


def test_there_is_ui_code_to_check() -> None:
    assert {p.name for p in UI} == {"api_client.py", "app.py", "chat_render.py", "launcher.py"}


@pytest.mark.parametrize("path", UI, ids=lambda p: p.name)
def test_ui_never_imports_src_or_logging(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert not imported & {"src", "logging"}


@pytest.mark.parametrize("path", UI, ids=lambda p: p.name)
def test_ui_never_renders_html_images_or_unescaped_markdown(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for call in _calls(tree):
        name = _dotted(call.func)
        assert not name.endswith((".html", ".image")), name
        assert "components" not in name
        unsafe = [k for k in call.keywords if k.arg == "unsafe_allow_html"]
        for keyword in unsafe:
            assert isinstance(keyword.value, ast.Constant)
            assert keyword.value.value is False
        if name.endswith(".markdown"):
            assert unsafe, f"{path.name}: {name} without unsafe_allow_html=False"


@pytest.mark.parametrize("path", UI, ids=lambda p: p.name)
def test_ui_never_reads_a_response_text(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"text", "content"}:
            assert not (
                isinstance(node.value, ast.Name) and node.value.id in {"r", "resp", "response"}
            )


def _makefile() -> str:
    return (ROOT / "Makefile").read_text(encoding="utf-8")


def _make_ui_env() -> dict[str, str]:
    """``UI_ENV`` as the shell sees it (a quoted value may hold spaces)."""
    block = _makefile().split("UI_ENV := ", 1)[1].split("\n.PHONY", 1)[0].replace("\\\n", " ")
    words = shlex.split(block)
    assert all(w.startswith("STREAMLIT_") and "=" in w for w in words), words
    return dict(word.split("=", 1) for word in words)


def _effective(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env: dict[str, str], cwd: Path = ROOT
) -> dict[str, object]:
    """The options ``streamlit config show`` reports, run in this process through Streamlit's own
    CLI (click), which is what applies ``STREAMLIT_*`` variables, as under ``streamlit run``."""
    import tomllib

    from click.testing import CliRunner
    from streamlit import config
    from streamlit.web import cli

    monkeypatch.setenv("HOME", str(tmp_path))  # no user-level ~/.streamlit/config.toml
    monkeypatch.chdir(cwd)  # ROOT: the project file, as `make ui` runs from the repository root
    for name in [n for n in os.environ if n.startswith("STREAMLIT_")]:
        monkeypatch.delenv(name)
    config.get_config_options(force_reparse=True)
    try:
        shown = CliRunner().invoke(cli.main, ["config", "show"], env=env, catch_exceptions=False)
    finally:
        monkeypatch.undo()
        config.get_config_options(force_reparse=True)
    assert shown.exit_code == 0
    found: dict[str, object] = {}
    section = ""
    lines = iter(shown.output.splitlines())
    for line in lines:
        if re.fullmatch(r"\[[\w.]+\]", line.strip()):
            section = line.strip()[1:-1]
        elif re.match(r"^\w+ = ", line):  # a set option is printed uncommented
            key, _, value = line.partition(" = ")
            while value.strip().startswith("[") and not value.strip().endswith("]"):
                value += next(lines)  # a list is printed one item per line
            found[f"{section}.{key}"] = tomllib.loads(f"v = {value}")["v"]
    return {key: found.get(key) for key in HARDENED}


def test_the_versioned_config_file_is_hardened(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert _effective(monkeypatch, tmp_path, {}) == HARDENED


def test_make_ui_variables_harden_it_on_their_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = _make_ui_env()
    assert env["STREAMLIT_SERVER_ADDRESS"] == "127.0.0.1"
    assert env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"
    elsewhere = tmp_path / "elsewhere"  # a working directory without .streamlit/config.toml
    elsewhere.mkdir()
    assert _effective(monkeypatch, tmp_path, env, cwd=elsewhere) == HARDENED


def test_without_either_streamlit_is_not_hardened(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The control: neither the file nor the variables, and the defaults come back."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    found = _effective(monkeypatch, tmp_path, {}, cwd=elsewhere)
    assert found["server.address"] is None
    assert found["browser.gatherUsageStats"] is None  # default (true), printed commented


def test_make_ui_runs_the_launcher_not_streamlit_directly() -> None:
    recipe = _makefile().split("\nui: ", 1)[1].split("\n\n", 1)[0]
    assert "python ui/launcher.py $(UI_FLAGS)" in recipe
    assert "streamlit run" not in recipe
