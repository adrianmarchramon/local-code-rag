"""Phase 8, B2: ``ui/launcher.py`` answers Streamlit's IP lookups before Streamlit starts.

Streamlit 1.67 checks a websocket's foreign ``Origin`` against its own internal and external
IP, which it looks up with a UDP ``connect`` and HTTP(S) requests to an IP echo service, and
caches only when the lookup succeeds (docs/decisions.md, 20.18). The positive control runs that
check without the launcher inside a nested :class:`NetworkGuard`: the guard blocks and records
the attempts, so nothing leaves the machine, and the suite's own guard sees nothing. The proxy
variables are removed first: with a loopback proxy, the HTTP lookup would look local.
"""

from __future__ import annotations

import os
from pathlib import Path

import launcher
import pytest
from streamlit import config, net_util
from streamlit.web.server import server_util
from streamlit.web.server.starlette import starlette_websocket

from src.network_guard import NetworkGuard

ROOT = Path(__file__).resolve().parents[1]
FOREIGN_ORIGIN = "http://rebind.example:8501"


@pytest.fixture
def cold_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Streamlit's caches as a fresh process has them, and no proxy variable at all.
    monkeypatch restores the caches afterwards, whatever the launcher set."""
    for name in launcher.CACHE_ATTRIBUTES:
        monkeypatch.setattr(net_util, name, None)
    for name in [n for n in os.environ if n.lower().endswith("_proxy")]:
        monkeypatch.delenv(name)


def _destinations(guard: NetworkGuard) -> set[str]:
    return {violation.destination.rsplit(":", 1)[0] for violation in guard.violations}


def test_streamlit_still_has_both_ip_caches() -> None:
    for name in launcher.CACHE_ATTRIBUTES:
        assert hasattr(net_util, name), name


@pytest.mark.usefixtures("cold_caches")
def test_without_the_launcher_a_foreign_origin_makes_streamlit_reach_out() -> None:
    """The positive control: the attempts happen, and the nested guard blocks them."""
    with NetworkGuard() as guard:
        assert server_util.is_url_from_allowed_origins(FOREIGN_ORIGIN) is False
    assert guard.violations, "the control must see Streamlit try to reach the network"
    assert len(_destinations(guard)) >= 2  # the UDP connect and the IP echo service


@pytest.mark.usefixtures("cold_caches")
def test_with_the_launcher_a_foreign_origin_reaches_nothing() -> None:
    launcher.preseed_ip_caches()
    with NetworkGuard() as guard:
        assert server_util.is_url_from_allowed_origins(FOREIGN_ORIGIN) is False
        assert net_util.get_internal_ip() == launcher.LOOPBACK
        assert net_util.get_external_ip() == launcher.LOOPBACK
    assert guard.violations == ()


@pytest.mark.usefixtures("cold_caches")
def test_the_preset_value_allows_no_new_origin() -> None:
    launcher.preseed_ip_caches()
    with NetworkGuard() as guard:
        assert server_util.is_url_from_allowed_origins("http://127.0.0.1:8501") is True
        assert server_util.is_url_from_allowed_origins("http://10.0.0.5:8501") is False
    assert guard.violations == ()


@pytest.mark.usefixtures("cold_caches")
def test_missing_caches_fail_closed_without_starting_streamlit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delattr(net_util, "_external_ip")

    def never(**_: object) -> None:
        raise AssertionError("Streamlit must not start")

    monkeypatch.setattr(launcher, "_streamlit_cli", lambda: never)
    assert launcher.main(["--server.port", "8502"]) == launcher.EXIT_UNSUPPORTED
    assert capsys.readouterr().err == launcher.UNSUPPORTED_MESSAGE
    assert net_util._internal_ip is None  # nothing set when one cache is missing


@pytest.mark.usefixtures("cold_caches")
def test_main_sets_the_caches_before_handing_over_to_streamlit_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], str, tuple[object, ...]]] = []

    def fake_cli(*, args: list[str], prog_name: str) -> None:
        caches = tuple(getattr(net_util, name) for name in launcher.CACHE_ATTRIBUTES)
        calls.append((args, prog_name, caches))

    monkeypatch.setattr(launcher, "_streamlit_cli", lambda: fake_cli)
    assert launcher.main(["--server.port", "8502"]) == 0
    app = str(ROOT / "ui" / "app.py")
    assert calls == [(["run", app, "--server.port", "8502"], "streamlit", ("127.0.0.1",) * 2)]


def test_only_loopback_host_names_may_open_the_websocket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``server.allowedHosts`` from the project's config file (DNS rebinding, F8-G4)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(ROOT)
    for name in [n for n in os.environ if n.startswith("STREAMLIT_")]:
        monkeypatch.delenv(name)
    config.get_config_options(force_reparse=True)
    try:
        allowed = {
            host: starlette_websocket.is_host_allowed(host)
            for host in ("127.0.0.1:8501", "localhost:8501", "rebind.example:8501", None)
        }
    finally:
        monkeypatch.undo()
        config.get_config_options(force_reparse=True)
    assert allowed == {
        "127.0.0.1:8501": True,
        "localhost:8501": True,
        "rebind.example:8501": False,
        None: False,
    }
