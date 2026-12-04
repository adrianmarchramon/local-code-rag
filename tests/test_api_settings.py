"""Phase 6, B1: the API settings are loopback-only by default and validated without I/O."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src import config
from src.api.settings import (
    DEFAULT_API_HOST,
    DEFAULT_API_PORT,
    LOOPBACK_HOST_NAMES,
    ApiSettings,
    load_api_settings,
    read_index_token,
)
from src.errors import ConfigurationError


def test_defaults_are_loopback_and_index_off() -> None:
    settings = load_api_settings({})

    assert settings == ApiSettings()
    assert (
        (settings.host, settings.port)
        == (DEFAULT_API_HOST, DEFAULT_API_PORT)
        == (
            "127.0.0.1",
            8000,
        )
    )
    assert settings.enable_index is False
    assert settings.allow_non_loopback is False
    assert settings.trusted_hosts == frozenset(LOOPBACK_HOST_NAMES)
    assert (settings.max_body_bytes, settings.queue_capacity) == (16 * 1024, 2)


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "::1", "localhost", " LOCALHOST "])
def test_loopback_hosts_are_accepted(host: str) -> None:
    assert load_api_settings({"API_HOST": host}).host == host.strip()


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "203.0.113.10", "api"])  # noqa: S104
def test_other_hosts_need_the_explicit_opt_in(host: str) -> None:
    with pytest.raises(ConfigurationError, match="API_ALLOW_NON_LOOPBACK=1"):
        load_api_settings({"API_HOST": host})

    allowed = load_api_settings({"API_HOST": host, "API_ALLOW_NON_LOOPBACK": "1"})
    assert allowed.host == host
    assert host.lower() in allowed.trusted_hosts


def test_the_refused_value_is_not_echoed() -> None:
    with pytest.raises(ConfigurationError) as caught:
        load_api_settings({"API_HOST": "192.0.2.77"})

    assert "192.0.2.77" not in str(caught.value)


@pytest.mark.parametrize("port", ["0", "65536", "-1", "80a", ""])
def test_a_bad_port_is_refused(port: str) -> None:
    with pytest.raises(ConfigurationError, match="API_PORT"):
        load_api_settings({"API_PORT": port})


@pytest.mark.parametrize("name", ["API_ENABLE_INDEX", "API_ALLOW_NON_LOOPBACK"])
@pytest.mark.parametrize("value", ["yes", "true", "2", "on"])
def test_flags_accept_only_one_or_zero(name: str, value: str) -> None:
    with pytest.raises(ConfigurationError, match=name):
        load_api_settings({name: value})


def test_index_is_enabled_only_by_one() -> None:
    assert load_api_settings({"API_ENABLE_INDEX": "1"}).enable_index is True
    assert load_api_settings({"API_ENABLE_INDEX": "0"}).enable_index is False


def test_trusted_hosts_outside_loopback_need_the_opt_in() -> None:
    assert "api" not in load_api_settings({"API_TRUSTED_HOSTS": "localhost"}).trusted_hosts
    with pytest.raises(ConfigurationError, match="API_TRUSTED_HOSTS"):
        load_api_settings({"API_TRUSTED_HOSTS": "api, localhost"})
    opted = load_api_settings({"API_TRUSTED_HOSTS": "API ", "API_ALLOW_NON_LOOPBACK": "1"})
    assert "api" in opted.trusted_hosts


def test_a_bad_api_variable_never_breaks_the_project_configuration() -> None:
    env = {"API_HOST": "0.0.0.0", "API_PORT": "nope", "API_ENABLE_INDEX": "maybe"}  # noqa: S104

    settings = config.load_settings(env)  # the CLIs and the evaluation load this one

    assert settings.ollama_base_url == config.DEFAULT_OLLAMA_BASE_URL


def _token(tmp_path: Path, text: str, mode: int) -> Path:
    path = tmp_path / "token"
    path.write_text(text, encoding="utf-8")
    os.chmod(path, mode)
    return path


def test_the_index_token_must_be_a_private_single_line(tmp_path: Path) -> None:
    assert read_index_token(_token(tmp_path, "s3cret\n", 0o600)) == "s3cret"
    with pytest.raises(ConfigurationError, match="0600"):
        read_index_token(_token(tmp_path, "s3cret\n", 0o644))
    with pytest.raises(ConfigurationError, match="one non-empty line"):
        read_index_token(_token(tmp_path, "  \n", 0o600))
    with pytest.raises(ConfigurationError, match="cannot be read"):
        read_index_token(tmp_path / "absent")


def test_a_token_symlink_is_refused(tmp_path: Path) -> None:
    target = _token(tmp_path, "s3cret\n", 0o600)
    link = tmp_path / "link"
    link.symlink_to(target)

    with pytest.raises(ConfigurationError, match="regular file"):
        read_index_token(link)
