"""Phase 4, Step 3: the audit's trace classifier and its refusals (hermetic; no sandbox run)."""

from __future__ import annotations

import shutil
from io import StringIO
from pathlib import Path

import pytest

from scripts import audit_reranker as ar

TRACE = """\
4242  socket(AF_UNIX, SOCK_STREAM|SOCK_CLOEXEC|SOCK_NONBLOCK, 0) = 3
4242  connect(3, {sa_family=AF_UNIX, sun_path="/var/run/nscd/socket"}, 110) = -1 ENOENT
4243  socket(AF_INET, SOCK_DGRAM|SOCK_CLOEXEC|SOCK_NONBLOCK, IPPROTO_IP) = 8
4243  connect(8, {sa_family=AF_INET, sin_port=htons(53), sin_addr=inet_addr("127.0.0.53")}, 16) = 0
4243  sendto(8, "\\x12\\x34", 2, MSG_NOSIGNAL, NULL, 0) = 2
4244  socket(AF_NETLINK, SOCK_RAW, NETLINK_ROUTE) = 9
4244  socket(AF_INET6, SOCK_DGRAM, IPPROTO_IP) = 10
not a syscall line
"""


def test_the_classifier_finds_inet_calls_unix_paths_and_other_families() -> None:
    trace = ar.parse_trace(TRACE)

    assert trace.calls == {"socket": 4, "connect": 2, "sendto": 1}
    assert trace.inet == ["socket(AF_INET)", "connect(AF_INET)", "socket(AF_INET6)"]
    assert trace.unix_paths == {"/var/run/nscd/socket": 1}
    assert trace.forbidden_unix == ["/var/run/nscd/socket"]
    assert trace.other_families == {"AF_NETLINK": 1}


def test_an_empty_trace_is_clean() -> None:
    trace = ar.parse_trace("")

    assert sum(trace.calls.values()) == 0
    assert trace.inet == []
    assert trace.forbidden_unix == []


def test_telemetry_files_are_looked_up_in_the_temporary_cache(tmp_path: Path) -> None:
    directory = tmp_path / ".cache" / ar.TELEMETRY_DIR
    directory.mkdir(parents=True)
    (directory / "deviceid").write_text("x", encoding="utf-8")

    assert ar.telemetry_files(tmp_path) == ["deviceid"]


def test_the_audit_fails_instead_of_skipping_without_its_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    out = StringIO()

    assert ar.audit(35.0, out) == 1
    assert "never skips" in out.getvalue()


def test_a_short_hold_is_refused() -> None:
    out = StringIO()

    assert ar.main(["--hold", "5"], stdout=out) == 2
    assert ">= 30" in out.getvalue()
