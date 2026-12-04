"""Phase 6, B8: the A7 filter prints aggregates only and fails closed (synthetic logs)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest

from scripts import net_audit

SENTINEL = "SENTINEL_net_8d2"
ANY = ".".join("0" * 4)  # the unspecified IPv4 address, as strace prints it


def v4(port: int, address: str) -> str:
    return f'{{sa_family=AF_INET, sin_port=htons({port}), sin_addr=inet_addr("{address}")}}'


def v6(port: int, address: str) -> str:
    return (
        f"{{sa_family=AF_INET6, sin6_port=htons({port}), sin6_flowinfo=htonl(0), "
        f'inet_pton(AF_INET6, "{address}", &sin6_addr), sin6_scope_id=0}}'
    )


NETLINK = (
    "{msg_name={sa_family=AF_NETLINK, nl_pid=0, nl_groups=00000000}, msg_namelen=12, "
    'msg_iov=[{iov_base=""..., iov_len=20}], msg_iovlen=1, msg_controllen=0, msg_flags=0}'
)
CLEAN = "".join(
    f"{line}\n"
    for line in (
        "4100  socket(AF_INET6, SOCK_STREAM|SOCK_CLOEXEC, IPPROTO_TCP) = 3",
        f"4100  bind(3, {v6(0, '::1')}, 28) = 0",
        "4100  socket(AF_INET, SOCK_STREAM|SOCK_CLOEXEC|SOCK_NONBLOCK, IPPROTO_TCP) = 7",
        f"4100  bind(7, {v4(8765, '127.0.0.1')}, 16) = 0",
        "4100  listen(7, 2048) = 0",
        f"4101  connect(9, {v4(11434, '127.0.0.1')}, 16) = -1 EINPROGRESS (in progress)",
        f"4101  connect(10, {v4(11434, '127.0.0.1')}, 16 <unfinished ...>",
        "4101  <... connect resumed>) = 0",
        '4101  sendto(9, ""..., 120, MSG_NOSIGNAL, NULL, 0) = 120',
        f'4101  sendto(9, "{SENTINEL}"..., 9, 0, NULL, 0) = 9',
        f"4102  accept4(7, {v4(51234, '127.0.0.1')}, [16], SOCK_CLOEXEC) = 11",
        f'4102  connect(4, {{sa_family=AF_UNIX, sun_path="/run/{SENTINEL}.sock"}}, 110) = 0',
        f"4102  sendmsg(5, {NETLINK}, 0) = 20",
        f"4102  connect(12, {v6(8765, '::1')}, 28) = 0",
        f"4102  getsockname(7, {v4(8765, '127.0.0.1')}, [16]) = 0",
        "4102  +++ exited with 0 +++",
    )
)


def _summary(text: str, tmp_path: Path) -> tuple[int, str]:
    log = tmp_path / "trace.log"
    log.write_text(text, encoding="utf-8")
    out = StringIO()
    code = net_audit.main(["strace", str(log)], stdout=out)
    return code, out.getvalue()


def test_a_loopback_only_log_is_ok_and_shows_aggregates_only(tmp_path: Path) -> None:
    code, out = _summary(CLEAN, tmp_path)

    assert code == 0
    assert SENTINEL not in out
    assert "127.0.0.1:11434 x2" in out
    assert "binds: 127.0.0.1:8765 x1" in out
    assert "urllib3 IPv6 probe (bind ::1 port 0): 1" in out
    assert "unix sockets: 1; netlink: 1" in out
    assert "[::1]:8765 x1" in out
    assert "51234" not in out  # an accepted client's ephemeral port is not a destination
    assert "inbound loopback peers (accept, getpeername...): 2" in out
    assert out.rstrip().endswith("RESULT: OK (loopback only)")


@pytest.mark.parametrize(
    ("extra", "where"),
    [
        (
            f"connect(9, {v4(443, '203.0.113.10')}, 16) = 0",
            "OTHER destinations: 203.0.113.10:443 x1",
        ),
        (f'sendto(3, ""..., 33, 0, {v4(53, "127.0.0.53")}, 16) = 33', "DNS attempts (port 53): 1"),
        (f"connect(3, {v6(80, '2001:db8::1')}, 28) = 0", "OTHER destinations: [2001:db8::1]:80 x1"),
        (f"connect(3, {v4(80, ANY)}, 16) = 0", "OTHER destinations: 0.0.0.0:80 x1"),
        (f"bind(7, {v4(8501, ANY)}, 16) = 0", "binds: 0.0.0.0:8501 x1"),
        ("socket(AF_PACKET, SOCK_RAW, 768) = 5", "unusual socket families: AF_PACKET x1"),
        (f"accept4(7, {v4(40000, '198.51.100.7')}, [16], 0) = 11", "198.51.100.7:40000 x1"),
        ("weird line the filter cannot read", "lines not understood: 1"),
        ("connect(5, {sa_family=AF_INET, garbled}, 16) = 0", "lines not understood: 1"),
    ],
)
def test_anything_else_is_a_finding(tmp_path: Path, extra: str, where: str) -> None:
    code, out = _summary(CLEAN + f"4200  {extra}\n", tmp_path)

    assert code == 1
    assert where in out
    assert "RESULT: FINDING" in out
    assert SENTINEL not in out


def test_ss_says_loopback_only_per_port() -> None:
    listing = (
        'LISTEN 0 2048 127.0.0.1:8000 0.0.0.0:* users:(("python",pid=1,fd=7))\n'
        'LISTEN 0 128 127.0.0.1:8501 0.0.0.0:* users:(("streamlit",pid=2,fd=6))\n'
        "LISTEN 0 4096 127.0.0.1:11434 0.0.0.0:*\n"
    )
    out = StringIO()

    code = net_audit.main(["ss", "8000", "8501"], stdin=StringIO(listing), stdout=out)

    assert code == 0
    assert "port 8000: 127.0.0.1 -> loopback only" in out.getvalue()
    assert "pid" not in out.getvalue()


@pytest.mark.parametrize("address", ["0.0.0.0:8501", "[::]:8501", "*:8501", "192.168.1.5:8501"])
def test_ss_flags_any_other_listener_or_a_missing_one(address: str) -> None:
    listing = f"LISTEN 0 2048 127.0.0.1:8000 0.0.0.0:*\nLISTEN 0 128 {address} 0.0.0.0:*\n"
    out = StringIO()

    assert net_audit.main(["ss", "8000", "8501"], stdin=StringIO(listing), stdout=out) == 1
    assert "NOT loopback only" in out.getvalue()
    assert net_audit.main(["ss", "9999"], stdin=StringIO(listing), stdout=StringIO()) == 1


def test_unfinished_resumed_and_signal_lines_are_understood(tmp_path: Path) -> None:
    text = (
        f"[pid  4300] connect(3, {v4(8765, '127.0.0.1')}, 16 <unfinished ...>\n"
        "[pid  4300] <... connect resumed>) = 0\n"
        "--- SIGINT {si_signo=SIGINT, si_code=SI_USER, si_pid=1} ---\n"
    )
    code, out = _summary(text, tmp_path)

    assert code == 0
    assert "127.0.0.1:8765 x1" in out
