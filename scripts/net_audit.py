"""Aggregate-only network audit for the owner's A7 (Phase 6): ``strace`` and ``ss``, summarized.

``python -m scripts.net_audit strace <log>`` reads a ``strace -f -s 0 -e trace=network -o <log>``
file and prints **only categories, addresses, ports and counts**, never a line, a buffer or a
socket path:

* loopback destinations by address and port (``127.0.0.0/8``, ``::1``): what was connected or
  sent to;
* inbound peers (``accept``, ``getpeername``, ``recvfrom``...): a count when loopback, a finding
  otherwise (the client's ephemeral port is not a destination);
* Unix-domain and netlink sockets (counts only);
* urllib3's known import-time IPv6 probe: ``bind`` to ``::1`` port 0 (docs sections 11.7, 18.6);
* ``bind`` addresses (a bind outside loopback is a finding);
* DNS attempts (any destination port 53, loopback resolvers included): a finding;
* **other** destinations (anything not loopback), with address and port: a finding;
* unusual socket families and **lines it does not understand**: findings (fail closed).

``python -m scripts.net_audit ss <ports...>`` reads ``ss -Htlnp`` on stdin and says, per port,
whether it listens on loopback only. Exit codes: 0 nothing to report, 1 a finding, 2 usage.
"""

from __future__ import annotations

import argparse
import ipaddress
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TextIO

NETWORK_CALLS: Final = frozenset(
    {
        "socket", "socketpair", "bind", "connect", "listen", "accept", "accept4",
        "getsockname", "getpeername", "sendto", "recvfrom", "sendmsg", "recvmsg",
        "sendmmsg", "recvmmsg", "shutdown", "setsockopt", "getsockopt",
    }
)  # fmt: skip
USUAL_FAMILIES: Final = frozenset({"AF_INET", "AF_INET6", "AF_UNIX", "AF_NETLINK", "AF_UNSPEC"})
_PREFIX: Final = re.compile(r"^(?:\[pid\s+\d+\]\s+|\d+\s+)?")
_CALL: Final = re.compile(r"^(\w+)\((.*)$")
_SOCKADDR: Final = re.compile(r"\{sa_family=(AF_\w+)([^{}]*)\}")
_V4: Final = re.compile(r'sin_port=htons\((\d+)\).*?sin_addr=inet_addr\("([^"]+)"\)')
_V6: Final = re.compile(r'sin6_port=htons\((\d+)\).*?inet_pton\(AF_INET6,\s*"([^"]+)"')
_SOCKET_FAMILY: Final = re.compile(r"^socket\((AF_\w+)")
OUTBOUND: Final = frozenset({"connect", "sendto", "sendmsg", "sendmmsg"})


def _loopback(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback


def _show(address: str, port: int) -> str:
    return f"[{address}]:{port}" if ":" in address else f"{address}:{port}"


@dataclass
class StraceSummary:
    loopback: Counter[str] = field(default_factory=Counter)
    inbound_loopback: int = 0
    binds: Counter[str] = field(default_factory=Counter)
    other: Counter[str] = field(default_factory=Counter)
    dns: int = 0
    unix: int = 0
    netlink: int = 0
    ipv6_probe: int = 0
    unusual_families: Counter[str] = field(default_factory=Counter)
    not_understood: int = 0
    calls: int = 0

    @property
    def findings(self) -> int:
        bad_binds = sum(n for a, n in self.binds.items() if not _loopback(_host_of(a)))
        return (
            sum(self.other.values())
            + self.dns
            + sum(self.unusual_families.values())
            + self.not_understood
            + bad_binds
        )


def _host_of(shown: str) -> str:
    host = shown.rsplit(":", 1)[0]
    return host[1:-1] if host.startswith("[") else host


def _address(family: str, body: str) -> tuple[str, int] | None:
    match = (_V4 if family == "AF_INET" else _V6).search(body)
    return None if match is None else (match.group(2), int(match.group(1)))


def summarize_strace(lines: Iterable[str]) -> StraceSummary:
    """Categorize every network call of a strace log (see the module docstring)."""
    summary = StraceSummary()
    for raw in lines:
        line = _PREFIX.sub("", raw.rstrip("\n"))
        if not line.strip() or line.startswith(("+++", "---")) or "resumed>" in line:
            continue
        call = _CALL.match(line)
        if call is None or call.group(1) not in NETWORK_CALLS:
            summary.not_understood += 1
            continue
        name, rest = call.group(1), call.group(2)
        summary.calls += 1
        if name == "socket":
            declared = _SOCKET_FAMILY.match(line)
            if declared is None:
                summary.not_understood += 1
            elif declared.group(1) not in USUAL_FAMILIES:
                summary.unusual_families[declared.group(1)] += 1
            continue
        if "sa_family=" in rest and not _SOCKADDR.search(rest):
            summary.not_understood += 1
            continue
        for sockaddr in _SOCKADDR.finditer(rest):
            family, body = sockaddr.group(1), sockaddr.group(2)
            if family == "AF_UNIX":
                summary.unix += 1
            elif family == "AF_NETLINK":
                summary.netlink += 1
            elif family == "AF_UNSPEC":
                continue
            elif family in {"AF_INET", "AF_INET6"}:
                found = _address(family, body)
                if found is None:
                    summary.not_understood += 1
                    continue
                address, port = found
                if name == "bind":
                    if address == "::1" and port == 0:
                        summary.ipv6_probe += 1
                    else:
                        summary.binds[_show(address, port)] += 1
                elif port == 53 and name in OUTBOUND:
                    summary.dns += 1
                elif name not in OUTBOUND and _loopback(address):
                    summary.inbound_loopback += 1
                elif _loopback(address):
                    summary.loopback[_show(address, port)] += 1
                else:
                    summary.other[_show(address, port)] += 1
            else:
                summary.unusual_families[family] += 1
    return summary


def _counts(counter: Counter[str]) -> str:
    return ", ".join(f"{k} x{v}" for k, v in sorted(counter.items())) or "none"


def render_strace(name: str, summary: StraceSummary) -> list[str]:
    return [
        f"strace summary ({name}): {summary.calls} network calls",
        f"  loopback destinations: {_counts(summary.loopback)}",
        f"  inbound loopback peers (accept, getpeername...): {summary.inbound_loopback}",
        f"  binds: {_counts(summary.binds)}",
        f"  unix sockets: {summary.unix}; netlink: {summary.netlink}",
        f"  urllib3 IPv6 probe (bind ::1 port 0): {summary.ipv6_probe}",
        f"  DNS attempts (port 53): {summary.dns}",
        f"  OTHER destinations: {_counts(summary.other)}",
        f"  unusual socket families: {_counts(summary.unusual_families)}",
        f"  lines not understood: {summary.not_understood}",
        "RESULT: OK (loopback only)"
        if summary.findings == 0
        else f"RESULT: FINDING ({summary.findings}: see OTHER, DNS, binds, families, lines)",
    ]


def summarize_ss(lines: Iterable[str], ports: Sequence[int]) -> tuple[list[str], bool]:
    """Per port: where it listens (addresses only) and whether that is loopback only."""
    listening: dict[int, list[str]] = {port: [] for port in ports}
    for raw in lines:
        fields = raw.split()
        if len(fields) < 4:
            continue
        host, _, port_text = fields[3].rpartition(":")
        if not port_text.isdigit() or int(port_text) not in listening:
            continue
        listening[int(port_text)].append(host.strip("[]").split("%", 1)[0])
    out: list[str] = []
    ok = True
    for port, hosts in listening.items():
        only_loopback = bool(hosts) and all(_loopback(h) for h in hosts)
        ok = ok and only_loopback
        shown = ", ".join(sorted(hosts)) or "not listening"
        verdict = "loopback only" if only_loopback else "NOT loopback only"
        out.append(f"  port {port}: {shown} -> {verdict}")
    out.append("RESULT: OK (loopback only)" if ok else "RESULT: FINDING (see the ports above)")
    return out, ok


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.net_audit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    trace = sub.add_parser("strace", help="summarize a strace -e trace=network log")
    trace.add_argument("log", type=Path)
    listen = sub.add_parser("ss", help="summarize `ss -Htlnp` read from stdin")
    listen.add_argument("ports", type=int, nargs="+")
    return parser


def main(
    argv: Sequence[str] | None = None, *, stdin: TextIO | None = None, stdout: TextIO | None = None
) -> int:
    args = _parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout
    if args.command == "strace":
        with args.log.open(encoding="utf-8", errors="replace") as handle:
            summary = summarize_strace(handle)
        out.write("\n".join(render_strace(args.log.name, summary)) + "\n")
        return 0 if summary.findings == 0 else 1
    lines, ok = summarize_ss(stdin if stdin is not None else sys.stdin, args.ports)
    out.write("ss summary:\n" + "\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
