"""Phase 8, criterion 5b/5d/5g/5h: count what a container sends, from inside its network namespace.

``make test-docker`` runs this file in a sidecar container that shares one service's network
namespace (``docker run --network container:<service>``, root with ``NET_RAW`` only, read-only).
It opens an ``AF_PACKET`` socket on every interface (loopback included) and, until it receives
SIGTERM, classifies each frame:

* **local**: both addresses are loopback, link-local, multicast, broadcast, unspecified or inside
  the project's networks (``--subnet``, repeatable);
* **external**: anything else; its protocol, address and port are listed;
* **DNS names**: every query sent to Docker's embedded resolver (127.0.0.11, any port: Docker
  rewrites port 53) or to any port 53. Docker forwards those queries from the host for networks
  with a route out, where a capture inside the container cannot see them leave, so the names
  themselves are the evidence.

On SIGTERM it prints one JSON line (counts, external peers, DNS names) and exits. It prints
``ready`` once the socket is open, so that the test starts traffic only after that. No payload is
kept: only addresses, ports, protocol numbers and queried names.

Only the standard library; Linux only.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import signal
import socket
import struct
import sys
from dataclasses import dataclass, field
from types import FrameType
from typing import Final

ETH_P_ALL: Final = 0x0003
ETH_HEADER: Final = 14
ETHERTYPE_IPV4: Final = 0x0800
ETHERTYPE_IPV6: Final = 0x86DD
ETHERTYPE_ARP: Final = 0x0806
UDP: Final = 17
TCP: Final = 6
EMBEDDED_DNS: Final = ipaddress.ip_address("127.0.0.11")
DNS_PORT: Final = 53
MAX_PEERS: Final = 50

Address = ipaddress.IPv4Address | ipaddress.IPv6Address
Network = ipaddress.IPv4Network | ipaddress.IPv6Network


@dataclass
class Report:
    frames: int = 0
    local: int = 0
    external: int = 0
    other: int = 0
    external_peers: set[str] = field(default_factory=set)
    dns_names: set[str] = field(default_factory=set)

    def as_json(self) -> str:
        return json.dumps(
            {
                "frames": self.frames,
                "local": self.local,
                "external": self.external,
                "other": self.other,
                "external_peers": sorted(self.external_peers)[:MAX_PEERS],
                "dns_names": sorted(self.dns_names),
            },
            sort_keys=True,
        )


def is_local(address: Address, subnets: tuple[Network, ...]) -> bool:
    if (
        address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_unspecified
        or address == ipaddress.IPv4Address("255.255.255.255")
    ):
        return True
    return any(address.version == net.version and address in net for net in subnets)


def dns_question(payload: bytes) -> str | None:
    """The first question's name of a DNS query (QR bit 0), or None."""
    if len(payload) < 12 or payload[2] & 0x80:  # too short, or a response
        return None
    (count,) = struct.unpack("!H", payload[4:6])
    if count == 0:
        return None
    labels: list[str] = []
    offset = 12
    while offset < len(payload):
        length = payload[offset]
        if length == 0:
            return ".".join(labels).lower() or "."
        if length & 0xC0 or offset + 1 + length > len(payload):
            return None  # queries carry no compression pointers
        labels.append(payload[offset + 1 : offset + 1 + length].decode("ascii", "replace"))
        offset += 1 + length
    return None


def _ip_packet(frame: bytes) -> tuple[Address, Address, int, bytes] | None:
    (ethertype,) = struct.unpack("!H", frame[12:14])
    packet = frame[ETH_HEADER:]
    if ethertype == ETHERTYPE_IPV4 and len(packet) >= 20:
        header = (packet[0] & 0x0F) * 4
        src = ipaddress.IPv4Address(packet[12:16])
        dst = ipaddress.IPv4Address(packet[16:20])
        return src, dst, packet[9], packet[header:]
    if ethertype == ETHERTYPE_IPV6 and len(packet) >= 40:
        src6 = ipaddress.IPv6Address(packet[8:24])
        dst6 = ipaddress.IPv6Address(packet[24:40])
        return src6, dst6, packet[6], packet[40:]  # extension headers are counted as-is
    return None


def classify(frame: bytes, subnets: tuple[Network, ...], report: Report) -> None:
    report.frames += 1
    if len(frame) < ETH_HEADER:
        report.other += 1
        return
    parsed = _ip_packet(frame)
    if parsed is None:
        report.other += 1  # ARP and the like: never routed
        return
    src, dst, protocol, transport = parsed
    sport, dport = struct.unpack("!HH", transport[:4]) if len(transport) >= 4 else (0, 0)
    if protocol == UDP and len(transport) >= 8 and (dst == EMBEDDED_DNS or dport == DNS_PORT):
        name = dns_question(transport[8:])
        if name is not None:
            report.dns_names.add(name)
    if is_local(src, subnets) and is_local(dst, subnets):
        report.local += 1
        return
    report.external += 1
    outbound = not is_local(dst, subnets)
    peer, port = (dst, dport) if outbound else (src, sport)  # the outside end and its port
    report.external_peers.add(f"{protocol} {peer} {port}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--subnet", action="append", default=[], help="a project network")
    args = parser.parse_args(argv)
    subnets = tuple(ipaddress.ip_network(s) for s in args.subnet)
    report = Report()
    stop = False

    def _stop(signum: int, frame: FrameType | None) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(ETH_P_ALL)) as sniffer:
        sniffer.settimeout(0.2)
        print("ready", flush=True)  # noqa: T201  # the sidecar's protocol with the test
        while not stop:
            try:
                frame = sniffer.recv(65535)
            except TimeoutError:
                continue
            classify(frame, subnets, report)
    sys.stdout.write(report.as_json() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
