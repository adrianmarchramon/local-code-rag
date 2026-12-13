"""Phase 8: the classifier of ``tests/netns_sniffer.py`` on synthetic frames (no Docker, no
network). The ``docker`` tests trust its counts, so what it calls local, external and a DNS
name is pinned here.
"""

from __future__ import annotations

import ipaddress
import json
import struct

import netns_sniffer as sniffer
import pytest

SUBNETS = (ipaddress.ip_network("172.30.0.0/16"), ipaddress.ip_network("172.31.0.0/16"))
MAC = b"\x02\x00\x00\x00\x00\x01"


def _ipv4(src: str, dst: str, protocol: int, transport: bytes) -> bytes:
    header = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, 20 + len(transport), 0, 0, 64, protocol, 0,
        ipaddress.IPv4Address(src).packed, ipaddress.IPv4Address(dst).packed,
    )  # fmt: skip
    return MAC + MAC + struct.pack("!H", sniffer.ETHERTYPE_IPV4) + header + transport


def _ipv6(src: str, dst: str, protocol: int, transport: bytes) -> bytes:
    header = struct.pack("!IHBB", 6 << 28, len(transport), protocol, 64)
    header += ipaddress.IPv6Address(src).packed + ipaddress.IPv6Address(dst).packed
    return MAC + MAC + struct.pack("!H", sniffer.ETHERTYPE_IPV6) + header + transport


def _tcp(dport: int) -> bytes:
    return struct.pack("!HHIIBBHHH", 40000, dport, 0, 0, 5 << 4, 0x02, 64240, 0, 0)


def _dns_query(name: str, *, response: bool = False) -> bytes:
    flags = 0x8180 if response else 0x0100
    question = b"".join(bytes([len(p)]) + p.encode() for p in name.split(".")) + b"\x00"
    return struct.pack("!HHHHHH", 0x1234, flags, 1, 0, 0, 0) + question + struct.pack("!HH", 1, 1)


def _udp(dport: int, payload: bytes) -> bytes:
    return struct.pack("!HHHH", 40001, dport, 8 + len(payload), 0) + payload


def _report(*frames: bytes) -> sniffer.Report:
    report = sniffer.Report()
    for frame in frames:
        sniffer.classify(frame, SUBNETS, report)
    return report


def test_traffic_inside_the_project_networks_and_loopback_is_local() -> None:
    report = _report(
        _ipv4("172.30.0.3", "172.30.0.2", sniffer.TCP, _tcp(11434)),
        _ipv4("172.31.0.1", "172.31.0.4", sniffer.TCP, _tcp(8501)),  # the host's port proxy
        _ipv4("127.0.0.1", "127.0.0.1", sniffer.TCP, _tcp(8000)),
        _ipv6("fe80::1", "ff02::2", 58, b"\x85\x00\x00\x00"),  # router solicitation
    )
    assert (report.frames, report.local, report.external) == (4, 4, 0)
    assert report.external_peers == set()


@pytest.mark.parametrize(
    ("frame", "peer"),
    [
        (_ipv4("172.31.0.4", "1.1.1.1", sniffer.TCP, _tcp(443)), "6 1.1.1.1 443"),
        (_ipv4("172.30.0.3", "192.168.1.1", sniffer.UDP, _udp(53, b"")), "17 192.168.1.1 53"),
        (_ipv6("2001:db8::4", "2606:4700::1111", sniffer.TCP, _tcp(443)), "6 2606:4700::1111 443"),
    ],
)
def test_any_address_outside_the_project_is_external(frame: bytes, peer: str) -> None:
    report = _report(frame)
    assert (report.local, report.external) == (0, 1)
    assert report.external_peers == {peer}


def test_queries_to_the_embedded_resolver_are_named_on_any_port() -> None:
    report = _report(
        _ipv4("127.0.0.1", "127.0.0.11", sniffer.UDP, _udp(41234, _dns_query("ollama"))),
        _ipv4(
            "127.0.0.1", "127.0.0.11", sniffer.UDP, _udp(53, _dns_query("CheckIP.amazonaws.com"))
        ),
        _ipv4(
            "127.0.0.11", "127.0.0.1", sniffer.UDP, _udp(40001, _dns_query("api", response=True))
        ),
    )
    assert report.dns_names == {"ollama", "checkip.amazonaws.com"}  # the response is not counted
    assert report.external == 0  # the embedded resolver is loopback: only its names tell


def test_frames_without_ip_count_as_other() -> None:
    arp = MAC + MAC + struct.pack("!H", sniffer.ETHERTYPE_ARP) + bytes(28)
    report = _report(arp, b"\x00" * 6)
    assert (report.frames, report.other, report.local, report.external) == (2, 2, 0, 0)


def test_an_inbound_packet_names_the_outside_end_and_its_port() -> None:
    syn_ack = _ipv4(
        "1.1.1.1", "172.31.0.4", sniffer.TCP, struct.pack("!HH", 443, 40000) + bytes(16)
    )
    report = _report(syn_ack)
    assert (report.local, report.external) == (0, 1)
    assert report.external_peers == {"6 1.1.1.1 443"}


def test_a_malformed_dns_question_is_ignored() -> None:
    assert sniffer.dns_question(b"\x00" * 11) is None
    assert sniffer.dns_question(_dns_query("api", response=True)) is None  # QR bit set
    assert sniffer.dns_question(_dns_query("api")) == "api"
    assert sniffer.dns_question(_dns_query("api")[:14]) is None
    assert sniffer.dns_question(struct.pack("!HHHHHH", 1, 0x0100, 0, 0, 0, 0)) is None


def test_the_report_is_one_json_line_without_payload() -> None:
    report = _report(_ipv4("172.31.0.4", "1.1.1.1", sniffer.TCP, _tcp(443) + b"secret payload"))
    line = report.as_json()
    assert "\n" not in line
    assert json.loads(line) == {
        "dns_names": [],
        "external": 1,
        "external_peers": ["6 1.1.1.1 443"],
        "frames": 1,
        "local": 0,
        "other": 0,
    }
    assert "secret" not in line
