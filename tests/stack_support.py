"""Phase 8: drive the test project's Compose stack (``lcr-test``) for the ``docker`` tests.

Everything runs in the project ``lcr-test``: its own image tags (``lcr-test-api:local``,
``lcr-test-ui:local``), its own env file, its own UI port (127.0.0.1:18501, through an override
with ``!override``), and a synthetic repository. The owner's project (``local-code-rag``), its
``.env``, images, containers and volumes are never touched. Teardown is ``make docker-down``:
containers and networks go; the models and index volumes stay (G7).
"""

from __future__ import annotations

import json
import os
import re
import select
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[1]
SNIFFER: Final = Path(__file__).resolve().with_name("netns_sniffer.py")
PROJECT: Final = "lcr-test"
API_IMAGE: Final = "lcr-test-api:local"
UI_PORT: Final = 18501
SERVICES: Final = ("ollama", "api", "ui")
OVERRIDE: Final = """\
# The docker tests' project (lcr-test): its own image tags and UI port, never the owner's.
services:
  api:
    image: lcr-test-api:local
  ui:
    image: lcr-test-ui:local
    ports: !override
      - "127.0.0.1:18501:8501"
"""
HARDENED_SIDECAR: Final = (
    "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true", "--read-only",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class SniffReport:
    """One service's capture (see ``tests/netns_sniffer.py``)."""

    frames: int
    local: int
    external: int
    external_peers: tuple[str, ...]
    dns_names: frozenset[str]

    @classmethod
    def parse(cls, line: str) -> SniffReport:
        raw = json.loads(line)
        assert isinstance(raw, dict)
        return cls(
            frames=int(raw["frames"]),
            local=int(raw["local"]),
            external=int(raw["external"]),
            external_peers=tuple(str(p) for p in raw["external_peers"]),
            dns_names=frozenset(str(n) for n in raw["dns_names"]),
        )


@dataclass(frozen=True, slots=True)
class Stack:
    workdir: Path
    repo: Path
    env_file: Path
    override: Path

    def compose_command(self) -> list[str]:
        return [
            "docker", "compose", "-p", PROJECT, "--env-file", str(self.env_file),
            "-f", str(ROOT / "compose.yaml"), "-f", str(self.override),
        ]  # fmt: skip

    def compose(
        self, *args: str, env: Mapping[str, str] | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        return run([*self.compose_command(), *args], env=env, check=check)

    def make(
        self, target: str, *, repo: bool = False, env: Mapping[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        variables = [
            f"COMPOSE_PROJECT={PROJECT}",
            f"DOCKER_ENV_FILE={self.env_file}",
            f"COMPOSE_EXTRA=-f {self.override}",
        ]
        if repo:
            variables.append(f"REPO={self.repo}")
        return run(["make", "--no-print-directory", target, *variables], env=env, check=False)

    def python(self, service: str, code: str, *args: str) -> str:
        return self.compose("exec", "-T", service, "python", "-c", code, *args).stdout

    def container(self, service: str) -> str:
        return f"{PROJECT}-{service}-1"

    def inspect(self, service: str, template: str) -> str:
        return run(["docker", "inspect", "--format", template, self.container(service)]).stdout

    def health(self) -> dict[str, str]:
        rows = self.compose("ps", "--all", "--format", "{{.Service}} {{.State}} {{.Health}}")
        result: dict[str, str] = {}
        for line in rows.stdout.splitlines():
            service, state, *health = line.split()
            result[service] = health[0] if health else state
        return result

    def environment(self, service: str) -> dict[str, str]:
        raw = json.loads(self.inspect(service, "{{json .Config.Env}}"))
        assert isinstance(raw, list)
        return dict(str(item).split("=", 1) for item in raw)

    def subnets(self) -> list[str]:
        result: list[str] = []
        for network in ("internal", "front"):
            out = run(
                ["docker", "network", "inspect", "--format",
                 "{{range .IPAM.Config}}{{.Subnet}} {{end}}", f"{PROJECT}_{network}"]
            ).stdout  # fmt: skip
            result.extend(out.split())
        return result


def run(
    command: list[str], *, env: Mapping[str, str] | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    merged = {**os.environ, **(env or {})}
    result = subprocess.run(  # noqa: S603  # fixed argument lists, no shell
        command, cwd=ROOT, env=merged, capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        raise AssertionError(
            f"{command[:4]}... exited {result.returncode}: {result.stderr[-2000:]}"
        )
    return result


def tcp_listeners() -> set[str]:
    """``ss`` on the host: every listening TCP socket's local address and port.

    UDP is left to ``docker port`` (the stack publishes no UDP): unconnected UDP sockets of host
    programs (a browser's mDNS on each new bridge, measured in B5) are not the stack's listeners.
    """
    out = run(["ss", "-H", "-l", "-n", "-t"]).stdout
    return {line.split()[3] for line in out.splitlines() if line.strip()}


def image_listing(output: str) -> list[str]:
    """``docker images -q --no-trunc`` as a sorted list: its lines are stable, its order is not.

    Images created in the same second come back in any order (2026-12-13: 4 orders in 20 calls
    with nothing changed), so comparing the raw output failed with the same images. Sorting keeps
    every line, duplicates included: an added, removed, rebuilt or re-tagged image still differs.
    """
    return sorted(line.strip() for line in output.splitlines() if line.strip())


def image_ids() -> list[str]:
    """Every line ``docker images -q --no-trunc`` prints, in a stable order."""
    return image_listing(run(["docker", "images", "-q", "--no-trunc"]).stdout)


@contextmanager
def sniffing(stack: Stack, services: tuple[str, ...]) -> Iterator[dict[str, SniffReport]]:
    """Run ``netns_sniffer.py`` in each service's network namespace for the ``with`` body.

    The reports (one per service) fill the yielded dict when the block ends.
    """
    subnets = [f"--subnet={net}" for net in stack.subnets()]
    processes: dict[str, subprocess.Popen[str]] = {}
    reports: dict[str, SniffReport] = {}
    try:
        for service in services:
            name = f"{PROJECT}-sniff-{service}"
            command = [
                "docker", "run", "--rm", "-i", "--name", name,
                "--network", f"container:{stack.container(service)}",
                "--user", "0:0", *HARDENED_SIDECAR, "--cap-add", "NET_RAW",
                "--mount", f"type=bind,source={SNIFFER},target=/sniffer.py,readonly",
                "--entrypoint", "python", API_IMAGE, "-I", "/sniffer.py", *subnets,
            ]  # fmt: skip
            process = subprocess.Popen(  # noqa: S603  # fixed argument list, no shell
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            processes[service] = process
            assert process.stdout is not None
            ready, _, _ = select.select([process.stdout], [], [], 60)
            line = process.stdout.readline() if ready else ""
            assert line.strip() == "ready", f"sniffer for {service} did not start"
        yield reports
    finally:
        for service, process in processes.items():
            run(["docker", "kill", "--signal", "TERM", f"{PROJECT}-sniff-{service}"], check=False)
            out, _ = process.communicate(timeout=60)
            lines = [line for line in out.splitlines() if line.startswith("{")]
            if lines:
                reports[service] = SniffReport.parse(lines[-1])


def sentinels(question: str, answer: str, repo: Path) -> set[str]:
    """Strings that must never reach a log: the question, pieces of the answer, code lines."""
    found = {question.lower()}
    found |= {answer[i : i + 24].lower() for i in range(0, max(len(answer) - 24, 1), 24)}
    for path in repo.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            found |= {line.strip().lower() for line in text.splitlines() if len(line.strip()) >= 20}
    return {s for s in found if s.strip()}


def readable_tree(root: Path) -> None:
    """pytest's temporary directories are 0700: the container's user (UID 10001) needs a+rX."""
    root.chmod(0o755)
    for path in root.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)


EVENT = re.compile(r'"event": "([a-z_.]+)"')
