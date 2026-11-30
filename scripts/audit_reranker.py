"""Guard-independent network and telemetry audit of the reranker (Phase 4, Step 3, G).

``make audit-reranker`` runs two children, each in a fresh interpreter inside
``bwrap --unshare-net`` (its own empty network namespace, ``/run`` and ``/tmp`` on tmpfs so
that the system resolver's and D-Bus's Unix sockets are not reachable, a temporary HOME and
XDG_CACHE_HOME), traced by ``strace -f -e trace=network``:

1. **Fenced** (``scripts/audit_child.py``): loads the real reranker through
   ``src.retrieval.ort_loader``, scores synthetic pairs and stays alive ``--hold`` seconds
   (>= 30; onnxruntime's uploader starts about 9 s after import), in a hostile environment
   (``ORT_DISABLE_TELEMETRY=0``, proxies, ``HF_ENDPOINT``). It passes only with zero
   ``AF_INET``/``AF_INET6`` network calls, no connection to a resolver or D-Bus socket, and
   no ``deviceid`` or ``onnxruntime.db`` in the temporary cache.
2. **Negative control** (``scripts/audit_child_unfenced.py``): imports onnxruntime without
   the fence. Its device ID and event queue *must* appear; if they do not, the audit
   cannot see telemetry and fails, whatever the fenced child did.

Every other network syscall (``AF_UNIX`` to other paths, ``AF_NETLINK``) is listed. Missing
``bwrap`` or ``strace`` is a failure, never a skip. Prints counts and paths only.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TextIO

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
TELEMETRY_FILES: Final = ("deviceid", "onnxruntime.db")
TELEMETRY_DIR: Final = Path("Microsoft") / "DeveloperTools" / ".onnxruntime"
FORBIDDEN_UNIX: Final = (
    "/run/systemd/resolve",
    "/var/run/nscd",
    "/run/nscd",
    "/run/dbus",
    "/var/run/dbus",
)
MIN_HOLD: Final = 30.0
_CALL: Final = re.compile(r"^\d+\s+(?P<name>[a-z_0-9]+)\((?P<args>.*)$")
_FAMILY: Final = re.compile(r"\bAF_[A-Z0-9]+")
_UNIX_PATH: Final = re.compile(r'sun_path="([^"]*)"')
_INET: Final = frozenset({"AF_INET", "AF_INET6"})


@dataclass
class Trace:
    """What a network trace shows (counts and paths only)."""

    calls: Counter[str] = field(default_factory=Counter)
    inet: list[str] = field(default_factory=list)
    unix_paths: Counter[str] = field(default_factory=Counter)
    other_families: Counter[str] = field(default_factory=Counter)

    @property
    def forbidden_unix(self) -> list[str]:
        return sorted(p for p in self.unix_paths if p.startswith(FORBIDDEN_UNIX))


def parse_trace(text: str) -> Trace:
    """Classify the lines of ``strace -f -e trace=network`` output."""
    trace = Trace()
    for line in text.splitlines():
        match = _CALL.match(line.strip())
        if match is None:
            continue
        name, args = match["name"], match["args"]
        trace.calls[name] += 1
        families = set(_FAMILY.findall(args))
        if families & _INET:
            trace.inet.append(f"{name}({', '.join(sorted(families & _INET))})")
        for path in _UNIX_PATH.findall(args):
            trace.unix_paths[path] += 1
        for family in families - _INET - {"AF_UNIX"}:
            trace.other_families[family] += 1
    return trace


def telemetry_files(home: Path) -> list[str]:
    directory = home / ".cache" / TELEMETRY_DIR
    return sorted(name for name in TELEMETRY_FILES if (directory / name).exists())


@dataclass(frozen=True)
class Run:
    returncode: int
    trace: Trace
    files: list[str]
    stdout: str


def run_child(
    script: str, hold: float, work: Path, extra_env: dict[str, str], tools: tuple[str, str]
) -> Run:
    bwrap, strace = tools
    home = Path(tempfile.mkdtemp(dir=work))
    log = home.parent / f"{home.name}.strace"
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "HF_HOME": str(home / "hf"),
        "PYTHONPATH": str(REPO_ROOT),
        "LOCAL_CODE_RAG_AUDIT_SANDBOX": "1",
        **extra_env,
    }
    command = [
        bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/run", "--tmpfs", "/tmp",  # noqa: S108 (a fresh tmpfs mount, not a file)
        "--bind", str(work), str(work),
        "--unshare-net", "--die-with-parent",
        "env", "-i", *(f"{k}={v}" for k, v in env.items()),
        strace, "-f", "-qq", "-e", "trace=network", "-o", str(log),
        sys.executable, "-B", str(REPO_ROOT / "scripts" / script), str(hold),
    ]  # fmt: skip
    done = subprocess.run(  # noqa: S603 (fixed argv built above; no shell)
        command, capture_output=True, text=True, timeout=hold + 300, check=False
    )
    trace = parse_trace(log.read_text(encoding="utf-8", errors="replace") if log.exists() else "")
    return Run(done.returncode, trace, telemetry_files(home), done.stdout.strip())


def _describe(label: str, run: Run, out: TextIO) -> None:
    out.write(
        f"{label}: exit {run.returncode}; network syscalls {sum(run.trace.calls.values())} "
        f"{dict(sorted(run.trace.calls.items()))}; AF_INET/AF_INET6 {len(run.trace.inet)}; "
        f"unix paths {dict(sorted(run.trace.unix_paths.items()))}; "
        f"other families {dict(sorted(run.trace.other_families.items()))}; "
        f"telemetry files {run.files}\n"
    )


def audit(hold: float, out: TextIO) -> int:
    tools = (shutil.which("bwrap"), shutil.which("strace"))
    if tools[0] is None or tools[1] is None:
        out.write("[FAIL] bwrap and strace are required; the audit never skips\n")
        return 1
    found: tuple[str, str] = (tools[0], tools[1])
    hostile = {
        "ORT_DISABLE_TELEMETRY": "0",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HF_ENDPOINT": "https://evil.example",
    }
    with tempfile.TemporaryDirectory(prefix="audit-reranker-") as tmp:
        work = Path(tmp)
        fenced = run_child("audit_child.py", hold, work, hostile, found)
        control = run_child("audit_child_unfenced.py", min(hold, 15.0), work, {}, found)
    _describe("fenced", fenced, out)
    _describe("control", control, out)
    problems = []
    if fenced.returncode != 0:
        problems.append("the fenced child failed")
    else:
        result = json.loads(fenced.stdout.splitlines()[-1])
        out.write(f"fenced child: {result}\n")
        if result.get("telemetry_env") != "1":
            problems.append("the fenced child did not run with ORT_DISABLE_TELEMETRY=1")
    if fenced.trace.inet:
        problems.append(f"the fenced child made AF_INET/AF_INET6 calls: {fenced.trace.inet[:5]}")
    if fenced.trace.forbidden_unix:
        problems.append(f"the fenced child reached {fenced.trace.forbidden_unix}")
    if fenced.files:
        problems.append(f"the fenced child left telemetry files {fenced.files}")
    if control.returncode != 0 or sorted(control.files) != sorted(TELEMETRY_FILES):
        problems.append(
            "the negative control did not produce the telemetry files: this audit cannot see "
            "telemetry, so its result proves nothing"
        )
    for problem in problems:
        out.write(f"[FAIL] {problem}\n")
    out.write(
        "RESULT: OK (fenced: no network, no telemetry; control: telemetry seen)\n"
        if not problems
        else "RESULT: FAIL\n"
    )
    return 0 if not problems else 1


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.audit_reranker")
    parser.add_argument("--hold", type=float, default=35.0, help=f"seconds alive (>= {MIN_HOLD})")
    args = parser.parse_args(argv)
    out = stdout if stdout is not None else sys.stdout
    if args.hold < MIN_HOLD:
        out.write(f"[FAIL] --hold must be >= {MIN_HOLD} s (the uploader starts after ~9 s)\n")
        return 2
    return audit(args.hold, out)


if __name__ == "__main__":
    raise SystemExit(main())
