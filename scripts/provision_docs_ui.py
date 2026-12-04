"""Provision the pinned Swagger UI files for ``/docs`` (Phase 6, DoD 3). PROVISIONING: network.

Downloads exactly the files of ``config/docs_ui.json`` (``swagger-ui-dist``, pinned version,
size and sha256 per file) into ``data/docs-ui/<version>/`` (outside git). It is the only code
here that talks to that host, and it lives outside ``src/`` so the static URL audit of
``src/`` keeps an empty allow-list. Nothing of the repository is sent: each request carries
only the file's URL and a generic User-Agent.

Hardening (the pattern of ``scripts/provision_reranker.py``, stricter):

* one host only (``cdn.jsdelivr.net``, HTTPS), enforced twice: by URL and by ``NetworkGuard``;
* ``httpx`` with ``trust_env=False`` (proxy variables, ``.netrc`` and ``SSL_*`` are ignored),
  TLS verified, **no redirect followed** (any redirect fails), ``Accept-Encoding: identity``
  (the bytes on disk are the bytes pinned);
* streamed to ``<file>.partial`` (0600, ``O_NOFOLLOW``), size-capped while streaming, verified
  against the pinned size and sha256, then ``os.replace``; a failure removes the partial file;
  re-running skips files that already verify;
* ``--check`` verifies the files offline and never opens a connection.

Every download is logged (what, when in UTC, where: the host only). Exit codes: 0, 2 (usage),
36 (could not provision or verify; ``ProvisioningError``).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, TextIO

import httpx

from src.api.docs_ui import DEFAULT_ASSETS_ROOT, DEFAULT_LOCK, LOCK_FORMAT
from src.errors import ProvisioningError
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard

logger = logging.getLogger("scripts.provision_docs_ui")
HOST: Final = "cdn.jsdelivr.net"
USER_AGENT: Final = "local-code-rag-provision/1"
TIMEOUT: Final = httpx.Timeout(60.0, connect=30.0)
CHUNK: Final = 1 << 16
EXIT_PROVISIONING: Final = 36


def read_plan(lock_path: Path) -> tuple[str, list[dict[str, object]]]:
    """The pinned version and files; every URL must be HTTPS to :data:`HOST`."""
    import json

    raw = json.loads(lock_path.read_text(encoding="utf-8"))
    if raw.get("format") != LOCK_FORMAT or raw.get("host") != HOST:
        raise ProvisioningError("config/docs_ui.json is not a docs-ui lock for the pinned host")
    files = list(raw["files"])
    for entry in files:
        url = httpx.URL(str(entry["url"]))
        if url.scheme != "https" or url.host != HOST or url.port is not None:
            raise ProvisioningError(f"{entry['name']}: only https://{HOST}/ is allowed")
    return str(raw["package_version"]), files


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verifies(path: Path, entry: dict[str, object]) -> bool:
    if not path.is_file() or path.is_symlink() or path.stat().st_size != entry["size"]:
        return False
    return sha256_of(path) == entry["sha256"]


def _download(client: httpx.Client, entry: dict[str, object], partial: Path) -> None:
    size = int(str(entry["size"]))
    with client.stream("GET", str(entry["url"])) as response:
        if response.status_code != 200:
            raise ProvisioningError(f"{entry['name']}: HTTP {response.status_code} from {HOST}")
        if response.headers.get("content-encoding", "identity") not in {"identity", ""}:
            raise ProvisioningError(f"{entry['name']}: the server compressed the body")
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(partial, flags, 0o600)
        written = 0
        try:
            for block in response.iter_bytes(CHUNK):  # identity only (checked above)
                written += len(block)
                if written > size:
                    raise ProvisioningError(f"{entry['name']}: more than the pinned {size} B")
                view = memoryview(block)
                while view:
                    view = view[os.write(fd, view) :]
            os.fsync(fd)
        finally:
            os.close(fd)


def provision(
    dest: Path, files: Sequence[dict[str, object]], *, client: httpx.Client
) -> dict[str, str]:
    """Make every pinned file present and verified in ``dest``: ``present`` or ``downloaded``."""
    for name in ("httpx", "httpcore"):  # request lines never reach a log
        logging.getLogger(name).setLevel(max(logging.WARNING, logging.getLogger(name).level))
    dest.mkdir(mode=0o755, parents=True, exist_ok=True)
    done: dict[str, str] = {}
    for entry in files:
        name = str(entry["name"])
        final = dest / name
        if verifies(final, entry):
            done[name] = "present"
            continue
        partial = final.with_name(name + ".partial")
        started = datetime.now(UTC)
        try:
            _download(client, entry, partial)
            if partial.stat().st_size != entry["size"] or sha256_of(partial) != entry["sha256"]:
                raise ProvisioningError(f"{name}: the size or sha256 differs from the pin")
            os.chmod(partial, 0o644)
            os.replace(partial, final)
        except (OSError, httpx.HTTPError) as error:
            partial.unlink(missing_ok=True)
            raise ProvisioningError(f"{name}: {type(error).__name__} while downloading") from error
        except ProvisioningError:
            partial.unlink(missing_ok=True)
            raise
        logger.info(
            "provision.downloaded",
            extra={
                "component": "provision",
                "file": name,
                "bytes": entry["size"],
                "host": HOST,
                "started_utc": started.isoformat(timespec="seconds"),
                "ended_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            },
        )
        done[name] = "downloaded"
    return done


def make_client() -> httpx.Client:
    return httpx.Client(
        trust_env=False,
        follow_redirects=False,
        verify=True,
        timeout=TIMEOUT,
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.provision_docs_ui",
        description="PROVISIONING (network): the pinned Swagger UI files for /docs, verified.",
    )
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--dest-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--check", action="store_true", help="verify offline; no network")
    return parser


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging()
    out = stdout if stdout is not None else sys.stdout
    try:
        version, files = read_plan(args.lock)
    except (OSError, ValueError, KeyError, ProvisioningError) as error:
        out.write(f"[FAIL] docs-ui: {error}\nRESULT: FAIL (exit {EXIT_PROVISIONING})\n")
        return EXIT_PROVISIONING
    dest = args.dest_root / version
    out.write(f"swagger-ui-dist @ {version} -> data/docs-ui/{version}\n")
    for entry in files:
        out.write(f"  {entry['name']}  {entry['size']} B  sha256 {str(entry['sha256'])[:8]}\n")
    if args.check:
        bad = [str(e["name"]) for e in files if not verifies(dest / str(e["name"]), e)]
        for entry in files:
            ok = str(entry["name"]) not in bad
            out.write(f"  {'verified' if ok else 'MISSING OR ALTERED'}: {entry['name']}\n")
        out.write("RESULT: OK (offline check)\n" if not bad else "RESULT: FAIL (offline check)\n")
        return 0 if not bad else EXIT_PROVISIONING
    out.write(f"  host: {HOST} only (HTTPS, no proxy, no redirect)\n")
    try:
        with NetworkGuard(allowed_hosts={HOST}) as guard, make_client() as client:
            done = provision(dest, files, client=client)
    except ProvisioningError as error:
        out.write(f"[FAIL] docs-ui: {error}\nRESULT: FAIL (exit {EXIT_PROVISIONING})\n")
        return EXIT_PROVISIONING
    if guard.violations:
        out.write(f"[FAIL] docs-ui: blocked attempts {len(guard.violations)}\nRESULT: FAIL\n")
        return EXIT_PROVISIONING
    for name, state in done.items():
        out.write(f"  {state}: {name}\n")
    out.write("RESULT: OK (every file verified)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
