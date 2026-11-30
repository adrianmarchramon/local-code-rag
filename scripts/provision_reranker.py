"""Provision the pinned reranker (Phase 4, Step 3; decision F4-P14). PROVISIONING: network.

Downloads exactly ``src.config.RERANK_FILES`` of ``RERANK_MODEL`` at ``RERANK_REVISION`` into
``RERANK_MODEL_DIR`` (or ``--dest``). It is the only code in this repository that talks to
Hugging Face, and it lives outside ``src/`` so that the static URL audit of ``src/`` keeps an
empty allow-list. Nothing from the repository is sent: each request carries only the file's
URL and a generic User-Agent, no token, no cookies.

Hardening:

* ``httpx`` with ``trust_env=False`` (proxies, ``.netrc``, ``HF_*`` and ``SSL_*`` variables
  are ignored) and redirects followed by hand: only HTTPS, only to ``huggingface.co``,
  ``*.huggingface.co`` or ``*.hf.co``, at most 5 hops. Signed CDN query strings are never
  logged (only the host).
* Streamed to ``<file>.partial`` (0600, ``O_NOFOLLOW``), size-capped while streaming, then
  verified against the pinned size and sha256 and moved into place with ``os.replace``; a
  failure removes the partial file. Re-running skips files that already verify.
* Free space is checked before any request; nothing is ever executed or unpickled.

``--dry-run`` prints the plan (files, sizes, destination, hosts) without any network access.
Exit codes: 0, 2 (usage), 36 (could not provision; ``ProvisioningError``).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, TextIO

import httpx

from src.config import RERANK_FILES, RERANK_MODEL, RERANK_REVISION, PinnedFile
from src.errors import ProvisioningError
from src.logging_config import configure_logging

logger = logging.getLogger("scripts.provision_reranker")

BASE_URL: Final = "https://huggingface.co"
ALLOWED_HOST_SUFFIXES: Final = (".huggingface.co", ".hf.co")
ALLOWED_HOSTS: Final = frozenset({"huggingface.co"})
MAX_REDIRECTS: Final = 5
USER_AGENT: Final = "local-code-rag-provision/1"
TIMEOUT: Final = httpx.Timeout(60.0, connect=30.0)
CHUNK: Final = 1 << 20
SPACE_MARGIN: Final = 1.1  # 10 % head-room over the bytes still to download
EXIT_PROVISIONING: Final = 36
_REDIRECTS: Final = frozenset({301, 302, 303, 307, 308})

DiskFree = Callable[[Path], int]


def file_url(repo: str, revision: str, path: str) -> str:
    return f"{BASE_URL}/{repo}/resolve/{revision}/{path}"


def _allowed(url: httpx.URL) -> bool:
    host = url.host
    return (
        url.scheme == "https"
        and not url.userinfo
        and (host in ALLOWED_HOSTS or host.endswith(ALLOWED_HOST_SUFFIXES))
    )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def verifies(path: Path, pinned: PinnedFile) -> bool:
    """Whether ``path`` is a regular file with the pinned size and sha256."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size != pinned.size:
        return False
    return sha256_of(path) == pinned.sha256


def _free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _stream(client: httpx.Client, pinned: PinnedFile, partial: Path, url: str) -> str:
    """Follow allowed redirects by hand and stream the body into ``partial``; return the host."""
    target = httpx.URL(url)
    for _ in range(MAX_REDIRECTS + 1):
        if not _allowed(target):
            raise ProvisioningError(
                f"{pinned.path}: refused to contact {target.scheme}://{target.host} "
                "(only HTTPS to huggingface.co, *.huggingface.co or *.hf.co)"
            )
        request = client.build_request("GET", target)
        response = client.send(request, stream=True, follow_redirects=False)
        try:
            if response.status_code in _REDIRECTS:
                location = response.headers.get("location")
                if not location:
                    raise ProvisioningError(f"{pinned.path}: redirect without a Location")
                target = target.join(location)
                continue
            if response.status_code != 200:
                raise ProvisioningError(
                    f"{pinned.path}: HTTP {response.status_code} from {target.host}"
                )
            written = 0
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(partial, flags, 0o600)
            try:
                for block in response.iter_bytes(CHUNK):
                    written += len(block)
                    if written > pinned.size:
                        raise ProvisioningError(
                            f"{pinned.path}: the server sent more than the pinned {pinned.size} B"
                        )
                    view = memoryview(block)
                    while view:
                        view = view[os.write(fd, view) :]
                os.fsync(fd)
            finally:
                os.close(fd)
            return target.host
        finally:
            response.close()
    raise ProvisioningError(f"{pinned.path}: more than {MAX_REDIRECTS} redirects")


def provision_file(
    client: httpx.Client, pinned: PinnedFile, dest: Path, *, repo: str, revision: str
) -> str:
    """Make ``dest/pinned.path`` the verified pinned file: ``present`` or ``downloaded``."""
    final = dest / pinned.path
    if verifies(final, pinned):
        logger.info("provision.present", extra={"component": "provision", "file": pinned.path})
        return "present"
    final.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    partial = final.with_name(final.name + ".partial")
    try:
        host = _stream(client, pinned, partial, file_url(repo, revision, pinned.path))
        if partial.stat().st_size != pinned.size:
            raise ProvisioningError(
                f"{pinned.path}: {partial.stat().st_size} B received, {pinned.size} B pinned"
            )
        actual = sha256_of(partial)
        if actual != pinned.sha256:
            raise ProvisioningError(
                f"{pinned.path}: sha256 {actual[:12]}... is not the pinned {pinned.sha256[:12]}..."
            )
        os.replace(partial, final)
        _fsync_dir(final.parent)
    except (OSError, httpx.HTTPError) as error:
        partial.unlink(missing_ok=True)
        raise ProvisioningError(
            f"{pinned.path}: {type(error).__name__} while downloading"
        ) from error
    except ProvisioningError:
        partial.unlink(missing_ok=True)
        raise
    logger.info(
        "provision.downloaded",
        extra={"component": "provision", "file": pinned.path, "bytes": pinned.size, "host": host},
    )
    return "downloaded"


def provision(
    dest: Path,
    *,
    client: httpx.Client,
    files: Sequence[PinnedFile] = RERANK_FILES,
    repo: str = RERANK_MODEL,
    revision: str = RERANK_REVISION,
    disk_free: DiskFree = _free_bytes,
) -> dict[str, str]:
    """Provision every pinned file into ``dest`` (checked for space first)."""
    # httpx logs every request URL at INFO, and the CDN URLs carry signed query strings:
    # whatever the host application configured, they never reach a log.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(max(logging.WARNING, logging.getLogger(name).level))
    missing = [f for f in files if not verifies(dest / f.path, f)]
    needed = int(sum(f.size for f in missing) * SPACE_MARGIN)
    if missing and disk_free(dest) < needed:
        raise ProvisioningError(
            f"not enough free space at {dest}: {needed} B needed (with margin), "
            f"{disk_free(dest)} B free"
        )
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    return {f.path: provision_file(client, f, dest, repo=repo, revision=revision) for f in files}


def make_client() -> httpx.Client:
    return httpx.Client(
        trust_env=False,
        timeout=TIMEOUT,
        follow_redirects=False,
        headers={"User-Agent": USER_AGENT},
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.provision_reranker",
        description="PROVISIONING (network): download the pinned reranker files, verified.",
    )
    parser.add_argument("--dest", type=Path, help="model directory (default: RERANK_MODEL_DIR)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; no network")
    return parser


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging()
    out = stdout if stdout is not None else sys.stdout
    from src.config import RERANK_MODEL_DIR

    dest: Path = args.dest if args.dest is not None else RERANK_MODEL_DIR
    total = sum(f.size for f in RERANK_FILES)
    out.write(f"{RERANK_MODEL} @ {RERANK_REVISION} -> {dest}\n")
    for f in RERANK_FILES:
        out.write(f"  {f.path}  {f.size} B  sha256 {f.sha256}\n")
    out.write(f"  total {total} B; hosts: huggingface.co and its CDN (*.hf.co)\n")
    if args.dry_run:
        out.write("RESULT: DRY RUN (no network access)\n")
        return 0
    try:
        with make_client() as client:
            done = provision(dest, client=client)
    except ProvisioningError as error:
        out.write(f"[FAIL] provision: {error}\nRESULT: FAIL (exit {EXIT_PROVISIONING})\n")
        return EXIT_PROVISIONING
    for path, state in done.items():
        out.write(f"  {state}: {path}\n")
    out.write("RESULT: OK (every file verified)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
