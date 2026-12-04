"""Phase 6, DoD 3: provisioning the Swagger UI files: one host, exact bytes, verified (no network).

``httpx.MockTransport`` stands in for the host; ``--check`` runs offline under the suite guard.
"""

from __future__ import annotations

import hashlib
import json
from io import StringIO
from pathlib import Path

import httpx
import pytest

from scripts import provision_docs_ui as provision
from src.api.docs_ui import DEFAULT_LOCK
from src.errors import ProvisioningError

DATA = {"swagger-ui-bundle.js": b"bundle bytes\n", "swagger-ui.css": b"css bytes\n"}


def _lock(tmp_path: Path, host: str = "cdn.jsdelivr.net", scheme: str = "https") -> Path:
    lock = {
        "format": "local-code-rag/docs-ui-lock",
        "version": 1,
        "package_version": "9.9.9",
        "host": "cdn.jsdelivr.net",
        "files": [
            {
                "name": name,
                "url": f"{scheme}://{host}/npm/swagger-ui-dist@9.9.9/{name}",
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "content_type": "text/plain",
            }
            for name, data in DATA.items()
        ],
    }
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    return path


def _client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=handler, follow_redirects=False, trust_env=False)


def _serving(
    body: dict[str, bytes], status: int = 200, headers: dict[str, str] | None = None
) -> httpx.MockTransport:
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        name = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(status, content=body.get(name, b""), headers=headers or {})

    transport = httpx.MockTransport(handle)
    transport.calls = calls  # type: ignore[attr-defined]  # test bookkeeping
    return transport


def test_files_are_downloaded_verified_and_then_left_alone(tmp_path: Path) -> None:
    _, files = provision.read_plan(_lock(tmp_path))
    dest = tmp_path / "dest"
    transport = _serving(DATA)

    first = provision.provision(dest, files, client=_client(transport))
    second = provision.provision(dest, files, client=_client(transport))

    assert first == {name: "downloaded" for name in DATA}
    assert second == {name: "present" for name in DATA}
    assert transport.calls == ["cdn.jsdelivr.net"] * 2  # type: ignore[attr-defined]
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == DATA
    assert not list(dest.glob("*.partial"))


@pytest.mark.parametrize(
    ("served", "status", "headers"),
    [
        ({"swagger-ui-bundle.js": b"other bytes!\n"}, 200, None),  # same size, other hash
        ({"swagger-ui-bundle.js": b"bundle bytes\n" * 9}, 200, None),  # larger than pinned
        ({"swagger-ui-bundle.js": b""}, 302, {"location": "https://elsewhere.example/x"}),
        ({"swagger-ui-bundle.js": b"bundle bytes\n"}, 200, {"content-encoding": "gzip"}),
        ({"swagger-ui-bundle.js": b""}, 404, None),
    ],
)
def test_any_deviation_fails_and_leaves_nothing(
    tmp_path: Path, served: dict[str, bytes], status: int, headers: dict[str, str] | None
) -> None:
    _, files = provision.read_plan(_lock(tmp_path))
    dest = tmp_path / "dest"

    with pytest.raises(ProvisioningError):
        provision.provision(dest, files, client=_client(_serving(served, status, headers)))

    assert not (dest / "swagger-ui-bundle.js").exists()
    assert not list(dest.glob("*.partial"))


@pytest.mark.parametrize(
    ("host", "scheme"), [("evil.example", "https"), ("cdn.jsdelivr.net", "http")]
)
def test_only_https_to_the_pinned_host_is_planned(tmp_path: Path, host: str, scheme: str) -> None:
    with pytest.raises(ProvisioningError, match="only https"):
        provision.read_plan(_lock(tmp_path, host=host, scheme=scheme))


def test_the_offline_check_never_opens_a_connection(tmp_path: Path) -> None:
    lock = _lock(tmp_path)
    root = tmp_path / "root"
    (root / "9.9.9").mkdir(parents=True)
    out = StringIO()

    missing = provision.main(["--lock", str(lock), "--dest-root", str(root), "--check"], stdout=out)
    for name, data in DATA.items():
        (root / "9.9.9" / name).write_bytes(data)
    verified = provision.main(
        ["--lock", str(lock), "--dest-root", str(root), "--check"], stdout=StringIO()
    )

    assert (missing, verified) == (36, 0)
    assert "MISSING OR ALTERED: swagger-ui.css" in out.getvalue()


def test_the_real_client_ignores_the_environment_and_compression() -> None:
    with provision.make_client() as client:
        assert client.trust_env is False
        assert client.follow_redirects is False
        assert client.headers["accept-encoding"] == "identity"


def test_the_versioned_lock_is_a_valid_plan() -> None:
    version, files = provision.read_plan(DEFAULT_LOCK)

    assert version == "5.35.1"
    assert [f["name"] for f in files] == ["swagger-ui-bundle.js", "swagger-ui.css"]
