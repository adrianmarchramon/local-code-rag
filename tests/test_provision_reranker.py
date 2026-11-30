"""Phase 4, Step 3: the reranker provisioning script, against a mock transport (no network).

A synthetic pinned file is "served" by ``httpx.MockTransport``: the Hub answers with a
redirect to its CDN (with a signed query string), like the real one. Every failure mode
must leave no file behind and never follow a redirect off the allowed hosts or off HTTPS.
"""

from __future__ import annotations

import hashlib
import logging
import stat
from collections.abc import Callable
from io import StringIO
from pathlib import Path

import httpx
import pytest

from scripts import provision_reranker as pr
from src.config import RERANK_FILES, PinnedFile
from src.errors import ProvisioningError

BODY = b"synthetic reranker weights\n" * 100
PINNED = PinnedFile("onnx/model.onnx", len(BODY), hashlib.sha256(BODY).hexdigest())
SIGNED = "X-Amz-Signature=SECRETSIGNATURE123"


def _client(handler: Callable[[httpx.Request], httpx.Response], seen: list[str]) -> httpx.Client:
    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return handler(request)

    return httpx.Client(transport=httpx.MockTransport(recording), follow_redirects=False)


def _hub(
    cdn: str = "https://us.aws.cdn.hf.co", body: bytes = BODY
) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": f"{cdn}/blob?{SIGNED}"})
        return httpx.Response(200, content=body)

    return handler


def _provision(
    tmp_path: Path,
    handler: Callable[[httpx.Request], httpx.Response],
    seen: list[str],
    **kw: object,
) -> dict[str, str]:
    with _client(handler, seen) as client:
        return pr.provision(
            tmp_path / "model",
            client=client,
            files=(PINNED,),
            repo="org/model",
            revision="r" * 40,
            **kw,  # type: ignore[arg-type]
        )


def test_a_pinned_file_is_downloaded_through_the_cdn_verified_and_private(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    seen: list[str] = []

    assert _provision(tmp_path, _hub(), seen) == {"onnx/model.onnx": "downloaded"}

    final = tmp_path / "model" / "onnx" / "model.onnx"
    assert final.read_bytes() == BODY
    assert stat.S_IMODE(final.stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "model").stat().st_mode) == 0o700
    assert not list((tmp_path / "model").rglob("*.partial"))
    assert seen[0] == f"https://huggingface.co/org/model/resolve/{'r' * 40}/onnx/model.onnx"
    assert SIGNED not in caplog.text


def test_a_second_run_verifies_and_does_not_download(tmp_path: Path) -> None:
    seen: list[str] = []
    _provision(tmp_path, _hub(), seen)
    again: list[str] = []

    assert _provision(tmp_path, _hub(), again) == {"onnx/model.onnx": "present"}
    assert again == []


@pytest.mark.parametrize(
    ("handler", "match"),
    [
        (_hub(body=BODY[:-1] + b"?"), "sha256"),
        (_hub(body=BODY[:-5]), "B received"),
        (_hub(body=BODY + b"extra"), "more than the pinned"),
        (_hub(cdn="https://evil.example"), "refused to contact https://evil.example"),
        (_hub(cdn="http://us.aws.cdn.hf.co"), "refused to contact http://us.aws.cdn.hf.co"),
        (lambda r: httpx.Response(302, headers={"location": "/again"}), "more than 5 redirects"),
        (lambda r: httpx.Response(404), "HTTP 404"),
        (lambda r: httpx.Response(302), "redirect without a Location"),
    ],
    ids=["hash", "short", "long", "foreign_host", "plain_http", "loop", "status", "no_location"],
)
def test_every_failure_leaves_no_file_behind(
    tmp_path: Path, handler: Callable[[httpx.Request], httpx.Response], match: str
) -> None:
    with pytest.raises(ProvisioningError, match=match):
        _provision(tmp_path, handler, [])

    assert not [p for p in (tmp_path / "model").rglob("*") if p.is_file()]


def test_a_transport_error_is_typed_and_cleaned_up(tmp_path: Path) -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(ProvisioningError, match="ConnectError"):
        _provision(tmp_path, broken, [])


def test_free_space_is_checked_before_any_request(tmp_path: Path) -> None:
    seen: list[str] = []

    with pytest.raises(ProvisioningError, match="not enough free space"):
        _provision(tmp_path, _hub(), seen, disk_free=lambda _: 10)
    assert seen == []


def test_the_dry_run_prints_the_plan_without_network(tmp_path: Path) -> None:
    out = StringIO()

    assert pr.main(["--dry-run", "--dest", str(tmp_path / "m")], stdout=out) == 0

    text = out.getvalue()
    assert "RESULT: DRY RUN" in text
    for pinned in RERANK_FILES:
        assert f"{pinned.path}  {pinned.size} B  sha256 {pinned.sha256}" in text
    assert not (tmp_path / "m").exists()


def test_the_client_ignores_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HF_ENDPOINT", "https://evil.example")
    client = pr.make_client()
    try:
        assert client.trust_env is False
        assert client.follow_redirects is False
        assert "authorization" not in {k.lower() for k in client.headers}
        assert pr.file_url("a/b", "c", "d") == "https://huggingface.co/a/b/resolve/c/d"
    finally:
        client.close()
