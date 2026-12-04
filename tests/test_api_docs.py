"""Phase 6, DoD 3: the self-hosted ``/docs`` (fake Swagger UI files; never provisioned ones).

Served only from this origin: the page references nothing absolute, every reference resolves
here with its content type, the CSP admits no other origin, ``validatorUrl`` is null, a missing
or altered file means 404 (never a CDN), ReDoc is off and the surface checks still apply.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from api_support import PacedLLM, make_app, running
from synthetic_generation_repo import IndexedRepo, index_repo
from test_no_external_urls import find_external_urls

from src.api import docs_ui
from src.logging_config import configure_logging

BUNDLE = b"/* fake bundle */ window.SwaggerUIBundle = function () {};\n"
CSS = b"/* fake css */ body { margin: 0 }\n"


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    yield from index_repo(tmp_path, monkeypatch)


def _assets(tmp_path: Path, bundle: bytes = BUNDLE, css: bytes = CSS) -> tuple[Path, Path]:
    """A fake lock pinning BUNDLE and CSS, and the files written as ``bundle`` and ``css``."""
    root = tmp_path / "docs-ui"
    version = root / "9.9.9"
    version.mkdir(parents=True)
    pinned = {"swagger-ui-bundle.js": BUNDLE, "swagger-ui.css": CSS}
    types = {
        "swagger-ui-bundle.js": "text/javascript; charset=utf-8",
        "swagger-ui.css": "text/css; charset=utf-8",
    }
    lock = {
        "format": "local-code-rag/docs-ui-lock",
        "version": 1,
        "package": "swagger-ui-dist",
        "package_version": "9.9.9",
        "host": "cdn.jsdelivr.net",
        "files": [
            {
                "name": name,
                "url": f"https://cdn.jsdelivr.net/npm/swagger-ui-dist@9.9.9/{name}",
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "content_type": types[name],
            }
            for name, data in pinned.items()
        ],
    }
    (version / "swagger-ui-bundle.js").write_bytes(bundle)
    (version / "swagger-ui.css").write_bytes(css)
    lock_path = tmp_path / "docs_ui.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    return lock_path, root


class _Refs(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.refs += [v for k, v in attrs if k in {"src", "href"} and v is not None]


def _app(indexed: IndexedRepo, tmp_path: Path, **kwargs: bytes) -> Any:
    lock, root = _assets(tmp_path, **kwargs)
    return make_app(indexed, PacedLLM(), docs_lock=lock, docs_root=root)


@pytest.mark.anyio
async def test_docs_is_served_from_this_origin_only(indexed: IndexedRepo, tmp_path: Path) -> None:
    async with running(_app(indexed, tmp_path)) as client:
        page = await client.get("/docs")
        parser = _Refs()
        parser.feed(page.text)
        resources = {ref: await client.get(ref) for ref in parser.refs}
        init = await client.get("/docs/static/init.js")

    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "://" not in page.text
    assert (
        find_external_urls(f"HTML = {docs_ui.DOCS_HTML!r}\nJS = {docs_ui.INIT_JS!r}\n", "served")
        == []
    )
    assert sorted(parser.refs) == sorted(f"/docs/static/{n}" for n in docs_ui.SERVED)
    expected_types = {
        "/docs/static/swagger-ui-bundle.js": "text/javascript",
        "/docs/static/swagger-ui.css": "text/css",
        "/docs/static/init.js": "text/javascript",
        "/docs/static/favicon.png": "image/png",
    }
    for ref, response in resources.items():
        assert response.status_code == 200, ref
        assert response.headers["content-type"].startswith(expected_types[ref])
    assert resources["/docs/static/swagger-ui-bundle.js"].content == BUNDLE
    assert resources["/docs/static/favicon.png"].content.startswith(b"\x89PNG")
    assert 'url: "/openapi.json"' in init.text
    assert "validatorUrl: null" in init.text
    assert "queryConfigEnabled: false" in init.text
    assert "oauth2" not in (page.text + init.text).lower()


@pytest.mark.anyio
async def test_every_docs_response_carries_a_csp_without_other_origins(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    async with running(_app(indexed, tmp_path)) as client:
        responses = [
            await client.get(p) for p in ("/docs", *(f"/docs/static/{n}" for n in docs_ui.SERVED))
        ]

    for response in responses:
        csp = response.headers["content-security-policy"]
        assert csp == docs_ui.CSP
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"
    sources = re.findall(r"[a-z-]+-src ([^;]+)", docs_ui.CSP)
    assert sources
    for value in sources:
        assert "http" not in value
        assert "*" not in value
        assert "unsafe-eval" not in value
        assert "unsafe-inline" not in value  # strict unless the owner's A7 shows /docs broken
    assert "default-src 'none'" in docs_ui.CSP


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [({"bundle": BUNDLE[:-2] + b"X\n"}, "mismatch"), ({"css": CSS + b"/* more */"}, "mismatch")],
)
@pytest.mark.anyio
async def test_an_altered_file_means_no_docs_and_never_a_cdn(
    indexed: IndexedRepo, tmp_path: Path, kwargs: dict[str, bytes], reason: str
) -> None:
    sink = io.StringIO()
    configure_logging(logging.INFO, stream=sink)
    try:
        async with running(_app(indexed, tmp_path, **kwargs)) as client:
            responses = [
                await client.get(p)
                for p in ("/docs", *(f"/docs/static/{n}" for n in docs_ui.SERVED))
            ]
    finally:
        configure_logging()

    assert all(r.status_code == 404 for r in responses)
    assert all(r.json()["code"] == "NOT_FOUND" for r in responses)
    assert not any("cdn" in r.text or "jsdelivr" in r.text for r in responses)
    events = [json.loads(line) for line in sink.getvalue().splitlines()]
    (warning,) = [e for e in events if e["event"] == "api.docs_unavailable"]
    assert warning["reason"] == reason
    assert str(tmp_path) not in sink.getvalue()  # no system path in the start-up log


@pytest.mark.anyio
async def test_missing_files_mean_no_docs(indexed: IndexedRepo, tmp_path: Path) -> None:
    lock, root = _assets(tmp_path)
    (root / "9.9.9" / "swagger-ui.css").unlink()
    async with running(make_app(indexed, PacedLLM(), docs_lock=lock, docs_root=root)) as client:
        assert (await client.get("/docs")).status_code == 404
        assert (await client.get("/docs/static/swagger-ui-bundle.js")).status_code == 404


@pytest.mark.anyio
async def test_files_are_verified_at_start_up_and_served_from_memory(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    lock, root = _assets(tmp_path)
    async with running(make_app(indexed, PacedLLM(), docs_lock=lock, docs_root=root)) as client:
        (root / "9.9.9" / "swagger-ui-bundle.js").write_bytes(b"tampered after start-up")
        served = await client.get("/docs/static/swagger-ui-bundle.js")

    assert served.content == BUNDLE


@pytest.mark.anyio
async def test_only_the_closed_list_is_served_and_redoc_stays_off(
    indexed: IndexedRepo, tmp_path: Path
) -> None:
    async with running(_app(indexed, tmp_path)) as client:
        others = [
            await client.get(p)
            for p in (
                "/docs/static/other.js",
                "/docs/static/../../config/docs_ui.json",
                "/docs/static/",
                "/docs/oauth2-redirect",
                "/redoc",
            )
        ]
        schema = await client.get("/openapi.json")
        posted = await client.post("/docs", json={})

    assert [r.status_code for r in others] == [404] * 5
    assert schema.status_code == 200
    assert posted.status_code == 405  # GET only


@pytest.mark.anyio
async def test_docs_keeps_the_host_and_origin_checks(indexed: IndexedRepo, tmp_path: Path) -> None:
    async with running(_app(indexed, tmp_path)) as client:
        foreign_host = await client.get("/docs", headers={"host": "evil.example"})
        foreign_origin = await client.get("/docs", headers={"origin": "https://evil.example"})
        same_origin = await client.get("/health", headers={"origin": "http://127.0.0.1:8000"})
        try_it_out = await client.get("/info", headers={"origin": "http://127.0.0.1:8000"})

    assert foreign_host.status_code == 400
    assert foreign_origin.status_code == 403
    assert (same_origin.status_code, try_it_out.status_code) == (200, 200)


def test_the_versioned_lock_pins_the_owner_approved_files() -> None:
    lock = docs_ui.read_lock(docs_ui.DEFAULT_LOCK)

    assert lock.version == "5.35.1"
    assert {f.name: (f.size, f.sha256[:8]) for f in lock.files} == {
        "swagger-ui-bundle.js": (1_732_839, "d0e0bee9"),
        "swagger-ui.css": (187_956, "5ed08757"),
    }


def test_a_malformed_lock_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / "lock.json"
    bad.write_text(json.dumps({"format": "x", "files": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="lock"):
        docs_ui.read_lock(bad)
    assert docs_ui.load_configured_assets(bad, tmp_path) is None
