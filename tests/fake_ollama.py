"""A fake Ollama on loopback for hermetic tests (Phase 7): no model, stdlib only.

Not a test module (pytest does not collect it). It implements just what the project's clients
use: ``GET /api/version``, ``GET /api/tags``, ``POST /api/show``, ``POST /api/generate``
(streamed NDJSON or one object; when ``format`` holds a JSON schema the answer is a valid
instance of it, built by :func:`instance_from_schema`) and ``POST /api/embed`` (deterministic
vectors). Every call is recorded (path, prompt size, whether a schema was sent, inputs), so a
test can count the judge's calls per metric and measure their prompts.

``behaviour`` changes the generate answers: ``ok``, ``malformed`` (not JSON), ``schema`` (JSON that
breaks the schema), ``cut`` (``done_reason`` ``length``) or ``slow`` (sleeps ``delay_s`` first).
"""

from __future__ import annotations

import hashlib
import http.server
import json
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

MODEL = "qwen2.5-coder-7b-rag:latest"
EMBEDDER = "nomic-embed-text:latest"
DIGEST = "e8af2b09" + "0" * 56
EMBED_DIGEST = "0a109f42" + "0" * 56


def instance_from_schema(schema: Mapping[str, Any], defs: Mapping[str, Any] | None = None) -> Any:
    """A minimal valid instance of a JSON schema (objects, arrays, scalars, refs, enums)."""
    defs = schema.get("$defs", {}) if defs is None else defs
    if "$ref" in schema:
        return instance_from_schema(defs[str(schema["$ref"]).rsplit("/", 1)[-1]], defs)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"]
            return instance_from_schema(options[0], defs)
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        return {k: instance_from_schema(v, defs) for k, v in schema.get("properties", {}).items()}
    if kind == "array":
        return [instance_from_schema(schema.get("items", {"type": "string"}), defs)]
    return {"string": "x", "integer": 1, "number": 1.0, "boolean": True}.get(str(kind), "x")


def _vector(text: str, dimension: int) -> list[float]:
    """A deterministic, non-zero vector of ``dimension`` floats for ``text``."""
    seed = hashlib.sha256(text.encode()).digest()
    return [(seed[i % len(seed)] + 1) / 256 for i in range(dimension)]


@dataclass(frozen=True)
class FakeCall:
    path: str
    model: str | None
    prompt_chars: int
    schema_sent: bool
    inputs: tuple[str, ...] = ()
    truncate: object = None


@dataclass
class FakeOllama:
    behaviour: str = "ok"
    delay_s: float = 0.0
    num_ctx: int = 16384
    dimension: int = 768  # nomic-embed-text
    digest: str = DIGEST
    calls: list[FakeCall] = field(default_factory=list)
    _server: http.server.ThreadingHTTPServer | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        port = self._server.server_address[1]
        return f"http://127.0.0.1:{port}"

    def generate_calls(self) -> list[FakeCall]:
        return [c for c in self.calls if c.path == "/api/generate"]

    def __enter__(self) -> FakeOllama:
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:  # silent: never print
                pass

            def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/api/version":
                    self._send(200, b'{"version": "0.34.0"}')
                elif self.path == "/api/tags":
                    models = [
                        {
                            "name": MODEL,
                            "model": MODEL,
                            "digest": fake.digest,
                            "size": 4_680_000_000,
                        },
                        {
                            "name": EMBEDDER,
                            "model": EMBEDDER,
                            "digest": EMBED_DIGEST,
                            "size": 274_000_000,
                        },
                    ]
                    self._send(200, json.dumps({"models": models}).encode())
                else:
                    self._send(404, b'{"error": "not found"}')

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
                if self.path == "/api/show" and str(body.get("model", "")).startswith("nomic"):
                    reply = {  # the embedder's own card, as its recipe expects (Phase 3)
                        "parameters": "",
                        "model_info": {
                            "general.architecture": "nomic-bert",
                            "nomic-bert.context_length": 2048,
                            "nomic-bert.embedding_length": fake.dimension,
                        },
                        "details": {"parent_model": "", "family": "nomic-bert"},
                        "capabilities": ["embedding"],
                    }
                    self._send(200, json.dumps(reply).encode())
                elif self.path == "/api/show":
                    reply = {
                        "parameters": f"num_ctx {fake.num_ctx}",
                        "model_info": {
                            "general.architecture": "qwen2",
                            "qwen2.context_length": 32768,
                        },
                        "details": {"parent_model": "", "family": "qwen2"},
                        "capabilities": ["completion"],
                    }
                    self._send(200, json.dumps(reply).encode())
                elif self.path == "/api/embed":
                    inputs = [str(x) for x in body.get("input", [])]
                    fake.calls.append(
                        FakeCall(
                            self.path,
                            body.get("model"),
                            0,
                            False,
                            tuple(inputs),
                            body.get("truncate"),
                        )
                    )
                    vectors = [_vector(x, fake.dimension) for x in inputs]
                    self._send(
                        200,
                        json.dumps({"model": body.get("model"), "embeddings": vectors}).encode(),
                    )
                elif self.path == "/api/generate":
                    self._generate(body)
                else:
                    self._send(404, b'{"error": "not found"}')

            def _generate(self, body: Mapping[str, Any]) -> None:
                schema = body.get("format")
                prompt = str(body.get("prompt", ""))
                fake.calls.append(
                    FakeCall(
                        "/api/generate", body.get("model"), len(prompt), isinstance(schema, dict)
                    )
                )
                if fake.behaviour == "slow":
                    time.sleep(fake.delay_s)
                if fake.behaviour == "malformed":
                    text = "not json at all"
                elif fake.behaviour == "schema":
                    text = json.dumps({"unexpected": True})
                elif isinstance(schema, dict):
                    text = json.dumps(instance_from_schema(schema))
                else:
                    text = "ok"
                done_reason = "length" if fake.behaviour == "cut" else "stop"
                final = {
                    "done": True,
                    "done_reason": done_reason,
                    "prompt_eval_count": max(1, len(prompt) // 4),
                    "prompt_eval_cached_count": 0,
                    "eval_count": max(1, len(text) // 4),
                    "total_duration": 1_000_000,
                    "load_duration": 0,
                    "prompt_eval_duration": 500_000,
                    "eval_duration": 500_000,
                }
                if body.get("stream", True):
                    lines = [{"response": text, "done": False}, {"response": "", **final}]
                    payload = b"".join(json.dumps(o).encode() + b"\n" for o in lines)
                    self._send(200, payload, "application/x-ndjson")
                else:
                    self._send(200, json.dumps({"response": text, **final}).encode())

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True  # a slow answer never holds the shutdown
        self._server.block_on_close = False
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
