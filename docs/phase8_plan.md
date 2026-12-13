# Phase 8 — Packaging and presentation: the approved plan

Approved by the owner on 2026-12-12 ("OK al plan"), after Gate 1. This file records the plan as approved;
what was actually done, measured and changed goes to `docs/decisions.md`, section 22.

Labels: [C] code, [V] documentation, [M] measured, [E] estimate, [H] hypothesis.

## 1. Starting state (verified 2026-12-12, about 12:35 UTC) [M]

| Check | Result |
|---|---|
| Branch, tree, tag | `main`, clean; `phase-7-complete` = `5e419af` |
| `make check` | 2,589 passed, 39 deselected, 1 warning (159 s) |
| `make check-fingerprint` | `8428bafe…` |
| `uv lock --check` | 187 packages |
| `make test-corpus` | 18 passed |
| Corpus | `5c288080…`, clean |
| Verified index | generation `…1fa485b5`, untouched |
| `eval/` | 23 files, sha256 unchanged (not opened) |
| Docker | Engine 29.1.3 (API 1.52), Compose 2.40.3, buildx 0.30.1; no sudo needed; no objects |

## 2. The owner's decisions

Preparation turn (binding): F8-P1 to F8-P9, the Docker installation, the `/docs` amendment (no Swagger files in
images), F8-D and the A3.2 fix (a UI launcher that pre-seeds Streamlit's IP caches).

Gate 1 (2026-12-12):

| ID | Decision |
|---|---|
| G1 | Default policies 1–12 approved with three adjustments: policy 3 (non-root user) applies to `api` and `ui`; the official Ollama image runs as root and is hardened with `cap_drop: ALL` and `no-new-privileges`. The clash between policies 4 and 10 is settled by G5. Policy 11 includes adding `provision-docs-ui` to the Makefile's network header. |
| G2 | One `compose.yaml` at the repository root, so `docker compose up` works literally. The empty `docker/docker-compose.yml` is removed; the Dockerfile and the overrides stay in `docker/`. |
| G3 | The preparation writes a root `.env` (ignored by git and Docker) with one variable: the absolute path of the repository to mount. |
| G4 | Streamlit `server.allowedHosts` = `127.0.0.1` and `localhost` (DNS rebinding), in `.streamlit/config.toml` and in `UI_ENV`, with a test and a probe; recorded in section 20 as a Phase 6 defect. |
| G5 | Ingestion rules are not configurable at run time: edit `config/ingest.ignore` and run the preparation again (it rebuilds the image). |
| G6 | README figures beyond the RAGAS table (downloads, disk, RAM, time per answer, code mode) are allowed, each measured, tied to its source and tested. |
| G7 | In the assistant's tests, the models are downloaded once into the test project's volume and kept until the closure. |
| G8 | The repository carries a small GIF (at most 5 MB); the video is for promotion, hosted by the owner, and the README does not link it. The assistant still writes the video script (`docs/video_script.md`). |
| G9 | Measure, in B1, a front network without NAT (`enable_ip_masquerade=false`); adopt it if loopback publishing works and egress fails. |
| G10 | The `api` container runs as UID 10001; the preparation fails, with a fixed message and a count, if any file is unreadable. |
| G11 | New loader flag `--fail-on-unreadable` (new exit code 22) in `src/ingestion/loader.py`, which is outside the fingerprint. |
| D2 | Pytest marker `docker` and `make test-docker`, outside `make check` and `make test-integration`; YAML in tests through the locked PyYAML behind a typed boundary; `no-new-privileges` and `cap_drop: ALL` on the three services, `read_only` with `tmpfs` (`HOME`, `/tmp`) on `api` and `ui`; UID 10001; this file; one OK for the closed list of downloads (section 6). |
| T1–T3 | The owner's motivation, learnings and the two-minute reviewer: later; `TODO(user)` until then. |

### The default policies (approved with G1)

1. Images pinned by digest (`python:3.11-slim`, `ollama/ollama:0.34.0`, `ghcr.io/astral-sh/uv:0.13.9`); never `latest`.
2. `.dockerignore` as an allow-list (`src/`, `ui/`, `config/`, `.streamlit/`, `pyproject.toml`, `uv.lock`), tested with sentinels.
3. Non-root fixed UID in `api` and `ui`; volumes owned by it; repository read-only; explicit `REPO_PATH`, `VECTOR_STORE_DIR`, `HOME`.
4. Compose passes a closed list of environment variables; a test fails on any other.
5. Health checks read the `/health` body with the Python standard library; `service_healthy`; bounded restarts.
6. `OLLAMA_NO_CLOUD=1`; Ollama unpublished; `pull` and `create` only in the preparation, with temporary egress.
7. Model digests compared after provisioning (`dae161e2`, `0a109f42`, `e8af2b09`): a warning, not a failure.
8. The demo index is built inside the container, in its volume; `/index` off; the host's `data/vector_store` is never mounted.
9. Tests tie the README to the code and to the report.
10. Declared scope: tested on Linux x86_64 with CPU; arm64 and GPU untested (GPU block commented).
11. Network targets declared in the Makefile header; every download logged in section 22; no target runs `compose down -v`.
12. A checklist before publishing screenshots, the GIF or the video.

## 3. Findings (Phase I)

H1–H12 were found while the prompt was prepared and are confirmed with file and line; H13–H25 were added in
Phase I. The ones that shape the design:

- H2: installed sets on Linux/x86_64/3.11 are 124 packages (`api`) and 36 (`ui`, `--only-group`); none of `ragas`, `openai`, `langchain*` [M].
- H3/H4: Streamlit's IP caches count as cached only when not `None`; `server.allowedHosts` empty admits any `Host`, and the websocket accepts `Origin == Host`.
- H5/H24 (G10, G11): the loader turns unreadable files into discards and exits 0.
- H11: Chroma rewrites a generation on open; serving while another process builds is unsupported, so reindexing stops the API.
- H13: the API loads and chunks `REPO_PATH` on every start (drift check), so the repository stays mounted read-only at run time.
- H15/H16: Compose reads `.env` from the project directory and builds missing images when a service has `build:`; the run-time compose has no `build:` and uses `pull_policy: never`.
- H17: the official Ollama image runs as root.
- H22 (G9): under F8-P2 the UI keeps egress through the front network.
- H23: `read_only` containers may need `tmpfs` for `HOME` and `/tmp` [H].

## 4. Blocks

| Block | Deliverable | Done when |
|---|---|---|
| B1 | Networks measured (A3.4, G9) and digests read | F8-P2 holds, with a positive control; otherwise stop |
| B2 | UI launcher, `allowedHosts`, tests and probes (host only) | hostile probes rejected with no outbound attempt |
| B3 | `docker/Dockerfile` (targets `api`, `ui`) and `.dockerignore` | context, every layer and the package sets verified |
| B4 | `compose.yaml`, `docker/compose.build.yml`, `docker/compose.provision.yml`, `docker-*` targets, loader flag | starts on a synthetic repository; `up` downloads and builds nothing |
| B5 | Static compose tests in `make check`; `docker` tests; privacy evidence (criterion 5) | criterion 5 covered in the test project |
| B6 | README and Mermaid diagram, `tests/test_readme.py` | every claim tied to code, report or a check |
| B7 | `docs/video_script.md`, `docs/post_draft.md`, `docs/publication_checklist.md`, `docs/phase8_owner_guide.md` | the owner can run Gate 2 with them alone |
| Gate 2 | The owner's from-scratch test, network capture, demo, video, two-minute check | the owner's aggregates |
| B8 | Section 22, section 20 (Phase 6 defects), closure battery, report | DoD 1–7 with evidence |

Critical path: B1 → B3 → B4 → B5 → B6 → B7 → Gate 2 → B8. B2 runs while B1 waits.

The preparation target, in order: preflight; announce every download with its size; build; only if a model
is missing, give `ollama` egress through a provisioning override and reuse `make pull-models` and
`make models` with `OLLAMA_CLI` pointing at the container; remove the egress and check that no container is
left on it; only then mount the repository; fail on `unreadable` discards; index; compare digests (a warning).
Invariant: no container reads the user's code while any container has egress.

Assistant's Docker work happens in its own projects (`lcr-b1`, `lcr-test`) on synthetic repositories; the
test UI publishes on `127.0.0.1:18501` through a test-only override, so it never collides with the owner's.

## 5. Traceability

| Requirement | Block | Evidence |
|---|---|---|
| DoD 1 (clean clone, preparation, `up`) | B4, B5, Gate 2 | `docker` test of a healthy start; the owner's from-scratch run |
| DoD 2–3 (diagram, README) | B6 | `tests/test_readme.py` |
| DoD 4–5 (video, post) | B7, Gate 2 | script and draft; the owner records and publishes |
| DoD 6 (polish) | B6–B8 | link tests; the owner's from-scratch run |
| DoD 7 (key test) | Gate 2 | the two-minute check |
| F8-P1, P4, P8 (policies 6–8) | B4 | `docker-prepare`; models volume; digest check |
| F8-P2, A3.4, G9 | B1, B4, B5 | B1 table; static compose tests; criterion 5b |
| F8-P3, policies 1–3 | B3 | context and layer tests |
| F8-P5, P8 | Gate 2 | the owner's aggregates |
| F8-P6, P7 | B7 | script in English |
| F8-P9 | B1–B5 | projects `lcr-*`, synthetic repositories |
| `/docs` amendment | B3, B5 | no Swagger files in layers; `/docs` 404 in the container |
| F8-D | B4, B6, B7 | GPU block test; Mermaid; `docs/` |
| A3.2, G4 | B2 | launcher tests; `strace` probes |
| Policies 4, 5, 11 | B4, B5 | static compose and Makefile tests |
| Policies 9, 10, 12 | B6, B7 | `tests/test_readme.py`; checklist |
| Criterion 5a–i | B2–B5, Gate 2, B8 | guard, network failures with a positive control, owner's capture, layers, `ss`, hostile environment, telemetry, network log |

## 6. Downloads (closed list, one OK)

| Artifact | Host | Size | Version or digest | Who, when |
|---|---|---|---|---|
| Image metadata | registry-1.docker.io, ghcr.io | KB | — | assistant, B1 |
| `python:3.11-slim` amd64 | Docker Hub | 45.6 MB [M] | index `70328419…` (2026-11-28) | assistant B1; owner Gate 2 |
| uv 0.13.9 | ghcr.io | about 20 MB [E] | read in B1 | assistant B3; owner Gate 2 |
| `api` wheels | pypi.org, files.pythonhosted.org | about 140 MB [M] | `uv.lock` | assistant B3; owner Gate 2 |
| `ui` wheels | same | about 118 MB [M], partly shared | `uv.lock` | same |
| `ollama/ollama:0.34.0` amd64 | Docker Hub | 3,703 MB [M] | index `684d8674…` | assistant B4; owner Gate 2 |
| `qwen2.5-coder:7b` | registry.ollama.ai | 4,683 MB [M] | `dae161e2…` | assistant B4 once (G7); owner Gate 2 |
| `nomic-embed-text` | registry.ollama.ai | 274 MB [M] | `0a109f42…` | same |
| Positive controls | DNS for `example.com`, TCP to 1.1.1.1:443 | 2 packets, no data | — | assistant, B1 and B5 |

About 9.0 GB in total for each side [E]. Anything outside this list, a version or digest less than 14 days
old, or a size that deviates, is a stop.

## 7. README claims

| Claim | Source | Check |
|---|---|---|
| Model `qwen2.5-coder-7b-rag`, `num_ctx` 16384 | `src/config.py`, `ollama/Modelfile` | test |
| Embeddings `nomic-embed-text` | `src/config.py` | test |
| Vector retrieval, 5 chunks (`DEFAULT_RERANK_TOP_N`, never the 20 of `DEFAULT_RETRIEVE_TOP_K`) | `src/config.py` | test |
| BM25, hybrid and reranker implemented, off by default | section 16 | the diagram never shows them active |
| 7B, not 30B | section 2 | anchor test |
| Code-aware chunking | sections 10–11 | anchor test |
| Evaluation: verdict and the four-metric table, n, NaN, protocol hash, model and judge, corpus | `eval/ragas_report.md` (only those two parts), section 21 | restricted parser; failure messages without content |
| No external call at run time | B5 evidence, section 22 | assistant's check |
| Ports bound to `127.0.0.1` only | `compose.yaml` | static test |
| Requirements (Engine ≥ 28.3.3, disk, RAM), downloads, time per answer, code mode | B4 measurements, sections 19–20 | test against their source (G6) |
| Make targets, services and links | `Makefile`, `compose.yaml`, files | test |
| Tested on Linux x86_64 CPU; GPU and arm64 untested | B4–B5 | text and GPU block test |
| MIT licence | `LICENSE` | test |
| Motivation and learnings | the owner (T1, T2) | `TODO(user)` until written |

## 8. Amendments after approval

| Date | What | Decided by |
|---|---|---|
| 2026-12-12 | G9 not adopted. Measured in B1: with a front network without NAT, publishing on loopback works and TCP egress fails, but external DNS still resolves (Docker forwards it from the host). F8-P2 stays as it is: the UI keeps a route out, and the guarantee is configuration, the launcher and the capture. The README never claims that no container can leave | the owner, after B1 |
| 2026-12-12 | H26: `python -m src.api` reports the recorded start-up code instead of Uvicorn's 3 (a Phase 6 defect, fixed in B4) | the owner's OK |
| 2026-12-12 | H27: in Docker, the API and the UI get explicit empty proxy variables. On the host, a SOCKS `ALL_PROXY` still stops the CLIs at import time (Phase 3 code) | B5; the host side waits for the owner |
| 2026-12-12 | The Ollama CLI is pinned to `127.0.0.1:11434`; the preparation exports the configured repository path; the egress check covers the provisioning network, `ollama` and `api` (docs/decisions.md, 22.2) | B4–B5 |
| 2026-12-13 | H27 on the host: `src/ollama_client.py` imports `ollama` with the variables its unused default client reads hidden, then restores them. It covers SOCKS and malformed proxies, a missing `SSL_CERT_FILE` and a malformed `OLLAMA_HOST` (docs/decisions.md, 22.2) | the owner's OK, at Gate 2 |
