# local-code-rag

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue)](pyproject.toml)
[![Ollama 0.34.0](https://img.shields.io/badge/ollama-0.34.0-black)](compose.yaml)
[![Docker Compose](https://img.shields.io/badge/docker-compose-2496ED)](compose.yaml)
[![CPU only](https://img.shields.io/badge/runs%20on-CPU%20only-informational)](#known-limits-and-next-steps)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

**A private code assistant: ask questions about a codebase and get answers that cite the file, the
symbol and the lines they come from, on a laptop's CPU, without a single line of that code leaving
your machine.**

This is not a chat window over a cloud API. It is the whole retrieval-augmented pipeline, built
and measured one phase at a time: syntax-aware chunks, a verified local index, retrieval compared
against hand-written questions, generation that cites its sources or abstains, a RAGAS evaluation
whose decision rule was fixed before the numbers, and a Docker stack whose model and API have no
route to the internet. The model is off the shelf; what this repository adds is the system around
it, and the evidence that it behaves as claimed.

![Demo](docs/demo.gif)

**→ [Read the decision log](docs/decisions.md)**: 24 numbered sections, written as each decision
was made, with the alternatives that lost, the measurements that settled them and the defects
found along the way.

**→ [Read the white paper](docs/white_paper.pdf)** (PDF, 27 pages): the design, the evaluation
and the privacy evidence in one document. Each of its claims is listed with its source in
[docs/white_paper_claims.json](docs/white_paper_claims.json), and `tests/test_white_paper.py`
checks them.

---

## Contents

[Run it in three commands](#run-it-in-three-commands) · [Why this project](#why-this-project) ·
[Architecture](#architecture) · [Privacy](#privacy-and-how-it-is-proven) · [Results](#results) ·
[Design decisions](#design-decisions) · [Run it yourself](#run-it-yourself) ·
[Known limits](#known-limits-and-next-steps) · [What I learned](#what-i-learned) ·
[Phases](#phases) · [Repository layout](#repository-layout)

---

## Run it in three commands

**You need:** Linux on x86_64, Docker Engine 28.3.3 or later with Compose 2.24 or later and
buildx, `make` and `git`. About 12 GB of RAM and 25 GB of free disk for Docker.

```sh
git clone https://github.com/adrianmarchramon/local-code-rag.git && cd local-code-rag
make docker-prepare REPO=/absolute/path/to/your/repository
docker compose up
```

Then open <http://127.0.0.1:8501> and ask about your repository.

> **⏳ The first run is slow, and that is expected.** The preparation downloads about 9.0 GB the
> first time (the Ollama image, the two models and the Python packages) and embeds every chunk
> of your repository on the CPU: about 14 minutes for a five-file repository, 45 min 18 s for a
> clone of this project. After that, `docker compose up` takes seconds and an answer 1 to 3
> minutes. Every step prints a numbered line before it starts, so you can tell where it is.

What the preparation does, step by step, is under [Run it yourself](#run-it-yourself).

---

## Why this project

Cloud coding assistants are convenient, but many repositories cannot leave the machine—whether
for client confidentiality, security policy, or simply wanting full control over your own code. I
built this to see how far a genuinely local, CPU-only RAG assistant can go on an ordinary laptop
without giving up verifiable answers: every claim must cite a real file and line range, and
privacy must be proven by tests and packet captures rather than assumed.

---

## Architecture

![Architecture: the browser, the chat UI, the API, Ollama and the index on one machine; the API, Ollama and the index on an internal Docker network with no route out](docs/images/architecture.png)

<details>
<summary>The same diagram in Mermaid, the source the tests check</summary>

```mermaid
flowchart LR
    subgraph machine["Your machine: nothing leaves it at run time"]
        repo[("Your repository<br/>mounted read-only")]
        browser["Browser<br/>127.0.0.1:8501"]
        subgraph internal["Docker network 'internal': no route out"]
            api["API<br/>FastAPI"]
            ollama["Ollama<br/>qwen2.5-coder-7b-rag<br/>nomic-embed-text"]
            index[("Index volume<br/>ChromaDB")]
        end
        ui["Chat UI<br/>Streamlit"]
    end
    repo -- "indexing: load, code-aware chunks,<br/>embeddings (nomic-embed-text)" --> index
    browser -- "question" --> ui
    ui -- "question / streamed answer" --> api
    api -- "embed the question" --> ollama
    api -- "vector search: top 5 snippets" --> index
    api -- "grounded prompt / answer with citations" --> ollama
```

</details>

The system has two moments, with different rules:

- **Preparation, with network** (`make docker-prepare`, then `make docker-reindex` after
  changes). The images are built and the models downloaded through a network that exists only
  for that step and is removed afterwards. Then the repository is mounted read-only and indexed:
  loaded with its `.gitignore` and the rules in `config/ingest.ignore`, split into chunks
  (Python along its syntax), embedded with `nomic-embed-text`, and stored in a ChromaDB index on a Docker volume.
- **Run time, without network for the model and the API** (`docker compose up`). A question
  goes from the UI to the API, which embeds it, takes the 5 most similar snippets (vector
  search), builds a prompt that only allows answers grounded in them, and streams the model's
  answer back with its citations. The UI sits on the internal network too, plus a second
  network used only to publish its port.

### The stack, and the phase each piece entered

| Concern | Tool | Phase |
|---|---|---|
| Language, environment, dependencies | Python 3.11, uv (one lockfile) | [0](docs/decisions.md#5-stack-decisions) |
| Local models | Ollama 0.34.0: `qwen2.5-coder:7b` (as `qwen2.5-coder-7b-rag`) and `nomic-embed-text` | [0](docs/decisions.md#2-model-choice-and-rationale) |
| Ingestion | A walker that honours `.gitignore` and `config/ingest.ignore` | [1](docs/decisions.md#7-phase-1--ingestion-filtering-steps-13) |
| Chunking | tree-sitter 0.26.1 with tree-sitter-python 0.25.0; heading and block splitters | [2](docs/decisions.md#10-phase-2--syntax-aware-chunking-steps-12) |
| Index | ChromaDB 1.5.9, with a manifest of what it holds | [3](docs/decisions.md#13-phase-3--embeddings-and-indexing-steps-14) |
| Retrieval | Vector search (on); BM25, hybrid fusion and a cross-encoder reranker (measured, off) | [4](docs/decisions.md#15-phase-4--retrieval-steps-14) |
| Generation | A streaming client (`ollama` 0.6.3), a grounded prompt, citations | [5](docs/decisions.md#17-phase-5--grounded-local-generation-steps-15) |
| API and UI | FastAPI 0.165.0 on Uvicorn 0.54.0; Streamlit 1.67.0 | [6](docs/decisions.md#20-phase-6--api-and-ui) |
| Evaluation | RAGAS 0.4.4, judged by the same local model | [7](docs/decisions.md#21-phase-7--ragas-evaluation) |
| Packaging | Docker Compose: an internal network, a read-only mount, a loopback-only UI | [8](docs/decisions.md#22-phase-8--packaging-and-presentation) |

Throughout: `ruff`, `mypy --strict`, and every test under a network guard that blocks and
reports any outside connection a test attempts.

---

## Privacy, and how it is proven

"Local" here means two different things, depending on the moment:

| When | Network | What |
|---|---|---|
| Preparation (`make docker-prepare`) | Yes. Downloads are announced first, and only what is missing is downloaded; every run also connects to the image registries while it builds, even with everything cached | Docker images (Docker Hub, ghcr.io), Python packages (PyPI), the models (Ollama registry) |
| Run time (`docker compose up`) | **No external call** | Your questions, your code, the answers and the logs stay on this machine |

The registry contacts of a cached build were measured, not explained: most likely BuildKit
checking the base images pinned by digest. `docker compose up` never builds or pulls.

How the run-time half is enforced and checked:

- **Ollama and the API have no route out.** They live only on a Docker network created with
  `internal: true`. From inside them, DNS and TCP to the outside fail, while the same probe on a
  normal Docker network succeeds (`tests/test_docker_compose.py`).
- **The repository is mounted read-only**, and only after the temporary network used to
  download the models has been removed.
- **Only the UI is published, and only on `127.0.0.1:8501`.** The API and Ollama are not
  published at all.
- **The UI container does have a route out**: Docker needs one to publish its port. What keeps
  it from using it is configuration, not the network: usage statistics are off, Streamlit's
  IP look-ups are answered locally (`ui/launcher.py`), and the API client ignores proxy
  variables. A capture inside each container's network namespace during a question shows zero
  external packets and no name looked up but `api` and `ollama`.
- **The logs hold no question, answer or code.** The tests look for them in every container's
  log.
- **A hostile environment changes nothing:** proxies injected by Docker, `OLLAMA_HOST`,
  `OPENAI_*`, extra variables in `.env`, and foreign `Host` or `Origin` headers.

### The evidence

A packet capture on the host's Docker bridges, during a start, one question in the UI and a
positive control (Gate 2; aggregates only):

```
packets inside the project's networks         4,252
packets from the stack's containers outside   0
packets to the positive control, 1.1.1.1:443  8, plus 4 to the control container
host multicast (mDNS, WS-Discovery)           45 + 48, from the host's own bridge address
listening TCP sockets with the stack up       loopback only; the stack adds 127.0.0.1:8501
```

Every `make test-docker` run repeats the in-container half: it asks a question and captures
inside each container's network namespace, and the test fails on a single external packet.

**What this proves, and what it does not.** It shows that at run time the model and the API
cannot reach outside, and that in the runs measured no container sent a packet out. It does not
make the UI container unable to: its silence is configuration, tested but not enforced by the
network. It does not cover the preparation, which uses the network by design. And a capture
covers the runs it watched, on one machine.

The details, with every measurement and every download (host, size, time), are in
[docs/decisions.md](docs/decisions.md), section 22.

---

## Results

RAGAS 0.4.4 on 18 hand-written questions about a frozen corpus, with the served configuration
(vector retrieval, 5 snippets). The judge is the same local model, `qwen2.5-coder-7b-rag`.

| Metric | What a low value points to | Value (valid / n) |
|---|---|---|
| context_precision | the useful snippets are not ranked first | 0.620 (18/18) |
| context_recall | what the answer needs did not reach the prompt | 0.889 (18/18) |
| faithfulness | the answer states things the snippets do not support | 0.751 (18/18) |
| answer_relevancy | the answer drifts from the question, or abstains | 0.698 (18/18) |

One variant (8 snippets, a larger budget) was compared against this baseline with a rule fixed
before measuring. The verdict was `no_demonstrated_improvement`, so the variant was not adopted.

**Read them in plain terms.** Retrieval is the stronger half: what the answers need mostly
reaches the prompt (context recall 0.889). Ranking and wording are weaker: the useful snippets
are often not ranked first (0.620), and on average about a quarter of what an answer states was
not judged supported by its snippets (faithfulness 0.751). Relevancy (0.698) also drops whenever
the model abstains, which it is designed to do when the snippets lack the answer.

> **What these numbers are not.** They measure agreement with a judge that is the generating
> model itself (self-evaluation), a 7B on a CPU, never calibrated against a human. n is 18, so
> they describe these 18 questions. Code-generation questions are outside RAGAS, and code mode is
> still experimental. Details and provenance: `eval/ragas_report.md` and
> [docs/decisions.md](docs/decisions.md), section 21.

---

## Design decisions

Every decision is in [docs/decisions.md](docs/decisions.md), dated, with the alternatives that
lost and the measurements that settled it. A selection:

**[A 7B model, not a 30B one](docs/decisions.md#2-model-choice-and-rationale).**
`qwen2.5-coder:7b`, with a 16,384-token context set in `ollama/Modelfile` (the derived model
`qwen2.5-coder-7b-rag`), runs on a laptop CPU. The larger model the plan proposed needs 19 GB for
its weights and does not fit in this laptop's 14.81 GiB of RAM. A 14B model ran, but filled the
swap in a measurement on synthetic repositories, and on the development code questions it was
correct as often as the 7B (1 of 6).

**[Code-aware chunks](docs/decisions.md#10-phase-2--syntax-aware-chunking-steps-12).** Python is
split along its syntax tree (functions, classes, methods), Markdown along its headings, and YAML,
TOML, Dockerfiles and Makefiles along their top-level blocks; other languages fall back to
blank-line blocks. A piece over 1,500 characters is split: a Python definition where a line
starts a statement or clause, a Markdown section at blank lines first. On the evaluated corpus,
33 of 188 Python definitions were over that cap, and 176 of the 658 chunks are pieces of a split.
Otherwise a citation points to a whole function or class with its lines.

**[Exact search, not approximate](docs/decisions.md#14-phase-3--steps-57-and-closure).** The
index's HNSW search was approximate and ranked differently from one process to the next. Each
generation now sets `ef_search` to max(1024, vectors), loading refuses less, and the key test
checks that the top 20 equals an exact nearest-neighbour search.

**[Plain vector retrieval, 5 snippets](docs/decisions.md#16-phase-4--retrieval-steps-57-and-closure).**
BM25, hybrid search and a cross-encoder reranker are implemented and measured, and they are off:
on the development questions each of them did worse than plain vector search somewhere, and the
rule fixed before measuring discards any mode with a regression.

**[Grounded or silent](docs/decisions.md#17-phase-5--grounded-local-generation-steps-15).** The
prompt only allows statements the snippets support; the answer cites them, and when they do not
hold the answer, it abstains. The code checks the citations (each `[n]` must point to a snippet
the model saw), not each statement: RAGAS judged about a quarter of what answers state as not
supported by their snippets (faithfulness 0.751, see [Results](#results)).

**[The rule comes before the numbers](docs/decisions.md#21-phase-7--ragas-evaluation).**
Retrieval, generation and RAGAS were each measured against questions and references written by
hand, and judged by a rule fixed before measuring; the RAGAS protocol was committed before the
first real run. That is why the other retrieval modes and the RAGAS variant are off.

**[A result counts only with its fingerprint](docs/decisions.md#18-phase-5--pipeline-cli-and-the-key-test-steps-68).**
The evaluation freezes a fingerprint of the generation and retrieval code, their settings, the
models' digests, the index and the questions. `make check-fingerprint` compares the current one
with it, part by part, so a change to any of those parts shows. The rest of the code is not part
of it, such as the Ollama client and the embedding and index adapters under `src/indexing/`, and
neither is Ollama's version.

**[Isolation by network, not by promise](docs/decisions.md#22-phase-8--packaging-and-presentation).**
The model and the API sit on a network with `internal: true`. The models arrive through a second
network that exists only while they download, and it is gone before your repository is mounted,
read-only.

**[The UI's IP look-ups are answered locally](docs/decisions.md#20-phase-6--api-and-ui).**
Streamlit looks up its own internal and external IP (a UDP `connect` to `8.8.8.8`, then an IP
echo service). `ui/launcher.py` pre-sets both answers to `127.0.0.1`; traced with `strace`, the
plain recipe made that UDP `connect` and 8 DNS queries, and the launcher none.

**[Proxy variables cannot redirect a client](docs/decisions.md#22-phase-8--packaging-and-presentation).**
Importing the `ollama` package builds a default client that reads proxy and certificate
variables; six hostile environments made the API and every CLI exit before reading their
settings. The project's clients ignore the environment, and the package is imported with those
variables hidden.

---

## Run it yourself

### The preparation, in detail

`REPO` is the repository to index, and it must be another one: the script refuses this project's
own directory, a directory inside it or one containing it, because their git-ignored files would
be mounted too. To try it on this project, clone it a second time elsewhere. Quote a path with
spaces: `REPO="/path/with spaces/repo"`.

Every clone uses the same Compose project, `local-code-rag`, and so the same volumes: a second
clone reuses the downloaded models, and its preparation replaces the index the other one
prepared. Run one stack at a time.

`make docker-prepare` numbers its progress lines by step, from 1 to 9 (steps 6 and 7, mounting
and checking, share one line). It announces each download before it starts, then:

1. builds the two images;
2. downloads the models, through a network that only exists for that step;
3. removes that network;
4. mounts your repository read-only and indexes it.

It writes two lines to `.env`: a comment and the path of your repository. It never removes
volumes or images.

| Download (first preparation only) | Size |
|---|---|
| `ollama/ollama:0.34.0` image | 3.7 GB |
| `qwen2.5-coder:7b` + `nomic-embed-text` | 4.96 GB |
| Python packages, `python:3.11-slim`, uv | about 325 MB |

Times measured on an i7-1355U laptop, CPU only:

| Step | Time |
|---|---|
| First preparation of a five-file repository (downloads included) | about 14 minutes |
| First preparation of a clone of this project (4,315 chunks; the models already downloaded) | 45 min 18 s, of which 30 min 10 s embedding on the CPU: indexing grows with the repository |
| A later preparation | seconds if nothing changed; otherwise every new or changed chunk is embedded on the CPU (417 chunks: 4 min 36 s) |
| `docker compose up` | seconds |
| One answer | 1 to 3 minutes |

### Day to day

| Task | Command |
|---|---|
| Start / stop | `docker compose up` / `docker compose down` (or `make docker-down`) |
| The repository changed | `make docker-reindex` |
| Index another repository | `make docker-prepare REPO=/absolute/path` |
| Check the models' digests | `make docker-digests` |

In the UI's sidebar, **Code language** limits the search to snippets with one language label, in
both modes; `(any)`, the default, searches them all. It does not choose the language of the
answer.

### When something fails

| Symptom | Cause and fix |
|---|---|
| `docker compose up` says no repository is configured | Run `make docker-prepare REPO=...` first: it writes `.env` |
| The API stops with `RESULT: FAIL (exit 35 INDEX_STALE)` in `docker compose logs api` | The repository changed since it was indexed: `make docker-reindex` |
| The preparation stops with exit 22 | Some files cannot be read by the containers' user (UID 10001): make them readable (`chmod a+rX`) and run it again |
| Port 8501 is already in use | Stop what uses it (for example a `make ui` outside Docker) |

At start-up the API logs one warning, `api.docs_unavailable`: the images carry no Swagger UI
files, so `/docs` answers 404 by design. Nothing is missing.

To change which files are indexed, edit `config/ingest.ignore` and run `make docker-prepare`
again: the rules are part of the image.

### Without Docker

The same system runs directly on the host with [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com) 0.34.0:

```sh
make install                                  # .venv from uv.lock
make pull-models models                       # base models, then the derived model
REPO_PATH=/absolute/path/to/repository make index
REPO_PATH=/absolute/path/to/repository make api   # 127.0.0.1:8000
make ui                                       # 127.0.0.1:8501, in another terminal
```

`make help` lists every target. Only `install`, `pull-models`, `provision-reranker`,
`provision-docs-ui`, `docker-prepare` and `test-docker` use the network. They use it to
download, except that every Docker build also connects to the image registries and every
`test-docker` run makes its positive control (see [Development](#development)).

---

## Known limits and next steps

Each of these is recorded, with its evidence, in [docs/decisions.md](docs/decisions.md).

- **Code mode is experimental.** In the key test of golden v2, 8 of 9 code answers parsed, but 1
  of 9 was judged correct. A 14B model, tried on the development questions only, did no better
  than the 7B there (1 of 6 each). A larger local model or other hardware would be the lever.
- **The evaluation grades itself.** The RAGAS judge is the generating model, never calibrated
  against a human, and n is 18.
- **The retrieval holdout was never spent.** Phase 4 closed by the owner's amendment, without
  its key test, so the comparison of retrieval modes rests on the development questions only.
- **The UI container keeps a route out.** A front network without NAT was measured: publishing
  on loopback worked and TCP egress failed, but external DNS still resolved, so it was not
  adopted ([docs/phase8_plan.md](docs/phase8_plan.md), G9). Configuration keeps the UI quiet.
- **Every build contacts the image registries**, even fully cached. Measured, not explained.
- **The index files change on every load.** ChromaDB has no read-only mode: opening a generation
  rewrites its files. Re-measured, the top 10 and the distances were identical after one load
  and after five.
- **CPU only, Linux x86_64.** Answers take minutes on a CPU. GPU (a commented block in
  `compose.yaml`) and arm64 are not tested.
- **One repository at a time.** Each question is answered on its own: the chat does not remember
  earlier messages.
- **No hosted CI.** `make check` and `make test-docker` run locally; nothing runs them on a
  hosted runner.

---

## What I learned

Measuring before assuming changed almost every design choice. Hybrid search, a cross-encoder
reranker, a larger 14B model, and a wider context window all looked better on paper, yet each
either introduced regressions on the development queries, pushed latency and swap too far, or
showed no measurable gain under pre-registered rules—so simpler vector retrieval with a 7B model
won on evidence. Enforcing real offline privacy also turned out to be much harder than
disconnecting a single client: native telemetry flags, registry contacts during cached builds, UI
IP lookups, and container network boundaries all had to be verified empirically with strace,
tcpdump, and positive controls.

---

## Phases

Nine phases, each closed against its Definition of Done. Phase 4 was still open when Phase 5
began; the owner's amendment of its key test closed it that same day. The decision log has the
dates and the evidence.

| Phase | What it built | Done |
|---|---|---|
| 0 | Use case, model, privacy argument, corpus, stack | 2026-11-24 |
| 1 | Ingestion: filters, loader, metadata, languages | 2026-11-25 |
| 2 | Syntax-aware chunking | 2026-11-26 |
| 3 | Embeddings and a verified index | 2026-11-27 |
| 4 | Retrieval: BM25, filters, the reranker, hybrid fusion, the ablation | 2026-12-01, by the owner's amendment of its key test |
| 5 | Grounded generation, its CLI and code mode | 2026-12-03 |
| 6 | The API and the chat UI | 2026-12-04 |
| 7 | The RAGAS evaluation | 2026-12-12 |
| 8 | Packaging and presentation: Docker, this README, the demo | 2026-12-13 |

---

## Repository layout

```
src/ingestion/    # filters, loader and syntax-aware chunking (tree-sitter)
src/indexing/     # embeddings, the ChromaDB store, its manifest, loading and search
src/retrieval/    # vector search; BM25, hybrid fusion and the reranker (off by default)
src/generation/   # the grounded prompt, the answer, its citations and the CLI
src/evaluation/   # retrieval and generation evaluation, the fingerprint, the RAGAS harness
src/api/          # FastAPI: /health, /info, /ask (an NDJSON stream), /index (opt-in)
src/network_guard.py  # blocks and records any outside connection a test attempts
ui/               # the Streamlit chat and its launcher
config/           # ingest.ignore (what is never indexed) and the pin of the API docs' files
ollama/           # the Modelfile of the derived model
docker/           # the Dockerfile, the Compose overrides, prepare.sh
compose.yaml      # the stack: the internal network, the loopback-only UI
tests/            # unit, integration and Docker tests, all under the network guard
scripts/          # provisioning and network audits
eval/             # the evaluation records and the RAGAS report
docs/             # the decision log, the white paper, the demo, the Phase 8 plan and guide, the drafts
project_context/  # the phase briefs the project was built from (never indexed)
```

---

## Development

```sh
make check          # lint, format, mypy --strict, the unit tests (no network, no Docker)
make test-docker    # the images and the Compose stack, in a separate test project
```

`make test-docker` runs everything in its own Compose project (`lcr-test`), with a small
synthetic repository; it never touches your containers, `.env` or index. Its first run
downloads what `make docker-prepare` announces, and every run connects to the image
registries while it builds, as every preparation does. Each run also sends one DNS query for
`example.com` and opens one TCP connection to `1.1.1.1:443` without data, from a throwaway
container: the positive control that proves the egress probes can see a working network.

---

## License

Released under the [MIT](LICENSE) License.
