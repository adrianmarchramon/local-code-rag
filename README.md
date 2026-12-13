# local-code-rag

Ask questions about a codebase and get answers that cite the file, the symbol and the lines they
come from, without a single line of that code leaving your machine.

![Demo](docs/demo.gif)

## Why

Cloud coding assistants are convenient, but many repositories cannot leave the machine—whether
for client confidentiality, security policy, or simply wanting full control over your own code. I
built this to see how far a genuinely local, CPU-only RAG assistant can go on an ordinary laptop
without giving up verifiable answers: every claim must cite a real file and line range, and
privacy must be proven by tests and packet captures rather than assumed.

## What it does

- **Answers with citations.** Every answer points to the snippets it used: file, symbol and line
  range. When the snippets do not hold the answer, it says so instead of guessing.
- **Understands code.** Python is split along its syntax tree (functions, classes, methods),
  Markdown along its headings, and YAML, TOML, Dockerfiles and Makefiles along their top-level
  blocks. Other languages fall back to blank-line blocks. Nothing is cut at a fixed number of
  characters.
- **Runs on a laptop.** A 7B code model on the CPU: no GPU and no cloud account.
- **Stays local.** Models, index, API and chat UI all run on your machine. At run time nothing
  is sent anywhere, and that is tested (see [Privacy](#privacy)).

## Privacy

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

The details, with every measurement and every download (host, size, time), are in
[docs/decisions.md](docs/decisions.md), section 22.

## How it works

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

- **Indexing** (`make docker-prepare`, then `make docker-reindex` after changes): the repository
  is loaded with its `.gitignore` and the rules in `config/ingest.ignore`, split along syntax,
  embedded with `nomic-embed-text`, and stored in a ChromaDB index on a Docker volume.
- **A question**: the API embeds it, takes the 5 most similar snippets (vector search), builds
  a prompt that only allows answers grounded in them, and streams the model's answer back with
  its citations. The UI sits on the internal network too, plus a second network used only to
  publish its port.

## Quick start (Docker)

**You need:** Linux on x86_64, Docker Engine 28.3.3 or later with Compose 2.24 or later and
buildx, `make` and `git`. About 12 GB of RAM and 25 GB of free disk for Docker.

```sh
git clone <this repository> local-code-rag && cd local-code-rag
make docker-prepare REPO=/absolute/path/to/your/repository
docker compose up
```

Then open <http://127.0.0.1:8501>.

`REPO` is the repository to index, and it must be another one: the script refuses this project's
own directory, a directory inside it or one containing it, because their git-ignored files would
be mounted too. To try it on this project, clone it a second time elsewhere. Quote a path with
spaces: `REPO="/path/with spaces/repo"`.

`make docker-prepare` prints nine numbered steps. It announces each download before it starts,
then:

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
| First preparation (downloads included) | about 14 minutes |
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

## Without Docker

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
`test-docker` run makes its positive control (see Development).

## Design decisions

- **A 7B model, not a 30B one.** `qwen2.5-coder:7b`, with a 16,384-token context set in
  `ollama/Modelfile` (the derived model `qwen2.5-coder-7b-rag`), runs on a laptop CPU. A larger
  model would answer better and would not run where this is meant to run.
- **Code-aware chunks.** For Python, the syntax tree decides where a snippet starts and ends, so
  a citation points to a whole function or class with its lines.
- **Plain vector retrieval, 5 snippets.** BM25, hybrid search and a cross-encoder reranker are
  implemented and measured, and they are off: on the development questions each of them did
  worse than plain vector search somewhere, and the rule fixed before measuring discards any
  mode with a regression.
- **Grounded or silent.** The prompt only allows statements the snippets support; the answer
  cites them, and when they do not hold the answer, it abstains.
- **Evaluate before believing.** Retrieval, generation and RAGAS were each measured against
  questions and references written by hand, with the decision rule fixed before the numbers.

Every decision, with its measurements and the alternatives that lost, is in
[docs/decisions.md](docs/decisions.md).

## Evaluation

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

**What these numbers are not.** They measure agreement with a judge that is the generating
model itself (self-evaluation), a 7B on a CPU, never calibrated against a human. n is 18, so
they describe these 18 questions. Code-generation questions are outside RAGAS, and code mode is
still experimental. Details and provenance: `eval/ragas_report.md` and
[docs/decisions.md](docs/decisions.md), section 21.

## Limits

- Tested on Linux x86_64, CPU only. GPU (a commented block in `compose.yaml`) and arm64 are not
  tested.
- Answers take minutes on a CPU.
- One repository at a time.
- Code mode (generating code) is experimental.
- Each question is answered on its own: the chat does not remember earlier messages.

## What I learned

Measuring before assuming changed almost every design choice. Hybrid search, a cross-encoder
reranker, a larger 14B model, and a wider context window all looked better on paper, yet each
either introduced regressions on the development queries, pushed latency and swap too far, or
showed no measurable gain under pre-registered rules—so simpler vector retrieval with a 7B model
won on evidence. Enforcing real offline privacy also turned out to be much harder than
disconnecting a single client: native telemetry flags, registry contacts during cached builds, UI
IP lookups, and container network boundaries all had to be verified empirically with strace,
tcpdump, and positive controls.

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

## Licence

[MIT](LICENSE)
