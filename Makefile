# Common developer commands for local-code-rag.
#
# Network policy: only these targets may reach the network (to download, except where noted):
#   install             PyPI (first sync)
#   pull-models         the Ollama registry
#   provision-reranker  Hugging Face (Phase 4)
#   provision-docs-ui   cdn.jsdelivr.net (Phase 6)
#   docker-prepare      Docker Hub, ghcr.io, PyPI and the Ollama registry (Phase 8). It downloads
#                       only what is missing, but every build also contacts the image registries
#                       (measured, docs/decisions.md 22.3); Ollama's route out exists only while
#                       it pulls the models
#   test-docker         the same as docker-prepare, plus one positive control per run (one DNS
#                       query and one TCP connection, without data)
# Every other target runs uv with --offline, so it can never download anything
# behind your back; if .venv is missing or stale, it fails and tells you to run
# `make install`. No target removes Docker volumes or images (never `down -v` or `prune`).

UV     ?= uv
UV_RUN := $(UV) run --locked --offline

# Phase 4: onnxruntime (a chromadb dependency, and the reranker runtime) uploads telemetry from
# native code unless this is set before it is imported; the Python network guard cannot see it.
# This is an extra layer: the real control is src/retrieval/ort_loader.py, which forces it.
export ORT_DISABLE_TELEMETRY := 1
# Phase 7: RAGAS sends usage analytics by default (measured); this turns them off for every
# target. The evaluation also sets it itself, before it imports ragas.
export RAGAS_DO_NOT_TRACK := true

.DEFAULT_GOAL := help
.PHONY: help install hooks lint format format-check typecheck test test-integration check test-docker

help: ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-18s %s\n", $$1, $$2}'

install: ## Create/refresh .venv exactly from uv.lock (network: PyPI, only when packages are missing)
	@# umask 022: no group-writable files in .venv (nltk refuses such data directories).
	umask 022 && $(UV) sync --locked

hooks: ## Install the git pre-commit hook (local ruff hooks, no network)
	$(UV_RUN) pre-commit install

lint: ## Lint with ruff
	$(UV_RUN) ruff check .

format: ## Format code and apply safe lint fixes
	$(UV_RUN) ruff format .
	$(UV_RUN) ruff check --fix .

format-check: ## Fail if any file is not formatted
	$(UV_RUN) ruff format --check .

typecheck: ## Static type check (mypy --strict)
	$(UV_RUN) mypy

test: ## Unit tests (integration tests excluded)
	$(UV_RUN) pytest

test-integration: ## Integration tests (need local Ollama and the configured models)
	$(UV_RUN) pytest -m integration --ignore=tests/test_indexing_corpus_integration.py

check: lint format-check typecheck test ## Run all quality gates

# Phase 8: tests marked `docker` build and run the images in their own Compose project
# (lcr-test) on synthetic repositories. The first run downloads the base images, the Python
# packages and the models (see the network header and docs/decisions.md, 22); never part of
# `make check` or `make test-integration`.
test-docker: ## Docker tests in the lcr-test project (needs Docker; first run downloads, see README)
	$(UV_RUN) pytest -m docker

# --- Local inference (Phase 0, Step 4) ---------------------------------------------------
.PHONY: verify-local
verify-local: ## Verify local generation + embeddings under the network guard (needs Ollama + models)
	$(UV_RUN) python -m src.health_check

# --- Ingestion (Phase 1, Step 4) ---------------------------------------------------------
# Read-only and offline: loads REPO_PATH (or --repo) and prints what was kept and why.
# Examples: make ingest INGEST_FLAGS="--list"; make ingest INGEST_FLAGS="--json --repo /path"
INGEST_FLAGS ?=
.PHONY: ingest
ingest: ## Load REPO_PATH with the Phase 1 filters and print the report (offline, read-only)
	$(UV_RUN) python -m src.ingestion.loader $(INGEST_FLAGS)

# --- Chunking (Phase 2, Step 6) --------------------------------------------------------
# Read-only and offline: loads REPO_PATH (or --repo), chunks it and prints the report.
# --list prints symbols and --show prints file content: run them in your own terminal.
# Examples: make chunk CHUNK_FLAGS="--json"; make chunk CHUNK_FLAGS="--show src/app.py"
CHUNK_FLAGS ?=
.PHONY: chunk
chunk: ## Chunk REPO_PATH with the Phase 2 strategies and print the report (offline, read-only)
	$(UV_RUN) python -m src.ingestion.chunker $(CHUNK_FLAGS)

# --- Vector index (Phase 3, Step 4) ----------------------------------------------------
# Loads and chunks REPO_PATH (or --repo), embeds with the local model (needs Ollama; loopback
# only, under the network guard) and atomically activates a new index in VECTOR_STORE_DIR.
# Unchanged nodes reuse their stored vectors. Prints counts, digests and paths, never code.
# Examples: make index; make index INDEX_FLAGS="--json"; make index INDEX_FLAGS="--repo /path"
INDEX_FLAGS ?=
.PHONY: index
index: ## Build or refresh the vector index of REPO_PATH (needs local Ollama; no search)
	$(UV_RUN) python -m src.indexing.build_index $(INDEX_FLAGS)

# --- Search and retrieval evaluation (Phase 3, Steps 5-6) -----------------------------------
# Both load the verified index (never re-index) and refuse a stale or incompatible one. The
# recipes start with @ so make never echoes your query. `search --show` and `eval-retrieval
# --review-dir` print code: run them in your own terminal. Since Phase 5 (Steps 6-8) the query
# is read from stdin ONLY: in SEARCH_FLAGS the shell would run its backticks (docs section 18).
# Examples: printf '%s\n' 'how are tokens checked?' | make search SEARCH_FLAGS='--top-k 5'
#           make eval-retrieval EVAL_FLAGS="--json"
SEARCH_FLAGS ?=
EVAL_FLAGS ?=
.PHONY: search eval-retrieval
search: ## Search the verified index (needs local Ollama; code only with --show)
	@$(UV_RUN) python -m src.indexing.search - $(SEARCH_FLAGS)

eval-retrieval: ## Evaluate retrieval on eval/retrieval_golden.json (ranks by ID; needs Ollama)
	@$(UV_RUN) python -m src.evaluation.retrieval $(EVAL_FLAGS)

# --- Golden v2 (Phase 4, Step 1) ---------------------------------------------------------
# Validates the owner's v2 file against the repository's chunks and prints counts and quotas
# only: no query text, no index, no Ollama. Its v2 baseline is written by eval-retrieval:
#   make eval-retrieval EVAL_FLAGS="--golden eval/retrieval_golden_v2.json --split all \
#        --write-baseline eval/retrieval_baseline_v2.json"   (owner's OK; never overwritten)
GOLDEN_V2 ?= eval/retrieval_golden_v2.json
.PHONY: golden-check
golden-check: ## Validate the v2 golden file: counts and quotas only (offline; no index, no Ollama)
	@$(UV_RUN) python -m src.evaluation.retrieval --golden $(GOLDEN_V2) --check-only

# --- Generation questions (Phase 5, Step 8) ------------------------------------------------
# Validates the owner's eval/generation_golden.json (git-ignored) against the repository: the
# format, corpus_commit = HEAD, expected files with chunks and the Gate 1 quotas. Prints counts
# and the sha256 only: no question text, no index, no Ollama. GENERATION_CHECK_FLAGS takes
# paths only (--golden, --repo, --rules-file), never a question.
.PHONY: generation-check
generation-check: ## Validate the owner's generation questions: counts and sha256 only (offline)
	@$(UV_RUN) python -m src.evaluation.generation_golden --check-only $(GENERATION_CHECK_FLAGS)

# Phase 2 (Step 7) adds its key test, tests/test_chunking_corpus_integration.py, to this target.
# --- Phase 1 key test (Step 7) ------------------------------------------------------------
# Only the corpus key test, not the Ollama integration tests: offline and read-only. It skips,
# with the reason, if REPO_PATH is missing or its HEAD is not the frozen commit.
.PHONY: test-corpus
test-corpus: ## Phase 1 key test on the frozen corpus at REPO_PATH (offline, read-only; no Ollama)
	$(UV_RUN) pytest -m integration -rs tests/test_ingestion_corpus_integration.py tests/test_chunking_corpus_integration.py

# --- Phase 3 key test (Step 7) -------------------------------------------------------------
# Builds the frozen corpus into a temporary store with the real model (about 6 minutes),
# twice, and checks digest, reuse, reload without embedding and HNSW against exact kNN. It
# never touches your index. Kept out of test-integration on purpose (owner's decision).
.PHONY: test-index-corpus
test-index-corpus: ## Phase 3 key test on the frozen corpus (needs local Ollama; ~6 min)
	$(UV_RUN) pytest -m integration -rs tests/test_indexing_corpus_integration.py

# --- Model provisioning (Phase 0, Steps 3 and 5) -----------------------------------------
# make cannot import src/config.py, so these names repeat it on purpose and
# tests/test_model_provisioning.py fails if they drift. The PROVISION_ prefix avoids
# clashing with the CODE_MODEL / EMBEDDING_MODEL environment overrides read by config.py.
OLLAMA_CLI          ?= ollama
PROVISION_CODE_BASE := qwen2.5-coder:7b
PROVISION_CODE_RAG  := qwen2.5-coder-7b-rag
PROVISION_EMBEDDING := nomic-embed-text
PROVISION_MODELFILE := ollama/Modelfile

.PHONY: pull-models models
pull-models: ## PROVISIONING, uses the network (Ollama registry): pull the base models that are missing
	@for model in $(PROVISION_CODE_BASE) $(PROVISION_EMBEDDING); do \
		if $(OLLAMA_CLI) show "$$model" >/dev/null 2>&1; then \
			echo "present, skipped: $$model"; \
		else \
			echo "pulling: $$model"; $(OLLAMA_CLI) pull "$$model" || exit 1; \
		fi; \
	done

# Re-running is safe: an unchanged Modelfile yields the same model. After editing
# ollama/Modelfile, run `make models` again to rebuild the derived model.
models: ## Create the derived code model from ollama/Modelfile (no network; needs the base model)
	@$(OLLAMA_CLI) show $(PROVISION_CODE_BASE) >/dev/null 2>&1 || { \
		echo "error: base model $(PROVISION_CODE_BASE) is not local; run 'make pull-models' first (provisioning, uses the network)" >&2; \
		exit 1; }
	$(OLLAMA_CLI) create $(PROVISION_CODE_RAG) -f $(PROVISION_MODELFILE)
	@$(OLLAMA_CLI) show $(PROVISION_CODE_RAG) --parameters

# --- Reranker provisioning (Phase 4, Step 3) -------------------------------------------------
# PROVISIONING, uses the network once: huggingface.co and its CDN (*.hf.co). Downloads exactly
# the pinned files of BAAI/bge-reranker-base at the pinned revision into RERANK_MODEL_DIR
# (data/models/, git-ignored), verifying size and sha256; nothing from this repository is sent.
# Runtime never downloads. Preview first: make provision-reranker PROVISION_FLAGS=--dry-run
PROVISION_FLAGS ?=
.PHONY: provision-reranker
provision-reranker: ## PROVISIONING, uses the network (Hugging Face): fetch the pinned reranker, verified
	umask 077 && $(UV_RUN) python -m scripts.provision_reranker $(PROVISION_FLAGS)

# --- Reranker audit (Phase 4, Step 3) -------------------------------------------------------
# Guard-independent: the real reranker, in bwrap --unshare-net under strace, alive >= 30 s in a
# hostile environment, must make no AF_INET/AF_INET6 call and leave no onnxruntime telemetry
# files; a negative control (onnxruntime imported unfenced, same sandbox) must leave them.
# Fails, never skips, without bwrap or strace. Needs the provisioned weights; no Ollama.
AUDIT_FLAGS ?=
.PHONY: audit-reranker
audit-reranker: ## Audit: reranker makes no network call and no telemetry (bwrap + strace; ~1 min)
	$(UV_RUN) python -m scripts.audit_reranker $(AUDIT_FLAGS)

# --- Retrieval (Phase 4, Steps 5-7) ------------------------------------------------------------
# One query through the complete retriever: loads the verified index with the current nodes
# (drift checked, never re-indexes), builds the retriever once, prints locations, scores and
# per-branch ranks; code only with --show. The query is never logged. Needs local Ollama, and
# the reranker weights for the *_rerank modes. The query is read from stdin only (Phase 5):
#   printf '%s\n' 'how is the config loaded?' | make retrieve RETRIEVE_FLAGS='--mode hybrid --directory src'
RETRIEVE_FLAGS ?=
.PHONY: retrieve
retrieve: ## Retrieve with the configured mode (needs Ollama; weights for *_rerank; code only with --show)
	@$(UV_RUN) python -m src.retrieval.cli - $(RETRIEVE_FLAGS)

# --- Ask (Phase 5, Steps 6-7) --------------------------------------------------------------
# One question through the whole pipeline: the verified index is loaded (never rebuilt), the
# answer streams with its citations, warnings and sources. The question is read from stdin
# ONLY, never from a make variable: make expands "$" in variables and the shell runs the
# backticks of an interpolated variable (measured with GNU Make 4.4.1; docs section 18).
# ASK_FLAGS takes options only (--mode code, --language, --file, --directory, --show-prompt).
#   printf '%s\n' 'How is the configuration loaded?' | make ask
#   make ask ASK_FLAGS='--mode code' < question.txt
#   make ask        (on a terminal: it asks for the question)
ASK_FLAGS ?=
.PHONY: ask
ask: ## Answer a question read from stdin, with citations (needs Ollama; minutes on CPU)
	@$(UV_RUN) python -m src.generation.cli - $(ASK_FLAGS)

# --- Generation evaluation and key test (Phase 5, Step 8) ---------------------------------
# The owner's questions (eval/generation_golden.json, git-ignored) through the real pipeline
# (answer_question). --review-dir is mandatory and private: 0700, refused inside this
# repository or the indexed one, deleted by the owner. It holds the resumable state, one
# review file per question (question, answer, what the model saw) and marks.json, the owner's
# correct/grounded marks. stdout: dev one line per ID (no text); holdout aggregates only. The
# holdout runs only with the frozen fingerprint. Flags take paths and options, never a question.
#   D=$$(mktemp -d); make eval-generation EVAL_GENERATION_FLAGS="--review-dir $$D"      (dev)
#   make freeze-generation FREEZE_GENERATION_FLAGS="--calibrations 0"   (owner's Gate 3 OK)
#   make key-test-generation KEY_GENERATION_FLAGS="--review-dir $$D"            (all, 1x)
#   make key-test-generation KEY_GENERATION_FLAGS="--review-dir $$D --judge"   (verdict)
EVAL_GENERATION_FLAGS ?=
FREEZE_GENERATION_FLAGS ?=
KEY_GENERATION_FLAGS ?=
.PHONY: eval-generation freeze-generation key-test-generation check-fingerprint
eval-generation: ## Run the owner's dev generation questions (needs Ollama; private --review-dir; hours)
	@$(UV_RUN) python -m src.evaluation.generation $(EVAL_GENERATION_FLAGS)

freeze-generation: ## Record the generation fingerprint (owner's Gate 3 OK; never overwritten silently)
	@$(UV_RUN) python -m src.evaluation.generation --freeze $(FREEZE_GENERATION_FLAGS)

key-test-generation: ## Key test: all questions with the frozen fingerprint, then --judge (aggregates)
	@$(UV_RUN) python -m src.evaluation.generation --split all $(KEY_GENERATION_FLAGS)

# Phase 6: the Phase 5 result holds only while the fingerprint is unchanged. Compared part by
# part with the frozen record; the questions' sha256 comes from it (the golden file is not read).
FROZEN_V2 := eval/generation_frozen_v2.json
check-fingerprint: ## Compare the current generation fingerprint with $(FROZEN_V2) (no question is run)
	@$(UV_RUN) python -m src.evaluation.generation --check-frozen --frozen $(FROZEN_V2)

# --- RAGAS evaluation (Phase 7, Steps 1-5) ---------------------------------------------------
# The owner's references (eval/ragas_references.json, git-ignored) against golden v2.
# Offline and read-only: counts and IDs only, never a sentence or a question.
.PHONY: ragas-check
ragas-check: ## Validate the owner's RAGAS references against golden v2 (counts and IDs only, offline)
	@$(UV_RUN) python -m src.evaluation.ragas_eval check $(RAGAS_CHECK_FLAGS)

# Stage 1 and stage 2 run on the REAL index and the real model: the owner runs them, with the
# API and the UI stopped, and only after docs/decisions.md section 21 fixes the protocol.
# Both need --run-dir (a private directory: mktemp -d, outside both repositories); the judge
# also needs --record (a new file under eval/). Sleep is inhibited when systemd-inhibit exists.
RAGAS_INHIBIT = $(shell command -v systemd-inhibit >/dev/null 2>&1 && echo "systemd-inhibit --what=sleep:idle --who=local-code-rag --why=ragas-evaluation")
.PHONY: ragas-generate ragas-judge
ragas-generate: ## OWNER, real index: RAGAS stage 1 (RAGAS_GENERATE_FLAGS needs --run-dir)
	@test -n '$(RAGAS_INHIBIT)' || echo 'warning: systemd-inhibit not found: keep the machine awake' >&2
	@$(RAGAS_INHIBIT) $(UV_RUN) python -m src.evaluation.ragas_eval generate $(RAGAS_GENERATE_FLAGS)

ragas-judge: ## OWNER, real index: RAGAS stage 2 (RAGAS_JUDGE_FLAGS needs --run-dir and --record)
	@test -n '$(RAGAS_INHIBIT)' || echo 'warning: systemd-inhibit not found: keep the machine awake' >&2
	@$(RAGAS_INHIBIT) $(UV_RUN) python -m src.evaluation.ragas_eval judge $(RAGAS_JUDGE_FLAGS)

# Steps 6-7: numbers in, numbers out. Offline, read-only on the records, under the network
# guard; no index, no Ollama, no ragas. The protocol's thresholds have no option.
.PHONY: ragas-compare ragas-report
ragas-compare: ## Compare the baseline, variant and probe records by the protocol (section 21)
	@$(UV_RUN) python -m src.evaluation.ragas_eval compare $(RAGAS_COMPARE_FLAGS)

ragas-report: ## Write eval/ragas_report.md from the records (derived, deterministic)
	@$(UV_RUN) python -m src.evaluation.ragas_eval report $(RAGAS_REPORT_FLAGS)

# --- API (Phase 6, Steps 1-5) -----------------------------------------------------------------
# Loopback only (API_HOST 127.0.0.1, API_PORT 8000); the verified index and the model are loaded
# once at start-up; no reload. Settings are API_* variables; API_FLAGS takes --log-level only.
# The question travels in the JSON body of POST /ask, never through make or a shell.
.PHONY: api
api: ## Serve the API on 127.0.0.1:8000 (needs Ollama; loads the verified index once; Ctrl+C stops)
	@$(UV_RUN) python -m src.api $(API_FLAGS)

# --- /docs (Phase 6, DoD 3) ---------------------------------------------------------------------
# PROVISIONING, uses the network once (cdn.jsdelivr.net only): the Swagger UI files pinned in
# config/docs_ui.json, into data/docs-ui/<version>/ (git-ignored), size and sha256 verified.
# The API verifies them again at every start-up; without them /docs is 404 (never a CDN).
# PROVISION_DOCS_FLAGS=--check verifies offline.
.PHONY: provision-docs-ui
provision-docs-ui: ## PROVISIONING, uses the network once (cdn.jsdelivr.net): pinned Swagger UI files for /docs
	umask 022 && $(UV_RUN) python -m scripts.provision_docs_ui $(PROVISION_DOCS_FLAGS)

# --- Chat UI (Phase 6, Step 5) ------------------------------------------------------------------
# Streamlit on 127.0.0.1:8501 with the hardened settings of .streamlit/config.toml, repeated as
# STREAMLIT_* variables so the UI never starts without them. The UI talks to the API at API_URL
# (default http://127.0.0.1:8000); run `make api` first. UI_FLAGS passes extra streamlit options.
# Phase 8: started through ui/launcher.py, which answers Streamlit's IP lookups locally before
# `streamlit run` (a foreign Origin made it ask the internet, docs/decisions.md 20.18).
UI_ENV := STREAMLIT_SERVER_ADDRESS=127.0.0.1 STREAMLIT_SERVER_PORT=8501 \
	STREAMLIT_SERVER_HEADLESS=true STREAMLIT_SERVER_SHOW_EMAIL_PROMPT=false \
	STREAMLIT_SERVER_FILE_WATCHER_TYPE=none STREAMLIT_SERVER_RUN_ON_SAVE=false \
	STREAMLIT_SERVER_ENABLE_STATIC_SERVING=false STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
	STREAMLIT_BROWSER_SERVER_ADDRESS=127.0.0.1 STREAMLIT_CLIENT_TOOLBAR_MODE=minimal \
	STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=type STREAMLIT_SERVER_ALLOWED_HOSTS="127.0.0.1 localhost"
.PHONY: ui
ui: ## Serve the chat UI on 127.0.0.1:8501 (needs `make api`; Ctrl+C stops)
	@$(UI_ENV) $(UV_RUN) python ui/launcher.py $(UI_FLAGS)

# --- Ablation (Phase 4, Step 6) ----------------------------------------------------------------
# Every mode on the golden v2 *dev* split through the same pipeline retrieve() runs; writes
# eval/retrieval_ablation_dev.json (IDs, ranks and aggregates; never overwritten without
# --overwrite) and applies the owner's rule F4-R6. The holdout is never read. Needs local
# Ollama and the reranker weights; ~5-10 min (the rerank modes dominate).
ABLATION_FLAGS ?=
.PHONY: ablation
ablation: ## Ablation of the retrieval modes on dev + decision rule (needs Ollama and weights; ~5-10 min)
	@$(UV_RUN) python -m src.evaluation.ablation $(ABLATION_FLAGS)

# --- Key test F4-P2 (Phase 4, Step 7) ----------------------------------------------------------
# freeze-retrieval records the frozen configuration (mode, effective settings, sha256 of
# src/retrieval/) in eval/retrieval_frozen.json, after the owner's Gate 2 OK. key-test judges
# that configuration on all 56 golden v2 queries against eval/retrieval_baseline_v2.json and
# writes eval/retrieval_verdict.json (aggregates, counts and booleans only; never per-query
# holdout ranks). It fails, never skips, if an input or a hash differs. Only ONE frozen
# configuration is ever judged on the holdout (owner's F4-R8). Needs Ollama (and weights for
# the *_rerank modes).
KEY_FLAGS ?=
.PHONY: freeze-retrieval key-test
freeze-retrieval: ## Record the frozen retrieval configuration (owner's Gate 2 OK; never overwritten silently)
	@$(UV_RUN) python -m src.evaluation.key_test --freeze $(KEY_FLAGS)

key-test: ## Key test F4-P2 on the holdout (frozen configuration only; aggregates and booleans; needs Ollama)
	@$(UV_RUN) python -m src.evaluation.key_test $(KEY_FLAGS)

# --- Docker (Phase 8) ---------------------------------------------------------------------------
# One Compose project (compose.yaml at the root; `docker compose up` never builds or pulls).
# docker/prepare.sh does the work: see its header and docs/decisions.md, section 22. The
# variables below let the tests run their own project (lcr-test) without touching yours.
COMPOSE_PROJECT ?= local-code-rag
DOCKER_ENV_FILE ?= .env
COMPOSE_EXTRA   ?=
REPO            ?=
DOCKER_SCRIPT   = COMPOSE_PROJECT="$(COMPOSE_PROJECT)" DOCKER_ENV_FILE="$(DOCKER_ENV_FILE)" \
	COMPOSE_EXTRA="$(COMPOSE_EXTRA)" REPO="$(REPO)" MAKE="$(MAKE)" sh docker/prepare.sh
.PHONY: docker-prepare docker-reindex docker-digests docker-down
docker-prepare: ## PROVISIONING, uses the network (downloads only what is missing; every build contacts the image registries): build, models, index REPO=/path
	@$(DOCKER_SCRIPT) prepare

docker-reindex: ## Re-index the configured repository (stops and restarts the API; no network)
	@$(DOCKER_SCRIPT) reindex

docker-digests: ## Compare the container's model digests with the evaluated ones (a warning)
	@$(DOCKER_SCRIPT) digests

docker-down: ## Stop and remove the containers; the models and index volumes are kept
	docker compose -p $(COMPOSE_PROJECT) --env-file $(DOCKER_ENV_FILE) -f compose.yaml $(COMPOSE_EXTRA) down
