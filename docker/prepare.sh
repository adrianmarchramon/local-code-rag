#!/bin/sh
# Phase 8: the Docker workflow behind `make docker-prepare`, `make docker-reindex` and
# `make docker-digests` (docs/decisions.md, section 22). Run it through make, from the
# repository root.
#
# prepare   1. preflight: Docker Engine, Compose and buildx versions, the repository, RAM, disk;
#           2. announce every download with its size (only what is missing is fetched);
#           3. build the two images (docker/compose.build.yml);
#           4. only if a model is missing: give Ollama a temporary route out
#              (docker/compose.provision.yml) and reuse `make pull-models models` through
#              `docker compose exec`;
#           5. restart Ollama without that route, check that no container is left with one,
#              and remove the network;
#           6. only then mount the repository (read-only), in a one-off API container;
#           7. refuse unreadable files (`--fail-on-unreadable`): an index without them would
#              look complete;
#           8. index it into the index volume;
#           9. compare the model digests with the evaluated ones (a warning, never a failure).
# reindex   stop the API, then steps 6-8 again, then start the API if it was running.
# digests   step 9 alone.
#
# Needs only Docker (Engine, Compose v2, buildx), make and a POSIX shell on the host: no uv,
# Python or Ollama. It never removes volumes or images and never prunes anything.
set -eu

MODE=${1:?usage: docker/prepare.sh prepare|reindex|digests}
PROJECT=${COMPOSE_PROJECT:-local-code-rag}
ENV_FILE=${DOCKER_ENV_FILE:-.env}
EXTRA=${COMPOSE_EXTRA:-}  # extra `-f file` arguments (tests); paths without spaces
MAKE=${MAKE:-make}
SHELL_REPO=${LCR_REPO_PATH:-}  # Compose prefers a shell variable to .env: see configure_repo

OLLAMA_IMAGE=ollama/ollama:0.34.0@sha256:684d8674b4315fa18f4f0e973a118ec2652ed96f67563277839985175858e0ba
MIN_ENGINE=28.3.3
MIN_COMPOSE=2.24.0
# Model IDs (`ollama list`) the README's figures were measured with.
EXPECTED_MODELS="qwen2.5-coder:7b=dae161e27b0e nomic-embed-text:latest=0a109f422b47 qwen2.5-coder-7b-rag:latest=e8af2b0938df"

say() { printf '%s\n' "$*"; }
fail() { printf 'error: %s\n' "$*" >&2; exit 1; }
STOPPED_NOTE=""  # said on any failure once services have been stopped
on_exit() {
    status=$?
    if [ "$status" -ne 0 ] && [ -n "$STOPPED_NOTE" ]; then printf '%s\n' "$STOPPED_NOTE" >&2; fi
}
trap on_exit EXIT

# shellcheck disable=SC2086  # $EXTRA holds whole `-f file` arguments on purpose
c_run() { docker compose -p "$PROJECT" --env-file "$ENV_FILE" -f compose.yaml $EXTRA "$@"; }
# shellcheck disable=SC2086
c_build() { docker compose -p "$PROJECT" --env-file "$ENV_FILE" -f compose.yaml -f docker/compose.build.yml $EXTRA "$@"; }
# The Ollama CLI inside the container, pinned to loopback. The image sets OLLAMA_HOST=0.0.0.0:11434,
# which Go does not treat as loopback: with proxy variables injected from ~/.docker/config.json
# the CLI would ask the proxy for its own server. 127.0.0.1 is never proxied.
OLLAMA_EXEC="exec -T -e OLLAMA_HOST=127.0.0.1:11434 ollama ollama"
# shellcheck disable=SC2086  # $OLLAMA_EXEC holds whole arguments on purpose
o_cli() { c_run $OLLAMA_EXEC "$@"; }
c_provision_cli() {
    printf '%s' "docker compose -p $PROJECT --env-file $ENV_FILE -f compose.yaml -f docker/compose.provision.yml $EXTRA"
}

version_at_least() {  # $1 >= $2, dotted numbers
    [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n 1)" = "$2" ]
}

# --- 1. preflight -----------------------------------------------------------------------------
preflight() {
    command -v docker >/dev/null 2>&1 || fail "docker is not installed"
    engine=$(docker version --format '{{.Server.Version}}' 2>/dev/null) ||
        fail "cannot reach the Docker daemon (is it running, and may this user use it?)"
    engine=${engine%%[-+~]*}
    if ! version_at_least "$engine" "$MIN_ENGINE"; then
        say "warning: Docker Engine $engine is older than $MIN_ENGINE; publishing on 127.0.0.1 is only a guarantee from $MIN_ENGINE (or a distribution build with that fix)."
    fi
    compose=$(docker compose version --short 2>/dev/null) || fail "Docker Compose v2 (docker compose) is missing"
    compose=${compose#v}
    compose=${compose%%[-+~]*}
    version_at_least "$compose" "$MIN_COMPOSE" || fail "Docker Compose $compose is older than $MIN_COMPOSE"
    docker buildx version >/dev/null 2>&1 || fail "docker buildx is missing"
    ram_kib=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
    if [ "${ram_kib:-0}" -lt 12000000 ]; then
        say "warning: less than 12 GB of RAM; the 7B model with a 16k context needs about 7 GB."
    fi
    root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
    free_kib=$(df -Pk "$root" 2>/dev/null | awk 'NR == 2 {print $4}')
    if [ -n "$free_kib" ] && [ "$free_kib" -lt 25000000 ]; then
        say "warning: less than 25 GB free for Docker ($root); a first preparation needs about 17 GB (images, models and the build cache)."
    fi
}

# --- the repository and .env ------------------------------------------------------------------
current_repo() {
    [ -f "$ENV_FILE" ] || return 0
    sed -n "s/^LCR_REPO_PATH='\(.*\)'\$/\1/p" "$ENV_FILE"
}

configure_repo() {
    if [ -n "${REPO:-}" ]; then
        [ -d "$REPO" ] || fail "REPO=$REPO is not a directory"
        repo=$(cd "$REPO" && pwd -P)
    else
        repo=$(current_repo)
        [ -n "$repo" ] || fail "which repository? run: make docker-prepare REPO=/absolute/path/to/your/repository"
        [ -d "$repo" ] || fail "$ENV_FILE points to $repo, which is not a directory; pass REPO=..."
    fi
    case $repo in
        *"'"* | *'
'*) fail "the repository path may not contain a quote or a newline: $repo" ;;
    esac
    [ -r "$repo" ] && [ -x "$repo" ] || fail "cannot read $repo"
    # This project's own directory holds git-ignored data (its verified index, its evaluation
    # files). Mounting it, a directory inside it or one containing it would put that data in the
    # containers, even though indexing skips it. Phase 8, the key-test run (docs/decisions.md 22.2).
    project_dir=$(cd "$(dirname "$0")/.." && pwd -P)
    case "$repo/" in
        "$project_dir"/*) fail "REPO=$repo is this project's own directory or inside it; its git-ignored data would be mounted into the containers. Index another repository (to try this one, clone it elsewhere)" ;;
    esac
    case "$project_dir/" in
        "${repo%/}"/*) fail "REPO=$repo contains this project's directory; its git-ignored data would be mounted into the containers. Index another repository" ;;
    esac
    if [ -f "$ENV_FILE" ] && grep -qv -e '^#' -e '^LCR_REPO_PATH=' "$ENV_FILE"; then
        say "warning: $ENV_FILE had other settings; it is rewritten with the repository path only."
    fi
    tmp="$ENV_FILE.tmp.$$"
    {
        say "# Written by make docker-prepare: the repository docker compose mounts, read-only."
        say "LCR_REPO_PATH='$repo'"
    } >"$tmp"
    mv "$tmp" "$ENV_FILE"
    # Every compose call below mounts exactly this repository, whatever the shell exported.
    if [ -n "$SHELL_REPO" ] && [ "$SHELL_REPO" != "$repo" ]; then
        say "warning: LCR_REPO_PATH is set in your shell ($SHELL_REPO); \`docker compose up\` would mount it instead of $ENV_FILE's. Unset it (unset LCR_REPO_PATH)."
    fi
    LCR_REPO_PATH=$repo
    export LCR_REPO_PATH
    say "repository: $repo"
}

# --- 2. downloads ------------------------------------------------------------------------------
announce_downloads() {
    if docker image inspect "$OLLAMA_IMAGE" >/dev/null 2>&1; then ollama_state=present; else ollama_state="to download"; fi
    say "Downloads (only what is missing is fetched; nothing leaves this machine but these requests):"
    say "  ollama/ollama:0.34.0 image        3.7 GB   Docker Hub                 $ollama_state"
    say "  python:3.11-slim + uv 0.13.9        65 MB   Docker Hub, ghcr.io        unless in Docker's build cache"
    say "  Python packages (uv.lock)          260 MB   PyPI                       unless in Docker's build cache"
    say "  qwen2.5-coder:7b                   4.7 GB   Ollama registry            checked in step 4"
    say "  nomic-embed-text                   274 MB   Ollama registry            checked in step 4"
}

# --- 3. build -----------------------------------------------------------------------------------
build_images() {
    say "step 3: building the api and ui images"
    c_build build api ui
    if ! docker image inspect "$OLLAMA_IMAGE" >/dev/null 2>&1; then
        say "step 3: pulling $OLLAMA_IMAGE (3.7 GB)"
        docker pull "$OLLAMA_IMAGE"
    fi
}

# --- 4-5. models, with a temporary route out --------------------------------------------------
missing_models() {
    for model in qwen2.5-coder:7b nomic-embed-text qwen2.5-coder-7b-rag; do
        o_cli show "$model" >/dev/null 2>&1 || printf '%s ' "$model"
    done
}

egress_network() { printf '%s_egress' "$PROJECT"; }

# Before the repository is mounted: the provisioning network is gone, and the services that read
# it or its chunks (ollama, api, including one-off `run` containers) are only on internal networks.
# The UI is on `front` by design (F8-P2): it never mounts the repository.
assert_no_egress() {
    egress=$(egress_network)
    if docker network inspect "$egress" >/dev/null 2>&1; then
        fail "the provisioning network $egress still exists; refusing to mount the repository"
    fi
    for service in ollama api; do
        for id in $(docker ps -q --filter "label=com.docker.compose.project=$PROJECT" --filter "label=com.docker.compose.service=$service"); do
            for net in $(docker inspect --format '{{range $name, $_ := .NetworkSettings.Networks}}{{$name}} {{end}}' "$id"); do
                internal=$(docker network inspect --format '{{.Internal}}' "$net")
                [ "$internal" = true ] || fail "$service ($id) is on network $net, which has a route out; refusing to mount the repository"
            done
        done
    done
}

provision_models() {
    say "step 4: starting Ollama without a route out"
    c_run up -d --wait --no-deps ollama
    missing=$(missing_models)
    if [ -n "$missing" ]; then
        say "step 4: missing models: $missing(up to 4.96 GB from the Ollama registry)"
        say "step 4: Ollama gets a temporary route out; the repository is not mounted"
        cli=$(c_provision_cli)
        # shellcheck disable=SC2086
        docker compose -p "$PROJECT" --env-file "$ENV_FILE" -f compose.yaml -f docker/compose.provision.yml $EXTRA up -d --wait --no-deps ollama
        "$MAKE" --no-print-directory pull-models models OLLAMA_CLI="$cli $OLLAMA_EXEC" PROVISION_MODELFILE=/provision/Modelfile
    else
        say "step 4: all three models are present; no route out is opened"
    fi
    if [ -n "$missing" ]; then
        say "step 5: restarting Ollama without a route out"
    else
        say "step 5: Ollama keeps running without a route out"
    fi
    c_run up -d --wait --no-deps ollama
    egress=$(egress_network)
    if docker network inspect "$egress" >/dev/null 2>&1; then
        attached=$(docker network inspect --format '{{len .Containers}}' "$egress")
        [ "$attached" = 0 ] || fail "$attached container(s) still on $egress"
        docker network rm "$egress" >/dev/null
        say "step 5: removed the network $egress"
    fi
    assert_no_egress
}

# --- 6-8. mount, check and index --------------------------------------------------------------
index_repository() {
    assert_no_egress
    say "step 6-7: mounting the repository read-only and checking that every file can be read"
    rc=0
    c_run run --rm --no-deps api python -m src.ingestion.loader --fail-on-unreadable || rc=$?
    case $rc in
        0) ;;
        22) fail "the container's user (UID 10001) cannot read the paths counted above; make them readable (for example \`chmod a+rX\` on each) and run this again." ;;
        *) fail "the repository cannot be loaded (exit $rc, shown above)." ;;
    esac
    say "step 8: indexing (embeddings on CPU: minutes for a large repository)"
    c_run up -d --wait --no-deps ollama
    c_run run --rm --no-deps api python -m src.indexing.build_index
}

# --- 9. digests ---------------------------------------------------------------------------------
compare_digests() {
    listing=$(o_cli list)
    for pair in $EXPECTED_MODELS; do
        name=${pair%%=*}
        want=${pair#*=}
        got=$(printf '%s\n' "$listing" | awk -v n="$name" '$1 == n {print $2}')
        if [ "$got" = "$want" ]; then
            say "model $name: $got (as evaluated)"
        else
            say "warning: model $name is ${got:-missing}, not $want: the README's figures were measured with $want."
        fi
    done  # a warning, never a failure
}

case $MODE in
    prepare)
        say "step 1: preflight"
        preflight
        configure_repo
        say "step 2: downloads"
        announce_downloads
        build_images
        STOPPED_NOTE="nothing is served until \`make docker-prepare\` finishes."
        c_run stop api ui >/dev/null 2>&1 || true # never serve while the index is rebuilt
        provision_models
        index_repository
        say "step 9: model digests"
        compare_digests
        c_run stop ollama >/dev/null
        say "ready: run \`docker compose up\` and open http://127.0.0.1:8501"
        ;;
    reindex)
        configure_repo
        running=$(c_run ps --status running --quiet api 2>/dev/null || true)
        STOPPED_NOTE="the API is stopped until the repository is indexed: fix the cause and run \`make docker-reindex\` again."
        c_run stop api >/dev/null 2>&1 || true
        index_repository
        if [ -n "$running" ]; then
            c_run up -d --wait --no-deps api
            say "the API is serving the new index"
        else
            say "indexed; run \`docker compose up\` to serve it"
        fi
        ;;
    digests)
        c_run up -d --wait --no-deps ollama
        compare_digests
        ;;
    *) fail "unknown mode $MODE (prepare, reindex or digests)" ;;
esac
