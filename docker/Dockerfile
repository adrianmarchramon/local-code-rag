# Phase 8: the two images of local-code-rag, one per dependency group (docs/decisions.md, 22).
#
#   docker build -f docker/Dockerfile --target api .   # FastAPI service: `python -m src.api`
#   docker build -f docker/Dockerfile --target ui  .   # Streamlit chat UI: `python ui/launcher.py`
#
# `make docker-prepare` runs these builds; `docker compose up` never builds or pulls anything.
# * No `# syntax=` line: it would fetch a floating Dockerfile frontend image at build time.
# * Every base image is pinned by digest (policy 1). The build stages and the final images
#   share the same Python base, so the virtual environment's interpreter path exists at run time.
# * uv installs exactly uv.lock (`--frozen`), one group per image: `api` has no ragas, LangChain
#   or openai (those are the eval group); `ui` installs only its own group, never src/'s stack.
# * The build context is an allow-list (.dockerignore): no eval/, data/, .env or .git. There
#   are no Swagger UI files in the images: /docs answers 404 (the owner's amendment, 20.17).
# * The final images run as UID 10001, with root-owned, read-only code.

FROM ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d AS uv

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ORT_DISABLE_TELEMETRY=1 \
    HOME=/home/app \
    PATH=/opt/venv/bin:$PATH
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --home-dir /home/app --no-create-home \
        --shell /usr/sbin/nologin app \
    && install -d -o 10001 -g 10001 -m 0700 /home/app

# --- virtual environments (build only) -----------------------------------------------------------
FROM base AS venv
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_NO_PROGRESS=1
WORKDIR /build
COPY pyproject.toml uv.lock ./

FROM venv AS venv-api
RUN --mount=type=cache,target=/root/.cache/uv \
    umask 022 && uv sync --frozen --no-default-groups --group api --no-install-project

FROM venv AS venv-ui
RUN --mount=type=cache,target=/root/.cache/uv \
    umask 022 && uv sync --frozen --only-group ui --no-install-project

# --- application code (build only): root-owned, world-readable, never writable by the app -----
FROM base AS code-api
COPY src/ /app/src/
COPY config/ /app/config/
RUN chmod -R u=rwX,go=rX /app

FROM base AS code-ui
COPY ui/ /app/ui/
COPY .streamlit/ /app/.streamlit/
RUN chmod -R u=rwX,go=rX /app

# --- final images ----------------------------------------------------------------------------------
FROM base AS api
COPY --from=venv-api /opt/venv /opt/venv
COPY --from=code-api /app /app
# The index volume's mount point: a new named volume takes this owner and mode.
RUN install -d -o 10001 -g 10001 -m 0700 /data/index
WORKDIR /app
USER 10001:10001
CMD ["python", "-m", "src.api"]

FROM base AS ui
COPY --from=venv-ui /opt/venv /opt/venv
COPY --from=code-ui /app /app
WORKDIR /app
USER 10001:10001
CMD ["python", "ui/launcher.py"]
