# Single image for the DataRobot workload: builds the assistant-ui SPA, then serves it
# alongside the FastAPI / AG-UI backend on port 8080.

FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
# git for the git_repos plugin (clone_repo); inert unless REPOS_ALLOWED is set.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first (cached until pyproject.toml or uv.lock changes), then the project itself:
# core, backend, the plugins, the user's agent and the example profiles, in the repo layout. The second
# sync installs them as the project (editable), so they import from anywhere.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --all-extras --no-install-project
COPY core ./core
COPY backend ./backend
COPY plugins ./plugins
COPY agent ./agent
COPY examples ./examples
RUN uv sync --frozen --no-dev --all-extras
# The guardrails plugin's token_count guards need tiktoken's cl100k_base: load it now, so the
# workload never downloads it and runs without egress.
# A directory, not a secret: DL3064 matches "TOKEN" in the name.
# hadolint ignore=DL3064
ENV TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken
RUN .venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
COPY --from=web /web/dist ./static
ENV PATH="/app/.venv/bin:$PATH" STATIC_DIR=/app/static PYTHONUNBUFFERED=1
# Workloads run as a non-root user.
USER 1000
EXPOSE 8080
# On SIGTERM the app ends its runs and streams itself (backend/server/factory.py); the timeout
# only cuts off a request that still hangs, inside the pod's 30s grace period.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8080", "--timeout-keep-alive", "300", "--timeout-graceful-shutdown", "20"]
