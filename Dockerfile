# Single image for the DataRobot workload: builds the assistant-ui SPA, then serves it
# alongside the FastAPI / AG-UI backend on port 8080.

FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Wolfi with Python from apk, the open-source variant of Chainguard's python image. A FIPS
# install swaps this base for its Chainguard one.
FROM cgr.dev/chainguard/wolfi-base:latest AS python
# tzdata: zoneinfo's time zones, which Debian's python image ships and wolfi-base doesn't.
RUN apk add --no-cache python-3.14 tzdata

# `--extra <plugin>` for each plugin in PLUGINS, read from .deploy.env, which `task deploy` writes
# (docs/concepts/resources.md#build-settings). The glob lets a missing file reach the check below.
FROM python AS extras
WORKDIR /src
COPY .python-version .deploy.en[v] ./
RUN if [ ! -f .deploy.env ]; then echo "No .deploy.env: deploy with task deploy, which writes it." >&2; exit 1; fi \
    && awk -F= '$1 == "PLUGINS" { n = split($2, p, /[, ]+/); for (i = 1; i <= n; i++) if (p[i] != "") printf "--extra %s ", p[i] }' \
        .deploy.env > extras

# The venv, built here so uv stays out of the image.
FROM python AS build
RUN apk add --no-cache uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON=/usr/bin/python3.14 UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
WORKDIR /app
# Dependencies first (cached until pyproject.toml, uv.lock or the extras change), then the project
# itself: core, backend, the plugins, the user's agent and the example profiles, in the repo layout.
# The second sync installs them as the project (editable), so they import from anywhere. Only the
# extras of the plugins in PLUGINS are installed: changing PLUGINS needs a new image.
COPY pyproject.toml uv.lock .python-version ./
COPY --from=extras /src/extras /tmp/extras
RUN xargs uv sync --frozen --no-dev --no-install-project < /tmp/extras
COPY core ./core
COPY backend ./backend
COPY plugins ./plugins
COPY agent ./agent
COPY examples ./examples
COPY workflow.yaml ./
RUN xargs uv sync --frozen --no-dev < /tmp/extras
# The guardrails plugin's token_count guards need tiktoken's cl100k_base: load it now, so the
# workload never downloads it and runs without egress.
# A directory, not a secret: DL3064 matches "TOKEN" in the name.
# hadolint ignore=DL3064
ENV TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken
RUN .venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

FROM python
# git for the git_repos plugin (clone_repo); used only when PLUGINS lists git_repos.
RUN apk add --no-cache git
WORKDIR /app
# The venv links to /usr/bin/python3.14 and installs the project from /app, so both keep their paths.
COPY --from=build /app /app
COPY --from=web /web/dist ./static
# DL3064: see TIKTOKEN_CACHE_DIR above.
# hadolint ignore=DL3064
ENV PATH="/app/.venv/bin:$PATH" STATIC_DIR=/app/static PYTHONUNBUFFERED=1 TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken
# Workloads run as a non-root user.
USER 1000
EXPOSE 8080
# On SIGTERM the app ends its runs and streams itself (backend/server/factory.py); the timeout
# only cuts off a request that still hangs, inside the pod's 30s grace period.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8080", "--timeout-keep-alive", "300", "--timeout-graceful-shutdown", "20"]
