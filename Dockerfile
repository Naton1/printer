# Stage 1: Build
FROM python:3.14-slim AS builder

# CI's setup-uv version: keep the two equal.
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv

WORKDIR /app

# Install dependencies first (cached layer)
COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev --frozen

# Pre-download the relevance-gate embedding model so the runtime image
# carries it as a layer and never hits HuggingFace at boot. Done before
# the source copy so it stays cached across code-only changes. huggingface_hub
# writes some cache files owner-only; the runtime user isn't root.
RUN ORT_DISABLE_TELEMETRY=1 uv run python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-base-en-v1.5', cache_dir='/app/fastembed-models')" \
    && chmod -R a+rX /app/fastembed-models

# Copy project files (.dockerignore excludes .git, tests, .env, etc.)
COPY . .
RUN uv sync --no-dev --frozen

# Stage 2: Runtime
FROM python:3.14-slim

# Codex CLI — run by the codex harness.
# Claude Code CLI — run by the claude_agent_sdk harness (CLAUDE_CLI_PATH below).
# libatomic1: Playwright 1.66's bundled amd64 node needs libatomic.so.1 to start.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates gnupg jq libatomic1 \
    && install -d -m 0755 /etc/apt/keyrings \
    && curl -fsSL https://downloads.claude.ai/keys/claude-code.asc \
       -o /etc/apt/keyrings/claude-code.asc \
    && echo "deb [signed-by=/etc/apt/keyrings/claude-code.asc] https://downloads.claude.ai/claude-code/apt/latest latest main" \
       > /etc/apt/sources.list.d/claude-code.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends claude-code=2.1.347-1 \
    && for attempt in 1 2 3 4 5; do \
         CODEX_INSTALL_DIR=/usr/local/bin CODEX_HOME=/opt/codex \
           sh -c "$(curl -fsSL https://chatgpt.com/codex/install.sh)" -- --release 0.177.4 \
         && break; \
         if [ "$attempt" = 5 ]; then echo "codex install failed after $attempt attempts" >&2; exit 1; fi; \
         echo "codex install attempt $attempt failed (transient GitHub API rate limit); retrying in $((attempt * 20))s" >&2; \
         sleep $((attempt * 20)); \
       done \
    && rm -rf /var/lib/apt/lists/*

# The apt-pinned CLI above is the version the SDK bundles (a test checks);
# CLAUDE_CLI_PATH is how an operator runs a newer one.
ENV CLAUDE_CLI_PATH=/usr/bin/claude

# Copy built venv first — needed for playwright CLI below
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"
ENV UNRESTRICTED=true

# glibc allows 8 arenas per core and never returns a freed one, so a spike
# parks address space RSS never gives back. Must be image env — by the time
# Python runs the arenas already exist.
ENV MALLOC_ARENA_MAX=2

# onnxruntime uploads telemetry to Microsoft from any process that imports it, unless
# this is set before that import. The package sets it too; this covers any other python.
ENV ORT_DISABLE_TELEMETRY=1

# The server's SQLite spills temp files here, which no agent row can read, rather than
# /var/tmp, which every row can. SQLite reads it once, at import; boot creates the dir.
ENV SQLITE_TMPDIR=/home/printer/.printer/tmp/server

# Browser for fetch_webpage's fallback on sites that need a real browser: Google
# Chrome, on both architectures, so an arm64 image runs what an amd64 one does.
# Playwright won't install it on arm64, so there it comes from Google's apt repo;
# amd64 is unchanged (Chromium only if Chrome fails).
# Shared path so the non-root printer user can find the binaries.
# Placed after venv copy but before source copy so browser download is
# cached across code-only changes.
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/playwright-browsers
RUN if [ "$(dpkg --print-architecture)" = arm64 ]; then \
      curl -fsSL https://dl.google.com/linux/linux_signing_key.pub \
        -o /etc/apt/keyrings/google-chrome.asc \
      && echo "deb [arch=arm64 signed-by=/etc/apt/keyrings/google-chrome.asc] https://dl.google.com/linux/chrome/deb/ stable main" \
        > /etc/apt/sources.list.d/google-chrome.list \
      && apt-get update \
      && apt-get install -y --no-install-recommends google-chrome-stable \
      && rm -rf /var/lib/apt/lists/*; \
    else \
      playwright install chrome --with-deps 2>/dev/null \
      || playwright install chromium --with-deps; \
    fi

# Embedding model (BGE-base-en-v1.5, ~210MB quantized) — copied before source so the
# layer is reused across code-only rebuilds. ``relevance.py`` honours
# FASTEMBED_CACHE_DIR; HF_HUB_OFFLINE makes a cache miss fail instead of
# downloading from HuggingFace at run time.
COPY --from=builder /app/fastembed-models /opt/fastembed-models
ENV FASTEMBED_CACHE_DIR=/opt/fastembed-models
ENV HF_HUB_OFFLINE=1

# Copy remaining project files (changes here don't bust browser cache)
COPY --from=builder /app/src /app/src
COPY --from=builder /app/strategies /app/strategies
COPY --from=builder /app/pyproject.toml /app/pyproject.toml
# The design doc is prompt text: the ops monitor and the codebase subagent read it.
COPY --from=builder /app/docs/architecture.md /app/docs/architecture.md

# The server and agents run as printer; /etc/printer (root-only) holds the .env mount.
RUN useradd --create-home --shell /bin/bash printer \
    && mkdir -p /home/printer/.printer \
    && chown -R printer:printer /home/printer/.printer \
    && install -d -m 0700 /etc/printer

# No USER and no ENV HOME: the entrypoint drops to printer (docker/entrypoint.py says why).
# Root-owned: the server reads .env from its working directory, and `python -c`
# imports from it, so it must not be a directory agents can write.
WORKDIR /app
COPY docker/entrypoint.py /usr/local/libexec/printer/entrypoint.py

# Last, so a new commit doesn't bust any layer above it. Logged at startup so a
# restart in the logs identifies the build it came up on.
ARG BUILD_SHA=""
ENV BUILD_SHA=$BUILD_SHA

ENTRYPOINT ["/app/.venv/bin/python", "-I", "/usr/local/libexec/printer/entrypoint.py"]
CMD ["start", "--host", "0.0.0.0"]
