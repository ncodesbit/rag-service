# syntax=docker/dockerfile:1

ARG PYTHON_IMAGE=python:3.12-slim-trixie

# ---------------------------------------------------------------------------------------
# Build: resolve the locked dependencies and install the project into /app/.venv.
# ---------------------------------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:0.13.13 AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# Dependencies only: this layer is reused until pyproject.toml or uv.lock change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --locked --no-dev --no-install-project

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ---------------------------------------------------------------------------------------
# Runtime: the virtualenv, migrations and an unprivileged user. No uv, no build tools.
# ---------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home app

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    EMBEDDING_CACHE_DIR=/app/models \
    HF_HOME=/app/models/.huggingface

WORKDIR /app
# Code stays root-owned and read-only to the app user; only the model cache is writable.
COPY --from=builder /app/.venv /app/.venv
COPY alembic.ini ./
COPY migrations ./migrations
RUN install -d -o app -g app /app/models

USER app

# Bake the embedding model into the image (about 65 MB) instead of downloading it on first
# start: docker build --build-arg PRELOAD_EMBEDDING_MODEL=true .
ARG PRELOAD_EMBEDDING_MODEL=false
RUN if [ "$PRELOAD_EMBEDDING_MODEL" = "true" ]; then \
        python -c "import asyncio; from rag_service.core.config import Settings; \
from rag_service.retrieval.embedders import build_embedder; \
asyncio.run(build_embedder(Settings()).warm_up())"; \
    fi

EXPOSE 8000
# The worker uses the same image: `python -m rag_service.worker`.
CMD ["uvicorn", "rag_service.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
