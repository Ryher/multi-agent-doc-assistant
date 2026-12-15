# syntax=docker/dockerfile:1

# One image for the services ingestor, mcp-docs and api (SPEC section 3); the compose file
# chooses the command. Default command: the API.

# Builder and runtime must use the same base image: the venv links to its Python interpreter.
ARG PYTHON_IMAGE=python:3.12-slim-trixie

# ---------------------------------------------------------------------------------------------
# Builder: resolve the locked dependencies into /app/.venv, then install the project itself as a
# regular (non-editable) wheel so the runtime stage needs nothing but the venv.
# ---------------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=.python-version,target=.python-version \
    uv sync --frozen --no-dev --no-install-project --no-editable

# Then the source. The wheel contains assistant/api/static/index.html (package data).
COPY pyproject.toml uv.lock .python-version ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# ---------------------------------------------------------------------------------------------
# Runtime: slim image, no uv, no build tools, no source tree; non-root user.
# ---------------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

# Mount points of the volumes are created here and owned by the app user: Docker copies this
# ownership into an empty named volume on first use (models_cache, api_data).
RUN groupadd --gid 1000 app \
    && useradd --uid 1000 --gid app --create-home --home-dir /home/app \
        --shell /usr/sbin/nologin app \
    && mkdir -p /data/docs /data/state /models \
    && chown app:app /data/docs /data/state /models

# The venv stays root-owned (read-only for the app); bytecode is already compiled.
COPY --from=builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/huggingface

# No .env in the image: configuration comes from the container environment (compose env_file).
# The Settings defaults already point to the paths above (/data/docs, /data/state, /models).
WORKDIR /app
USER app

EXPOSE 8000 8001

CMD ["uvicorn", "assistant.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
