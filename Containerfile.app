# Reproducible local CLI image; model weights and user data are mounted at runtime.
ARG PYTHON_IMAGE=docker.io/library/python:3.12-slim-bookworm@sha256:623674a14ef93d052bb9b0de4dbf5f28eb578a35263838941cc8aa43213c1487
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.25@sha256:bb38f0ebd7d5d42c60d46a72cc8dbf2ed66c7263212f3b94a8ddfe2b60f7f8ca

FROM ${UV_IMAGE} AS uv-bin
FROM ${PYTHON_IMAGE}

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY --from=uv-bin /uv /uvx /usr/local/bin/
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

RUN uv sync --locked --no-dev \
    && uv run --locked robo-anthro --help >/dev/null

ENV PATH="/app/.venv/bin:${PATH}"
ENTRYPOINT ["robo-anthro"]
