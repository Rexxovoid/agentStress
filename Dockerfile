# Multi-stage slim Python 3.12 + uv container image for agentStress.

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PYTHON_PREFERENCE=only-system

WORKDIR /app

# Install third-party dependencies first for optimal Docker layer caching.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project --no-dev

# Install agentstress itself into the virtual environment (non-editable wheel).
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# Copy benchmark presets directory if present in the build context.
COPY . /tmp/context
RUN mkdir -p /app/presets \
    && if [ -d /tmp/context/presets ]; then cp -a /tmp/context/presets/. /app/presets/; fi \
    && rm -rf /tmp/context


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    AGENTSTRESS_PORT=8099

RUN groupadd --gid 10001 agentstress \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin agentstress \
    && mkdir -p /app/reports /app/presets \
    && chown -R agentstress:agentstress /app

WORKDIR /app

COPY --from=builder --chown=agentstress:agentstress /app/.venv /app/.venv
COPY --from=builder --chown=agentstress:agentstress /app/presets /app/presets

USER agentstress

EXPOSE 8099

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port = os.environ.get('AGENTSTRESS_PORT', '8099'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=2)"]

CMD ["agentstress", "--help"]
