# ==============================================================================
# Namma Traffic Lens — Hugging Face Spaces Dockerfile
#
# Single-port deployment: Next.js on 7860 proxies /api/v1/* to FastAPI on 8000
# ==============================================================================

# ── Stage 1: Build frontend ───────────────────────────────────────────────────
FROM node:24-slim AS frontend-builder

WORKDIR /frontend
RUN corepack enable && corepack prepare pnpm@9.10.0 --activate

COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

COPY frontend/ ./
# Empty string = relative URLs = same origin → Next.js rewrites handle routing
ENV NEXT_PUBLIC_API_URL=""
RUN pnpm build


# ── Stage 2: Python deps ─────────────────────────────────────────────────────
FROM python:3.11-slim AS python-deps

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock* ./
RUN uv venv /app/.venv \
    && uv pip compile pyproject.toml -o /tmp/requirements.txt \
    && uv pip install --python /app/.venv/bin/python -r /tmp/requirements.txt


# ── Stage 3: Final ───────────────────────────────────────────────────────────
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl nodejs libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --uid 1000 --create-home --shell /bin/bash appuser

WORKDIR /app

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

COPY --from=python-deps /app/.venv /app/.venv

COPY src/            ./src/
COPY data/processed/ ./data/processed/
COPY data/raw/       ./data/raw/
COPY models/         ./models/
COPY config/         ./config/
COPY docker/start.sh ./docker/start.sh

COPY --from=frontend-builder /frontend/.next/standalone ./frontend/
COPY --from=frontend-builder /frontend/.next/static ./frontend/.next/static
COPY --from=frontend-builder /frontend/public ./frontend/public

RUN chmod +x /app/docker/start.sh \
    && chown -R appuser:appuser /app \
    && chown -R appuser:appuser /home/appuser

USER appuser

EXPOSE 7860

CMD ["/app/docker/start.sh"]
