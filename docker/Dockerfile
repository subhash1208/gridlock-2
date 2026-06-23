# ==============================================================================
# Namma Traffic Lens — Multi-stage Docker Image (Optimized)
#
# Stage 1: Build Next.js frontend (pnpm)         ─┐ parallel
# Stage 2: Install Python dependencies (uv)      ─┘
# Stage 3: Final image — combine both
#
# Ports: 8000 (FastAPI/Gunicorn) | 7860 (Next.js)
# ==============================================================================

# ── Stage 1: Build frontend (runs in parallel with Stage 2) ────────────────────
FROM node:24-slim AS frontend-builder

WORKDIR /frontend
RUN corepack enable && corepack prepare pnpm@9.10.0 --activate

COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

COPY frontend/ ./
ENV NEXT_PUBLIC_API_URL=http://localhost:8000
RUN pnpm build


# ── Stage 2: Install Python deps with uv (runs in parallel with Stage 1) ──────
FROM python:3.11-slim AS python-deps

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock* ./

# Install all deps reliably
RUN uv venv /app/.venv \
    && uv pip compile pyproject.toml -o /tmp/requirements.txt \
    && uv pip install --python /app/.venv/bin/python -r /tmp/requirements.txt


# ── Stage 3: Final image — combine frontend build + Python env ─────────────────
FROM python:3.11-slim

LABEL org.opencontainers.image.title="Namma Traffic Lens" \
      org.opencontainers.image.description="Parking Congestion Intelligence — Flipkart Gridlock 2.0" \
      org.opencontainers.image.version="2.0.0"

# System deps (minimal — no build tools needed)
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl nodejs libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user
RUN useradd --uid 1000 --create-home --shell /bin/bash appuser

WORKDIR /app

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NEXT_PUBLIC_API_URL=http://localhost:8000 \
    PATH="/app/.venv/bin:$PATH"

# Copy Python virtual env from Stage 2
COPY --from=python-deps /app/.venv /app/.venv

# Application source
COPY src/            ./src/
COPY data/processed/ ./data/processed/
COPY data/raw/       ./data/raw/
COPY models/         ./models/
COPY config/         ./config/
COPY docker/start.sh ./docker/start.sh

# Frontend build output from Stage 1
COPY --from=frontend-builder /frontend/.next/standalone ./frontend/
COPY --from=frontend-builder /frontend/.next/static ./frontend/.next/static
COPY --from=frontend-builder /frontend/public ./frontend/public

# Permissions
RUN chmod +x /app/docker/start.sh \
    && chown -R appuser:appuser /app \
    && chown -R appuser:appuser /home/appuser

USER appuser

EXPOSE 7860 8000

CMD ["/app/docker/start.sh"]
