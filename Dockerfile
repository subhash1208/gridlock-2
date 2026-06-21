# ==============================================================================
# Namma Traffic Lens — Multi-stage Docker Image
# HF Spaces Docker deployment — full app on port 7860
# ==============================================================================

# ── Stage 1: Build frontend ────────────────────────────────────────────────────
FROM node:24-slim AS frontend-builder

WORKDIR /frontend
RUN corepack enable && corepack prepare pnpm@9.10.0 --activate

COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

COPY frontend/ ./
ENV NEXT_PUBLIC_API_URL=http://localhost:8000
RUN pnpm build

# ── Stage 2: Python backend + frontend ─────────────────────────────────────────
FROM python:3.11-slim

LABEL org.opencontainers.image.title="Namma Traffic Lens" \
      org.opencontainers.image.description="Parking Congestion Intelligence — Flipkart Gridlock 2.0" \
      org.opencontainers.image.version="2.0.0"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        nodejs \
        npm \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --uid 1000 --create-home --shell /bin/bash appuser

WORKDIR /app

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

RUN python -c "\
import duckdb; \
conn = duckdb.connect(); \
conn.execute('INSTALL spatial'); \
conn.close()" \
    && mkdir -p /home/appuser \
    && cp -r /root/.duckdb /home/appuser/.duckdb 2>/dev/null || true

COPY src/            ./src/
COPY data/processed/ ./data/processed/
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
