#!/usr/bin/env bash
# ==============================================================================
# start.sh — Namma Traffic Lens container entrypoint
# Launches FastAPI (port 8000 internal) + Next.js (port 7860 exposed)
# HF Spaces requires the app to listen on port 7860
# ==============================================================================
set -euo pipefail

echo "[start.sh] Namma Traffic Lens starting..."

# ── FastAPI backend (background, internal port 8000) ───────────────────────────
echo "[start.sh] Starting FastAPI on port 8000..."
gunicorn src.api.main:app \
    --workers 2 \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8000 \
    --timeout 120 \
    --access-logfile - \
    --error-logfile - &

BACKEND_PID=$!
echo "[start.sh] FastAPI started (PID ${BACKEND_PID})"

# Wait for backend to be ready
sleep 5

# ── Next.js frontend (foreground, port 7860 — HF Spaces external port) ────────
echo "[start.sh] Starting frontend on port 7860..."
cd frontend
PORT=7860 exec node server.js
