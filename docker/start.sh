#!/usr/bin/env bash
set -euo pipefail

echo "[start.sh] Namma Traffic Lens starting..."

# FastAPI backend (background, port 8000)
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

sleep 5

# Next.js frontend (foreground, port 7860)
echo "[start.sh] Starting frontend on port 7860..."
cd frontend
PORT=7860 exec node server.js
