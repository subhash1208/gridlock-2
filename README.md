# Namma Traffic Lens v1.2.1

> Parking congestion intelligence for Bengaluru — Flipkart Gridlock 2.0

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![Next.js 16](https://img.shields.io/badge/Next.js-16-000000)
![Deck.gl 9](https://img.shields.io/badge/Deck.gl-9.3-FC4C02)
![DuckDB](https://img.shields.io/badge/DuckDB-spatial-FEC10D)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Overview

**Namma Traffic Lens** is a full-stack parking congestion intelligence platform built for the Flipkart Gridlock 2.0 Hackathon (Phase 2, Theme 1). It transforms 289K+ Bengaluru parking violation records into actionable insights — detecting hotspots via HDBSCAN clustering, quantifying congestion cost in rupees, forecasting trends with LightGBM, optimizing patrol deployment with CP-SAT, and providing an agentic AI assistant (Namma Medha) for natural-language querying.

The system ships as a single Docker container serving both a **Python/FastAPI** ML backend and a **React/Next.js** frontend with deck.gl 3D geospatial visualizations.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend API | FastAPI + Uvicorn/Gunicorn, ORJSONResponse, slowapi rate limiting |
| Database | DuckDB (spatial extension) + Parquet columnar storage |
| ML/Analytics | HDBSCAN, LightGBM, Isolation Forest, OR-Tools CP-SAT, statsmodels, scipy |
| Logging | structlog (JSON structured logging) |
| Frontend | Next.js 16, React 19, TypeScript 6, Zustand, TanStack Query |
| Maps | deck.gl 9.3, MapLibre GL 5, H3-js, react-map-gl |
| AI Chat | Groq (primary) + Google Gemini (fallback), Vercel AI SDK |
| Styling | Tailwind CSS 4, Radix UI primitives, Lucide icons |
| Monitoring | Prometheus metrics at `/metrics` |
| Containerization | Multi-stage Docker (Node 24 + Python 3.11) |
| Package Management | uv (backend), pnpm 9 (frontend) |

## Features

### Spatial Intelligence
- **HDBSCAN Hotspot Clustering** — 138 clusters on H3 hexagonal cells, validated with Getis-Ord Gi* (p<0.05)
- **Congestion Impact Score (CIS)** — Multi-factor scoring converting violations to economic cost (₹/month)
- **Congestion Corridors** — Graph analysis detecting cascading congestion chains across adjacent zones
- **Graph-Laplacian Diffusion** — Models how congestion spreads spatially between zones over time

### Predictive Analytics
- **LightGBM Violation Forecasting** — Next-day zone-level predictions with walk-forward validation
- **Emerging Hotspot Detection** — Mann-Kendall trend tests on H3 cells for early warning
- **Anomaly Detection** — Isolation Forest on zone statistics to flag unusual activity spikes/dips
- **Compound Anomaly Zones** — Cross-referencing parking clusters with ASTraM transit events

### Causal & Optimization
- **DiD Causal Analysis** — Difference-in-Differences measuring actual enforcement effectiveness
- **CP-SAT Optimal Dispatch** — Constraint-based officer scheduling across zones and time slots
- **Displacement Simulation** — What-if modeling of enforcement spillover effects
- **What-If Simulation** — Real-time slider for projected violation reduction per officer deployed

### Operational Tools
- **Patrol Route Optimization** — OSRM-powered multi-stop route through priority zones
- **Beat Sheet Export** — CSV-downloadable patrol schedules for roll-call briefings
- **15-Minute Alert System** — Zone-specific threshold alerts matching ASTraM cadence
- **Repeat Offender Profiling** — Pattern classification (fixed-location, commuter, city-wide)

### AI Assistant (Namma Medha)
- Natural language queries → automatic tool calls (6 tools)
- Map camera control (fly-to, pin-drop, filter)
- Streaming responses with Groq/Gemini automatic failover
- Context-aware answers using live backend data

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              Next.js 16 Frontend (:3000)                     │
│  deck.gl 9 · MapLibre 5 · Zustand · TanStack Query         │
│  AI Chat (Vercel AI SDK + Groq/Gemini)                      │
│  Tailwind 4 · Radix UI · Recharts · motion                 │
└──────────────────────────┬──────────────────────────────────┘
                           │ REST + SSE (streaming chat)
┌──────────────────────────▼──────────────────────────────────┐
│         FastAPI Backend (:8000)                              │
│  21 routers · JWT auth · slowapi · GZip · Prometheus        │
│  RequestContext middleware (request_id + timing)             │
├─────────────────────────────────────────────────────────────┤
│  Service Layer (singleton AppContext)                        │
│  ScoringService · HotspotService · TemporalService          │
│  DeploymentService · ForecastService · CausalService        │
│  CongestionService · RoutingService · AlertService          │
│  PredictionService · CorridorService · AuditService         │
├─────────────────────────────────────────────────────────────┤
│  ML Layer                                                   │
│  HDBSCAN · LightGBM · IsolationForest · CP-SAT             │
│  Diffusion · Displacement · Scoring · Anomaly               │
├─────────────────────────────────────────────────────────────┤
│  Data Layer                                                 │
│  DuckDB (spatial) · Parquet (289K rows) · H3 indexing       │
│  Feature pipeline · Temporal aggregation                    │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites
- Python 3.10+ with [uv](https://docs.astral.sh/uv/)
- Node.js 24+ with [pnpm](https://pnpm.io/) 9+
- (Optional) Docker for containerized deployment

### Backend Setup

```bash
cd Gridlock-2

# Install dependencies with uv
uv sync

# Copy environment file
cp .env.example .env
# Edit .env with your API keys (GROQ_API_KEY, GOOGLE_API_KEY)

# Run data pipeline (first time only)
uv run python scripts/ingest.py

# Start API server
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend Setup

```bash
cd frontend

# Install dependencies
pnpm install

# Copy environment file
cp .env.local.example .env.local
# Edit with API keys

# Start dev server
pnpm dev
```

The app will be available at:
- Frontend: http://localhost:3000
- API docs: http://localhost:8000/docs
- Metrics: http://localhost:8000/metrics

### Docker (Recommended for Production)

```bash
# Build and run (serves both frontend + backend)
docker compose -f docker/docker-compose.yml up --build

# Access:
#   http://localhost:3000  — Dashboard
#   http://localhost:8000  — API + Swagger docs
```

The Docker image uses a multi-stage build:
1. Stage 1: Builds Next.js frontend with pnpm (parallel)
2. Stage 2: Installs Python deps with uv (parallel)
3. Stage 3: Combines both into a slim Python 3.11 image (~4s startup)

Memory limit: 4GB. Health check at `/health` every 30s.

## API Endpoints

All endpoints live under `/api/v1` except health/metrics. Full Swagger docs at `/docs`.

| Router | Prefix | Description |
|--------|--------|-------------|
| health | `/health` | Liveness + readiness probes |
| auth | `/api/v1/auth` | JWT token issuance |
| hotspots | `/api/v1/hotspots` | HDBSCAN clusters, Gi* validated |
| temporal | `/api/v1/temporal` | Heatmap, trends, peak hours |
| alerts | `/api/v1/alerts` | 15-min threshold alerts |
| forecast | `/api/v1/forecast` | Weekly forecasting, emerging hotspots |
| deployment | `/api/v1/deployment` | Officer recommendations |
| congestion | `/api/v1/congestion` | CIS scores, simulation |
| zones | `/api/v1/zones` | Police station summaries |
| h3 | `/api/v1/h3` | Hexagonal aggregation, boundaries |
| scoring | `/api/v1/scoring` | Full CIS breakdown per zone |
| routing | `/api/v1/routing` | Patrol route optimization |
| corridors | `/api/v1/corridors` | Congestion corridor detection |
| causal | `/api/v1/causal` | DiD enforcement analysis |
| offenders | `/api/v1/offenders` | Repeat offender profiles |
| prediction | `/api/v1/prediction` | LightGBM next-day forecast |
| diffusion | `/api/v1/diffusion` | Spatial spread modeling |
| anomaly | `/api/v1/anomaly` | Isolation Forest zones |
| audit | `/api/v1/audit` | Fairness, bias, blind spots |
| chat | `/api/v1/chat` | Agentic AI (SSE streaming) |
| upload | `/api/v1/upload` | CSV ingestion (authenticated) |

## Configuration

Primary config: `config/settings.yaml`

Key settings:
- Clustering: HDBSCAN min_cluster_size=5, H3 resolution=9
- Alerts: 15-minute window, zone-specific p95 thresholds
- Forecast: 4-week horizon, 95% confidence
- Deployment: Top 10 zones, 1.5× rush-hour weight
- Scoring: CIS weights (frequency 30%, peak-hour 25%, persistence 20%, severity 15%, centrality 10%)

## Project Structure

```
Gridlock-2/
├── src/
│   ├── api/          # FastAPI app, routers (21), schemas
│   ├── core/         # Config, DuckDB, types, logging, context
│   ├── data/         # Pipeline, loader (parquet)
│   ├── ml/           # ML models (14 modules)
│   ├── services/     # Business logic (13 services)
│   └── utils/        # Geo helpers, constants
├── frontend/
│   └── src/
│       ├── app/      # Next.js pages
│       ├── components/  # 40+ React components
│       ├── hooks/    # Data fetching hooks
│       ├── stores/   # Zustand state
│       └── lib/      # Utils, constants
├── data/             # Raw CSV + processed Parquet
├── models/           # Serialized prediction model
├── config/           # settings.yaml
├── docker/           # Dockerfile + compose
├── tests/            # pytest (5 suites, 80+ tests)
└── scripts/          # Ingest, train, validate, benchmark
```

## Development

```bash
# Run tests
uv run pytest

# Lint + format
uv run ruff check src/ --fix
uv run ruff format src/

# Type check
uv run mypy src/

# Frontend type check
cd frontend && pnpm type-check
```

## Team

**OutOfJam** — Flipkart Gridlock 2.0, Phase 2

- Subhash Medaka
- Akhil Mende
- Pranay Telagathoti

## License

MIT


## Team

**Flipkart Gridlock 2.0 Hackathon** — Phase 2, Theme 1: Parking-Induced Congestion

| Role | Name |
|------|------|
| Team Lead | Subhash Medaka |
| Member | Akhil Mende |
| Member | Pranay Telagathoti |

**Team:** OutOfJam

## License

MIT
