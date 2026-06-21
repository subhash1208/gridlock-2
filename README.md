# Namma Traffic Lens

> Seeing Bengaluru's parking congestion clearly.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![Next.js 16](https://img.shields.io/badge/Next.js-16-000000)
![Deck.gl 9](https://img.shields.io/badge/Deck.gl-9.3-FC4C02)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> **Coming Soon** — AI Agent Helper: Ask questions in plain English and the map responds. "Show worst zones on Tuesdays" → camera flies, clusters highlight, insights stream. Powered by DeepSeek + Gemini with 6 tool calls (filterMap, flyToZone, simulateEnforcement, getCongestion, getDeployment, getZoneDetails).

## Overview

**Namma Traffic Lens** is a full-stack parking congestion intelligence platform built for the Flipkart Gridlock 2.0 Hackathon (Phase 2, Theme 1: Parking-Induced Congestion). It transforms 298K Bengaluru parking violation records into actionable insights — detecting hotspots, quantifying congestion impact in rupees, forecasting trends, and recommending optimal enforcement deployment.

The system consists of a **Python/FastAPI backend** powering ML-driven analytics and a **React/Next.js frontend** with Deck.gl 3D geospatial visualizations and an AI-powered natural language agent.

## Key Features

- **Hotspot Detection** — HDBSCAN spatial clustering on H3-indexed hexagonal grid cells with Getis-Ord Gi* statistical validation
- **Congestion Impact Score (CIS)** — Multi-factor scoring that converts violation density into economic cost (₹/month per zone)
- **Road Capacity Modeling** — IRC:106-1990 based congestion ratio estimation with queue propagation
- **Congestion Corridors** — Graph-based detection of adjacent zone chains where congestion cascades
- **Causal Enforcement Analysis** — Difference-in-Differences (DiD) measuring whether enforcement actions actually reduced violations (with p-values and confidence levels)
- **Repeat Offender Identification** — 3,000 vehicles with 5+ violations classified by pattern (fixed-location, commuter, city-wide)
- **Violation Prediction** — LightGBM with Optuna-tuned params, temporal lags, and multi-seed averaging (R²=0.54)
- **Optimal Patrol Routing** — Greedy time-slot assignment for N officers across an 8-hour shift
- **What-If Simulation** — "Remove 50% violations from Zone X" → projected congestion reduction and savings
- **Temporal Intelligence** — Hour-of-day × day-of-week heatmaps, PELT change-point detection, weekly forecasting
- **AI Agent** — Natural language queries via DeepSeek/Gemini that trigger map camera flights and zone filters
- **Officer Deployment Recommender** — Ranked zone assignments weighted by CIS, recency, and peak hours
- **15-Minute Alert System** — Zone-specific threshold alerts matching ASTraM's operational cadence
- **3D Geospatial Visualization** — Deck.gl HeatmapLayer + ScatterplotLayer with animated pulsing markers on MapLibre basemaps

## Architecture

```
┌────────────────────────────────────────────────┐
│        React / Next.js 16 Frontend             │  :3000
│  Deck.gl 9 · MapLibre 5 · Zustand · TanStack  │
│  AI Chat (Vercel AI SDK + DeepSeek/Gemini)     │
└───────────────────────┬────────────────────────┘
                        │ REST API
┌───────────────────────▼────────────────────────┐
│       FastAPI + Gunicorn + Uvicorn Workers      │  :8000
│  /api/v1/*  ·  /health  ·  /metrics  ·  /docs  │
│  JWT Auth · slowapi Rate Limiting · Prometheus  │
└───────────────────────┬────────────────────────┘
                        │
┌───────────────────────▼────────────────────────┐
│               ML / Services Layer               │
│  src/ml/        (pure algorithms, no I/O)       │
│  src/services/  (orchestration + data loading)  │
│                                                 │
│  ┌─────────────┐ ┌──────────────┐ ┌─────────┐  │
│  │  HDBSCAN    │ │  CIS Scorer  │ │Forecast │  │
│  │  Clustering │ │  + Congestion│ │ + Alerts│  │
│  └─────────────┘ └──────────────┘ └─────────┘  │
└───────────────────────┬────────────────────────┘
                        │ DuckDB Spatial (parquet)
┌───────────────────────▼────────────────────────┐
│         data/processed/violations.parquet        │
│         289,839 rows · 37 columns · 21 MB       │
└────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+ (3.13 recommended)
- Node.js 24 LTS + pnpm 9.x (for frontend)
- Docker + Docker Compose (optional)

### Backend

```bash
cd Gridlock-2

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.example .env          # Windows
# cp .env.example .env          # Linux/macOS

# Run data pipeline (first time only)
python -m src.data.pipeline

# Start API server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend

```bash
cd frontend

# Install dependencies
pnpm install

# Start development server
pnpm dev
```

Open **http://localhost:3000** for the dashboard and **http://localhost:8000/docs** for API documentation.

### Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

## API Endpoints

Interactive documentation: **http://localhost:8000/docs** (Swagger UI) | **http://localhost:8000/redoc**

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service health and version |
| `/api/v1/hotspots` | GET | HDBSCAN cluster centroids with CIS scores |
| `/api/v1/hotspots/summary` | GET | Cluster summary statistics |
| `/api/v1/temporal/heatmap` | GET | Hour × day-of-week violation counts |
| `/api/v1/temporal/trends` | GET | Daily/weekly violation trends |
| `/api/v1/alerts` | GET | Active 15-minute congestion alerts |
| `/api/v1/forecast/{zone}` | GET | Weekly violation forecast per zone |
| `/api/v1/deployment/recommendations` | GET | Officer deployment priority list |
| `/api/v1/congestion/zones` | GET | All zones ranked by congestion ratio |
| `/api/v1/congestion/summary` | GET | City-wide congestion metrics |
| `/api/v1/congestion/simulate` | POST | What-if enforcement simulation |
| `/api/v1/corridors` | GET | Congestion corridor chains (graph analysis) |
| `/api/v1/causal/events` | GET | Enforcement effectiveness (DiD analysis) |
| `/api/v1/offenders` | GET | Repeat offender profiles and patterns |
| `/api/v1/prediction/next-day` | GET | Next-day violation count forecast (LightGBM) |
| `/api/v1/routing/schedule` | GET | Optimal patrol routing schedule |
| `/api/v1/zones` | GET | Police station zone summaries |
| `/api/v1/h3/cells` | GET | H3 hexagonal grid cell data |
| `/api/v1/upload` | POST | Upload new violation data (CSV) |
| `/metrics` | GET | Prometheus metrics |

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| API | FastAPI 0.115 + Gunicorn + Uvicorn |
| Frontend | Next.js 16 + React 19 + TypeScript 6 |
| Visualization | Deck.gl 9 + MapLibre GL JS 5 + react-map-gl 8 |
| State Management | Zustand 5 + TanStack Query 5 |
| AI Agent | Vercel AI SDK + DeepSeek Chat + Google Gemini (failover) |
| Styling | Tailwind CSS 4 + shadcn/ui |
| Database | DuckDB Spatial (serverless, reads parquet) |
| Clustering | HDBSCAN 0.8.44 + H3 hexagonal indexing |
| Spatial Statistics | esda (Getis-Ord Gi*) + libpysal |
| Forecasting | statsmodels (Exponential Smoothing) + ruptures (PELT) |
| Prediction | LightGBM (Optuna-tuned, multi-seed averaging) |
| Causal Analysis | statsmodels OLS (Difference-in-Differences) |
| Graph Analysis | NetworkX (congestion corridor detection) |
| Emerging Hotspots | pyMannKendall (nonparametric trend detection) |
| Congestion Model | IRC:106-1990 road capacity + triangular queue propagation |
| Rate Limiting | slowapi |
| Monitoring | prometheus-fastapi-instrumentator |
| Logging | python-json-logger (structured JSON) |
| Testing | pytest + httpx + hypothesis (property-based) |
| Deployment | Docker (non-root, health checks) |
| Package Management | uv (Python) + pnpm (Node.js) + mise (runtime versions) |

## Dataset

298K parking violation records from the Bengaluru ASTraM enforcement system (November 2023 - May 2024). After deduplication (same vehicle + same H3 res-10 cell + within 30 minutes), the clean dataset contains **289,839 records across 37 columns**.

Key fields: GPS coordinates, violation type (WRONG PARKING, NO PARKING, PARKING NEAR CROSSING, PARKING IN MAIN ROAD), vehicle type, police station jurisdiction, junction name, and timestamp.

Geographic coverage: Bengaluru metropolitan area (lat 12.8-13.2, lon 77.4-77.8).

## Project Structure

```
Gridlock-2/
├── src/
│   ├── api/            # FastAPI routers, schemas, middleware
│   ├── core/           # Config, logging, security, DuckDB manager
│   ├── dashboard/      # Dash app (backup visualization)
│   ├── data/           # ETL pipeline and data loader
│   ├── ml/             # Pure ML algorithms (no I/O, unit-testable)
│   │   ├── clustering.py       # HDBSCAN on H3 centroids
│   │   ├── congestion.py       # Road capacity + propagation model
│   │   ├── corridors.py        # Graph-based corridor chain detection
│   │   ├── causal.py           # Difference-in-Differences enforcement analysis
│   │   ├── offenders.py        # Repeat offender identification + classification
│   │   ├── prediction.py       # LightGBM violation count prediction
│   │   ├── routing.py          # Optimal patrol routing (greedy assignment)
│   │   ├── displacement.py     # Enforcement displacement detection
│   │   ├── scoring.py          # CIS computation
│   │   ├── spatial_stats.py    # Getis-Ord Gi*
│   │   ├── temporal.py         # Heatmaps + PELT change points
│   │   └── forecasting.py      # Exponential smoothing
│   ├── services/       # Service orchestrators (data → ML → response)
│   └── utils/          # Constants, geo helpers (H3, haversine)
├── frontend/           # React / Next.js 16 + Deck.gl 9
│   ├── src/
│   │   ├── app/        # App Router pages + API routes
│   │   ├── components/ # Map, KPI cards, charts, AI chat panel
│   │   ├── hooks/      # TanStack Query hooks
│   │   └── stores/     # Zustand state stores
│   └── package.json
├── data/
│   ├── raw/            # Original CSV (read-only)
│   ├── processed/      # violations.parquet (289K rows, 37 cols)
│   └── interim/        # Intermediate pipeline artifacts
├── config/
│   └── settings.yaml   # Non-secret runtime configuration
├── tests/
│   ├── test_api/       # FastAPI endpoint tests
│   ├── test_ml/        # ML algorithm unit tests
│   └── fixtures/       # Sample data for test isolation
├── scripts/            # Utility scripts (ingest, validate, benchmark)
├── notebooks/          # EDA and exploration
├── docker/
│   ├── Dockerfile      # python:3.11-slim, non-root user
│   ├── docker-compose.yml
│   └── start.sh
├── requirements.txt    # Production dependencies (pinned)
├── requirements-dev.txt # Dev/test dependencies
├── pyproject.toml      # Ruff, mypy, pytest, coverage config
├── Makefile            # Task runner (make help for all targets)
└── .env.example        # Environment variable template
```

## Configuration

**`config/settings.yaml`** — non-secret runtime settings:

```yaml
data:
  processed_path: data/processed
  parquet_filename: violations.parquet

clustering:
  min_cluster_size: 5
  min_samples: 3
  h3_resolution: 9

alerts:
  quantile_threshold: 0.75
  interval_seconds: 900

scoring:
  weights:
    frequency: 0.30
    severity: 0.10
    peak_hour: 0.25
    centrality: 0.10
    congestion: 0.25
```

**`.env`** — secrets (copy from `.env.example`):

```
JWT_SECRET=change-me-in-production
LOG_LEVEL=INFO
DEEPSEEK_API_KEY=your-key-here
GOOGLE_API_KEY=your-key-here
```

## Testing

```bash
# Full test suite
make test

# With coverage
pytest --cov=src --cov-report=term-missing

# ML unit tests only
pytest tests/test_ml/ -v

# API integration tests
pytest tests/test_api/ -v
```

81 tests passing. Coverage target: 60% (enforced in `pyproject.toml`).

## Makefile Targets

```bash
make help        # Show all available targets
make install     # Install production + dev dependencies
make pipeline    # Run data pipeline
make validate    # Validate processed data
make test        # Run pytest suite
make lint        # Run ruff linter
make api         # Start FastAPI server
make dashboard   # Start Dash dashboard
make docker      # Build and run Docker containers
make benchmark   # Run performance benchmarks
make clean       # Remove __pycache__, .pytest_cache, etc.
```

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
