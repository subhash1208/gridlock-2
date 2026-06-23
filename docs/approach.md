# Namma Traffic Lens v1.2.1 — Technical Approach

> ML pipeline, data engineering, and agentic AI architecture.

## 1. Data Pipeline

### 1.1 Ingestion

Raw data: 298,450 parking violation records from Bengaluru's ASTraM enforcement system (Nov 2023 – May 2024). After deduplication and validation: **289,839 clean records**.

```
data/raw/violations_raw.csv  →  scripts/ingest.py  →  data/processed/violations.parquet
data/raw/astram_events.csv   →  loader             →  astram_events.parquet
```

The pipeline (`src/data/pipeline.py`) performs:
1. **CSV/Parquet loading** — Columnar Parquet for 10× faster reads via DuckDB
2. **Schema validation** — Enforces required columns (lat, lon, timestamp, zone, vehicle_no)
3. **Geocoding cleanup** — Removes records outside Bengaluru bounding box
4. **H3 indexing** — Assigns each violation to a resolution-9 H3 hexagonal cell (~174m edge)
5. **Temporal feature extraction** — Derives `hour`, `day_of_week`, `week`, `month` from timestamps
6. **DuckDB spatial extension** — Loads Parquet into in-memory DuckDB with spatial indexes

### 1.2 Feature Engineering

The feature pipeline builds zone-level and cell-level aggregations:

| Feature Group | Examples |
|--------------|----------|
| Temporal lags | 1-day, 7-day, 14-day violation counts per zone |
| Rolling stats | 7-day mean, std, max violations |
| Cyclical encoding | sin/cos hour-of-day, day-of-week |
| Severity scores | Weighted violation type severity (config-driven) |
| Spatial features | H3 ring neighbor counts, centroid distances |
| Peak-hour fraction | % of violations during 9AM–2PM |
| Persistence | Consecutive days with violations above threshold |

### 1.3 Temporal Aggregation

- **15-minute windows** for real-time alerts (matching ASTraM cadence)
- **Hourly** for heatmap visualization and prediction
- **Daily** for trend analysis and LightGBM forecasting
- **Weekly** for MSTL/ETS forecasting and emerging hotspot detection

## 2. ML Pipeline

### 2.1 HDBSCAN Spatial Clustering

**Module:** `src/ml/clustering.py`

Discovers natural violation clusters without requiring a fixed cluster count:
- Input: H3 resolution-9 cell violation counts
- Algorithm: HDBSCAN (`min_cluster_size=5`)
- Output: 138 distinct hotspot clusters across 54 police zones
- Validation: Getis-Ord Gi* hot/cold spot test (p < 0.05 significance)

Why HDBSCAN over DBSCAN/K-Means:
- Handles Bengaluru's 5–10× density variation between commercial and residential zones
- No need to pre-specify cluster count
- Identifies noise points (one-off violations that don't form patterns)

### 2.2 LightGBM Violation Prediction

**Module:** `src/ml/prediction.py`

Predicts next-day violation counts per zone per hour.

Architecture:
- **Features:** ~100 engineered features (temporal lags, rolling stats, cyclical time, spatial neighbors)
- **Hyperparameter tuning:** Optuna with 100-trial optimization
- **Averaging:** Multi-seed (5 seeds) for variance reduction
- **Walk-forward validation:** 4-fold temporal split (no data leakage)
- **Metric:** R² = 0.54 on held-out test (zone-level daily), R² = 0.94 on aggregate

Key hyperparameters:
```
n_estimators: 1000, max_depth: 8, learning_rate: 0.03
num_leaves: 63, min_child_samples: 20, subsample: 0.8
colsample_bytree: 0.7, reg_alpha: 0.1, reg_lambda: 1.0
```

### 2.3 Isolation Forest Anomaly Detection

**Module:** `src/ml/anomaly.py`

Detects zones with statistically unusual violation patterns:
- Input: Zone-level statistics (count, severity, peak fraction, persistence)
- Algorithm: Isolation Forest (`contamination=0.1`)
- Output: Anomaly score per zone + binary classification (SPIKE or DIP)
- Extension: **Compound anomaly detection** cross-references parking clusters with ASTraM transit events (ambulance blockage, nearby incidents)

### 2.4 Difference-in-Differences (DiD) Causal Analysis

**Module:** `src/ml/causal.py`

Measures whether enforcement actions actually reduced violations:
1. Detect intervention periods (weeks with >30% violation drop in a zone)
2. Find matched control zones (similar pre-intervention trends via propensity matching)
3. Estimate Average Treatment Effect (ATE) using DiD regression
4. Report p-value, confidence level (HIGH/MEDIUM/LOW), and effect magnitude

This answers: "Did deploying officers to Halasur in Week 15 actually work?" → "Yes, 56% reduction (p=0.04, MEDIUM confidence)."

### 2.5 Graph-Laplacian Diffusion Model

**Module:** `src/ml/diffusion.py`

Models how congestion spreads spatially between adjacent zones over time:

1. **Build adjacency matrix** — Gaussian kernel on zone centroid distances (`σ = sigma_m` meters)
2. **Train diffusion parameters:**
   - `α` (self-persistence): how much violation intensity persists locally
   - `β` (spread rate): how much spills to neighbors
3. **Diffuse step:** `predicted = α × current + β × (W @ current)`
4. **Evaluation:** Skill % vs naive persistence baseline, direction accuracy

Output: Per-zone spread probability and predicted next-week violations.

### 2.6 CP-SAT Constraint Optimization

**Module:** `src/services/deployment_service.py` (uses OR-Tools)

Optimally assigns officers to zones and time slots:

**Objective:** Maximize coverage of high-priority violation windows  
**Constraints:**
- Each officer works exactly one 8-hour shift
- Minimum response time between zones (travel feasibility)
- Zone capacity limits (max officers per zone)
- Workload balance (no officer assigned >2 zones)
- Priority weighting by CIS score × time-of-day demand

Solver: Google OR-Tools CP-SAT with 30-second timeout.

### 2.7 Additional ML Components

| Module | Algorithm | Purpose |
|--------|-----------|---------|
| `scoring.py` | Weighted composite | Congestion Impact Score (CIS) |
| `congestion.py` | IRC:106-1990 queue model | Road capacity estimation |
| `corridors.py` | NetworkX graph analysis | Congestion corridor chains |
| `displacement.py` | Spatial spillover model | Enforcement displacement effects |
| `patterns.py` | PELT change-point detection | Regime change identification |
| `offenders.py` | Frequency + location clustering | Repeat offender classification |
| `bias_correction.py` | Inverse propensity weighting | Enforcement equity adjustment |
| `spatial_stats.py` | Getis-Ord Gi*, Moran's I | Spatial autocorrelation |
| `forecasting.py` | Exponential Smoothing (ETS) | Weekly trend extrapolation |
| `temporal.py` | Mann-Kendall + MSTL | Emerging hotspot detection |
| `explainability.py` | SHAP values | Feature importance per prediction |

## 3. Congestion Impact Score (CIS)

The core scoring formula (configurable in `config/settings.yaml`):

```
CIS = 0.30 × frequency_score
    + 0.25 × peak_hour_fraction
    + 0.20 × persistence_score
    + 0.15 × severity_score
    + 0.10 × centrality_score
```

Economic translation:
```
cost_per_zone = violation_count × avg_duration_min × congestion_multiplier × cost_per_min_inr
              = count × 45min × 5.0 × ₹2.5 = ₹562.50 per violation
```

## 4. Agentic AI Chat System (Namma Medha)

**Module:** `src/api/routers/chat.py`

### Architecture

```
User Message → LLM (Groq/Gemini) → Tool Selection → Backend API Call → Formatted Response
                                                                    ↓
                                                          Map Action (fly-to, pin, filter)
```

### LLM Providers
- **Primary:** Groq (llama-based, fast inference)
- **Fallback:** Google Gemini 2.5 Flash (automatic failover on Groq failure)

### Tool Definitions (7 tools)

| Tool | Action |
|------|--------|
| `get_zone_stats` | Fetch violation count, coordinates for a specific zone |
| `get_top_hotspots` | Top N hotspot clusters ranked by severity |
| `get_predictions` | Tomorrow's violation forecasts per zone |
| `get_active_alerts` | Zones currently exceeding violation thresholds |
| `get_deployment_plan` | Optimal officer deployment recommendations |
| `fly_to_zone` | Animate map camera to zone centroid |
| `get_congestion_summary` | City-wide congestion cost and vehicle-hours data |

### Streaming

Responses stream via Server-Sent Events (SSE) to the frontend's `AIChatPanel` component, providing typewriter-style output while the LLM generates tokens.

### Window Bridge

The AI chat communicates with the map via a `window._gridlockAI` bridge:
```typescript
window._gridlockAI = {
  onFlyTo: (target) => void,     // Animate map camera
  onPinDrop: (pin) => void,      // Drop location marker
  onFilterChange: (params) => void  // Update dashboard filters
}
```

## 5. Service Architecture

The `AppContext` singleton (src/core/context.py) initializes all services once at startup:

```
AppContext (singleton)
├── DataFrame (289K rows, loaded once)
├── ScoringService (shared dependency)
├── HotspotService
├── TemporalService
├── AlertService
├── CongestionService
├── DeploymentService (depends on ScoringService)
├── PredictionService (trains LightGBM at init)
├── ForecastService
├── CausalService
├── RoutingService
├── CorridorService
├── OffenderService
└── AuditService
```

**Precomputed caches** at startup (avoids cold-start latency on first request):
- Walk-forward validation results
- Compound anomaly zones
- Emerging hotspots
- Isolation Forest anomaly scores
- Diffusion model predictions

## 6. Observability

- **structlog** — JSON structured logging with request_id correlation
- **Prometheus** — `/metrics` endpoint with latency histograms, request counts
- **Request context middleware** — Injects `request_id` + response timing into all logs
- **Health check** — `/health` endpoint with DuckDB connectivity verification


## 5. Performance Optimization

### Startup Precomputation

Heavy ML endpoints are precomputed during application startup and cached in `AppContext`:

| Endpoint | Cold (per-request) | Cached |
|----------|-------------------|--------|
| `/prediction/walk-forward` | 20-40s | <1ms |
| `/anomaly/compound-zones` | 15-29s | <1ms |
| `/forecast/emerging` | 3.5-7.6s | <1ms |
| `/anomaly/zones` | 1-6s | <1ms |
| `/diffusion/forecast` | ~1s | <1ms |

This moves ~80s of ML computation to a one-time startup cost, making all subsequent requests instant.

### Internal Tool Execution

The AI chat's tool calls execute against internal services directly (not HTTP self-calls) to avoid single-worker deadlocks during SSE streaming.

## 6. Logging & Observability

**Library:** structlog 26.x with contextvars integration

```json
{"event": "Request completed", "method": "GET", "path": "/api/v1/hotspots",
 "request_id": "a3f8c2d1-...", "status_code": 200, "duration_ms": 962.93,
 "level": "info", "logger": "src.core.request_context", "timestamp": "2026-06-23T10:33:09Z"}
```

- `structlog.contextvars` binds `request_id`, `method`, `path` per-request
- All stdlib loggers route through structlog's `ProcessorFormatter`
- JSON output to stdout for container log collection

## 7. Light/Dark Theme System

The frontend supports full light/dark mode via CSS custom properties:

- Design tokens defined in `@theme` block (`globals.css`)
- `html[data-theme="light"]` overrides all color variables
- Map tiles switch between CARTO dark-matter and positron
- Recharts axis labels use universal gray colors readable on both backgrounds
- CSS-level overrides for Tailwind utilities (`text-white`, `text-slate-*`) in light mode
