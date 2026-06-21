# How to Run Namma Traffic Lens

## What You Need

- Python (version 3.10 or newer) — download from https://python.org
- Node.js (version 24 or newer) — download from https://nodejs.org
- A web browser (Chrome recommended)

## Option 1: Quick Start (Recommended)

### Step 1: Download the code

```
git clone https://github.com/subhash1208/Gridlock-2.git
cd Gridlock-2
```

### Step 2: Install backend

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3: Set up configuration

```
copy .env.example .env
```

### Step 4: Process the data

```
python -m src.data.pipeline
```

You'll see output showing 289,839 records processed. This only needs to run once.

### Step 5: Start the application

Open **two terminal windows**:

**Terminal 1 — Backend:**
```
.venv\Scripts\activate
uvicorn src.api.main:app --port 8000
```

Wait until you see "FastAPI app created: 28 route(s) registered"

**Terminal 2 — Frontend:**
```
cd frontend
npm install -g pnpm
pnpm install
pnpm dev
```

Wait until you see "Ready on http://localhost:3000"

### Step 6: Open the dashboard

Go to **http://localhost:3000** in your browser (Chrome recommended).

## Option 2: Docker (One Command)

If you have Docker installed:

```
docker compose -f docker/docker-compose.yml up --build
```

Then open **http://localhost:8050** in your browser.

## What You'll See

### Map View (Default Tab)
- A dark map of Bengaluru showing violation hotspots as colored circles
- Bigger/redder circles = higher congestion impact
- Pulsing rings on the top 5 worst zones
- A warm heatmap glow showing violation density
- Click any marker to see zone details (violation count, congestion score, peak hours)
- A floating AI chat box (bottom-right) — try asking:
  - "Show me the worst zones"
  - "What's happening in Koramangala?"
  - "Simulate 50% enforcement in Upparpet"
- Time slider at the bottom — drag to filter by hour of day

### Analytics Tab
- **Heatmap**: Which hours and days have the most violations (peak = 10-11 AM weekdays)
- **Trend chart**: Daily violation counts over 7 months
- **Zone ranking**: Worst police station jurisdictions by violation count
- **Congestion corridors**: Chains of adjacent zones creating cascading congestion
- **Enforcement effectiveness**: Causal analysis showing which deployments actually worked (Difference-in-Differences with p-values)
- **Repeat offenders**: Top vehicles with 5+ violations, classified by pattern (fixed-location, commuter, city-wide)

### Deploy Tab
- **Officer deployment recommendations**: Ranked list of where to send officers
- **Patrol routing schedule**: Optimal time-slot assignments per officer
- **What-if simulation**: "Reduce violations by X%" → shows projected congestion reduction and rupee savings
  - Select a zone and adjust the officer count slider (1-10)
  - See projected violation reduction % and violations saved
  - Click "Explain This Result" for an AI-generated narrative with economic impact breakdown, per-officer contribution (~9% each), and peak-hour deployment recommendations
- **Violation prediction**: Next-day forecasts per zone per hour

## API Documentation

Once the backend is running, explore all 28 endpoints interactively at:
**http://localhost:8000/docs**

Key endpoints to try:
- `GET /api/v1/hotspots/summary` — Top hotspot clusters with CIS scores
- `GET /api/v1/corridors` — Congestion corridor chains
- `GET /api/v1/causal/events` — Enforcement effectiveness results
- `GET /api/v1/offenders` — Repeat offender profiles
- `GET /api/v1/prediction/next-day` — Tomorrow's violation forecast
- `GET /api/v1/routing/schedule` — Optimal patrol routing
- `POST /api/v1/congestion/simulate` — What-if enforcement scenarios

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "pip install fails" | Make sure you activated the virtual environment first |
| Map shows no data | The backend must be running (Terminal 1). Check http://localhost:8000/health |
| Frontend won't start | Make sure Node.js 24+ is installed. Run `node --version` to check |
| Docker build fails | Make sure Docker Desktop is running, then try again |
| "Module not found" errors | Run `pip install -r requirements.txt` again |

## Summary of Services

| Service | URL | What It Shows |
|---------|-----|---------------|
| Frontend Dashboard | http://localhost:3000 | Interactive map + analytics + deployment |
| API Documentation | http://localhost:8000/docs | All 28 endpoints with "Try it out" |
| Health Check | http://localhost:8000/health | System status |
| Dash Backup | http://localhost:8050 | Alternative Plotly dashboard (Docker only) |

---

Team OutOfJam — Subhash Medaka, Akhil Mende, Pranay Telagathoti
Flipkart Gridlock 2.0 | Phase 2 | Theme 1: Parking-Induced Congestion
