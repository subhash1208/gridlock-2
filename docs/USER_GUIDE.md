# Namma Traffic Lens v1.2.1 — User Guide

> How to use the parking congestion intelligence dashboard.

## Getting Started

Open the dashboard at `http://localhost:3000`. The app has three main tabs in the navigation bar: **Map**, **Analytics**, and **Deploy**. An AI assistant (Namma Medha) is available as a floating chat panel on the Map tab.

---

## 1. Map Tab

The Map tab provides a full-screen interactive 3D visualization of Bengaluru's parking violation hotspots.

### Hotspot Clusters

- **Colored circles** on the map represent violation hotspot clusters detected by HDBSCAN spatial analysis
- Circle **size** = violation count; **color** = severity (red ≥75%, amber ≥65%, green <65%)
- **Click** any cluster to see: zone name, violation count, severity score, H3 cell ID
- Clusters are rendered using deck.gl ScatterplotLayer with animated pulsing for high-severity zones

### Floating KPI Bar (Top)

The transparent pill bar at the top center shows:
- **Clusters** — Total HDBSCAN hotspot clusters (e.g., 138)
- **Impact** — Estimated daily economic cost of parking congestion (in ₹)
- **Peak** — Hour with most violations across all zones
- **Alerts** — Zones currently exceeding their 15-minute violation threshold

### Patrol Route

When available, the map displays an OSRM-optimized patrol route connecting the top-5 priority zones. This shows the recommended path for patrol vehicles to cover maximum-impact areas in minimum travel time.

### Minimap

A corner minimap shows the current viewport position within the larger Bengaluru map, helping with orientation when zoomed in.

### Satellite Toggle

Click the layer icon in the map controls to switch between:
- **Dark** basemap (default, optimized for data visualization)
- **Light** basemap (better for daytime use)
- **Satellite** imagery (see real roads and buildings)

The basemap auto-syncs with the app's light/dark theme.

### Map Interactions

- **Scroll** — Zoom in/out
- **Click + Drag** — Pan the map
- **Right-click + Drag** — Tilt/rotate for 3D perspective
- **Click cluster** — See details popup

---

## 2. Analytics Tab

The Analytics tab has four sub-tabs accessible via pill buttons at the top.

### 2.1 Overview

**Vehicle-Hours KPI** — Top banner showing estimated vehicle-hours lost to parking congestion citywide.

**Hour × Day-of-Week Heatmap** — Grid visualization showing when violations peak. Darker cells = more violations. Rows = hours (0–23), columns = days (Mon–Sun). Useful for identifying patterns like "Tuesday 10–11 AM is worst."

**Daily Violation Trend** — 151-day line chart with a draggable brush control to zoom into date ranges. Shows overall trajectory and seasonal patterns.

**Top Zones by Violation Count** — Horizontal bar chart of the 12 highest-violation zones. Click a bar to filter the entire dashboard to that zone.

**Hotspot Clusters Table** — Table view of top 10 clusters sorted by violation count, showing zone, count, severity %, and H3 cell ID.

**Hourly Sparkline** — 24-bar mini chart showing the violation distribution across hours of the day. Peak hours are highlighted.

### 2.2 Patterns & Hotspots

**CIS Score Breakdown** — Progress bars showing the 5 components of the Congestion Impact Score for the top hotspot: frequency, severity, peak-hour fraction, centrality, persistence.

**Corridor List** — Detected congestion corridors (chains of adjacent zones where congestion cascades). Shows corridor zones, total violations, and chain length.

**Offender Table** — Repeat offenders (vehicles with 5+ violations) classified by pattern type: fixed-location, commuter, or city-wide.

**Rank Comparison** — Side-by-side zone ranking comparison (e.g., by violation count vs CIS score) to identify zones that rank differently by different metrics.

**Congestion Zones** — Map-linked list of zones with their congestion level classification (LOW/MODERATE/HIGH/CRITICAL).

**Violation Risk** — Zone-level risk assessment combining multiple signals (trend, severity, persistence).

### 2.3 AI Intelligence

**Prediction Chart** — LightGBM next-day violation forecast with confidence band. Shows predicted vs actual for model validation.

**Date/Time Picker** — Select a specific future date/time to see predicted violation counts per zone.

**Diffusion Forecast** — Graph-Laplacian spatial spread model showing which zones are likely to see congestion spillover from neighbors. Shows spread probability and predicted change.

**Emerging Hotspots** — H3 cells with statistically significant upward trends (Mann-Kendall test), indicating new problem areas forming before they become chronic.

**Anomaly Zones** — Zones flagged by Isolation Forest as having unusual patterns (SPIKE = unexpectedly high, DIP = unexpectedly low). Shows z-score and anomaly type.

**Displacement Simulation** — Models what happens when enforcement in one zone pushes violations to neighboring zones.

**Backtest Chart** — Walk-forward validation results showing prediction model performance across time folds.

**ASTraM Correlation** — Cross-reference between parking violations and ASTraM transit events (bus delays, ambulance blockages).

**Compound Anomalies** — Zones where multiple anomaly signals coincide (spikes + cluster growth + temporal shifts).

**Coverage Gaps** — Areas with high violation density but low enforcement presence.

### 2.4 Enforcement Audit

**Blind Spots** — Geographic areas with violations but zero or minimal enforcement visits.

**Causal Timeline** — DiD analysis results showing enforcement interventions and their measured causal effects. Each entry shows: zone, intervention week, % reduction, p-value, confidence level.

**Fairness Index** — Audit of enforcement equity across zones. Flags if certain zones receive disproportionate enforcement relative to their violation severity.

### Filter Controls

Both the Analytics and Deploy tabs share a sticky filter bar:
- **Zone selector** — Searchable dropdown to filter to one zone or "All zones"
- **Period selector** — Last 30/60/90/180/365 days
- **Refresh button** — Force re-fetch all data
- **Integrity Badge** — Shows data pipeline health status

---

## 3. Deploy Tab

The Deploy tab provides actionable enforcement recommendations and planning tools.

### Officer Deployment Recommendations

Priority-ranked cards showing where to deploy officers:
- **Rank badge** — 1–N priority order (top 3 color-coded by urgency)
- **Zone name** + recommended deployment time window
- **Priority score** — 0–100 based on CIS, recency, and peak-hour overlap
- **Rationale** — Natural language explanation of why this zone ranks high
- **Expected violations** + officers recommended
- **Progress bar** — Visual priority indicator

### What-If Simulation

Interactive tool for planning scenarios:
1. **Select a zone** from the searchable dropdown
2. **Adjust the officer slider** (1–10 additional officers)
3. See real-time results:
   - **Reduction %** — Projected violation decrease
   - **Baseline → Predicted** — Before/after numbers
   - **Confidence interval** (when API provides it)
   - **Displacement risk** — Warning if violations may shift to neighbors
4. **"Explain This Result"** button generates a streaming narrative analysis covering:
   - Economic benefit (₹ saved)
   - Per-officer contribution (~9% each, diminishing after 6)
   - Peak-hour deployment recommendation
   - Total violations prevented

### Quick Dispatch

One-click dispatch notification for the top recommended zone, showing officer count and optimal time window.

### Advanced Dispatch (Collapsible Section)

Click "Advanced Dispatch & Scheduling" to expand:

**Routing Schedule** — OSRM-optimized patrol assignments: "Officer 1 → Zone A 8–10AM, Zone B 10–12PM..."

**Beat Sheet Export** — Generate a CSV patrol schedule for roll-call briefings. Downloadable directly from the browser.

**CP-SAT Dispatch** — Constraint-based optimal officer allocation using Google OR-Tools. Accounts for travel time, zone capacity, shift length, and priority weighting.

**Workload Balance** — Visual display of work distribution across officers to ensure equitable assignment.

---

## 4. AI Chat (Namma Medha)

The floating chat panel in the bottom-right corner of the Map tab provides a natural-language interface to the entire system.

### How to Use

1. Click the chat icon (🧠) to expand the panel
2. Type your question in plain English
3. The AI will:
   - Call backend tools to fetch live data
   - Animate the map (fly to zones, drop pins)
   - Stream a response with relevant insights

### Example Questions

**Zone Intelligence:**
- "Which zone has the most violations?"
- "Show me Koramangala" → map flies to Koramangala
- "What's the congestion score for Upparpet?"
- "Compare Halasur vs Indiranagar"

**Temporal Patterns:**
- "Which zones are worst on Tuesdays?"
- "When is the peak hour for violations?"
- "Show me the trend for last 30 days"

**Predictions & Forecasting:**
- "What will violations look like tomorrow in Whitefield?"
- "Are there any emerging hotspots?"
- "Which zones are getting worse?"

**Deployment & Simulation:**
- "Where should we deploy officers right now?"
- "What happens if we add 3 officers to Upparpet?"
- "What's the recommended patrol route?"

**Enforcement Analysis:**
- "Did enforcement in Halasur actually work?"
- "Who are the repeat offenders in Koramangala?"
- "Show me congestion corridors"

### Capabilities

The AI has access to 6 tool functions:
- **getCongestion** — Retrieve zone CIS scores and rankings
- **getDeployment** — Fetch officer deployment recommendations
- **getZoneDetails** — Zone-specific metrics and stats
- **flyToZone** — Move the map camera to any zone
- **filterMap** — Apply filters (zone, time, day)
- **simulateEnforcement** — Run what-if scenarios

### Tips

- Be specific about zones — use full police station names (e.g., "Upparpet" not "that area downtown")
- The AI understands context — follow-up questions reference the previous answer
- Map actions happen automatically — no need to manually navigate after asking a location question
- Responses stream in real-time with a typewriter effect

---

## Keyboard Shortcuts & Tips

- **Zone search** — The zone dropdown supports type-ahead search. Start typing to filter.
- **Brush zoom** — On the trend chart, click and drag on the brush area to zoom into a date range.
- **Theme** — Toggle dark/light mode from the navbar for comfortable viewing.
- **Responsive** — The app adapts to mobile, tablet, and desktop viewports.

---

## Data Sources

- **Violations:** 289,839 records from Bengaluru Traffic Police ASTraM system (Nov 2023 – May 2024)
- **ASTraM Events:** Transit event data (bus arrivals, ambulance movements)
- **Zones:** 54 police station jurisdictions across Bengaluru
- **H3 Grid:** Resolution 9 hexagonal cells (~174m edge length)

---

*Namma Traffic Lens v1.2.1 — Team OutOfJam, Flipkart Gridlock 2.0*


---

## 5. Theme Toggle (Light/Dark Mode)

Click the **sun/moon icon** in the top-right of the navigation bar to switch between dark and light modes. All UI elements, map tiles, and chart labels adapt automatically.

## 6. Explain Buttons

Several visualizations have a purple **"? EXPLAIN"** button that provides a detailed, typewriter-animated explanation of the results shown:

- **Patrol Route** (Map tab) — Explains route zones, distance, timing, and impact
- **Enforcement Fairness Index** (Analytics → Enforcement Audit) — Explains Gini score and zone imbalance
- **Displacement Simulation** (Analytics → AI Intelligence) — Explains spillover predictions
- **KPI Bar** (top of Map) — Hover any metric for a tooltip explaining what it measures

## 7. AI Chat (Namma Medha)

Click the **"Ask Namma Medha"** button (bottom-right of Map tab) to open the AI assistant.

### Example Questions

| Question | What happens |
|----------|-------------|
| "What's the worst zone?" | Returns Upparpet data + flies map there |
| "Show me top 5 hotspots" | Lists clusters by violation count |
| "Predict tomorrow's violations" | Shows ML forecast for top zones |
| "Are there active alerts?" | Lists zones exceeding thresholds |
| "Where should we deploy officers?" | Returns optimal deployment plan |
| "Fly to Koramangala" | Animates map camera to that zone |
| "What's the economic impact?" | Shows congestion cost summary |

### Tips
- Conversations reset when you close the chat window
- After 4 exchanges (8 messages), a "New Chat" prompt appears
- The AI calls internal tools to get live data — responses reflect current analytics
- If one question fails, try rephrasing — the LLM sometimes misroutes tool calls
