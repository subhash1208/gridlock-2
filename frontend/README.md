# Namma Traffic Lens — Frontend

React 19 + Next.js 16 + Deck.gl 9 geospatial dashboard for Bengaluru parking congestion intelligence.

## Quick Start

```bash
cd Gridlock-2/frontend

# 1. Install dependencies (requires Node.js 24+)
pnpm install

# 2. Configure API URL (defaults to http://localhost:8000)
cp .env.local.example .env.local
# Edit NEXT_PUBLIC_API_URL if your API runs elsewhere

# 3. Start dev server
pnpm dev
# → http://localhost:3000
```

Make sure the FastAPI backend is running first:
```bash
# From Gridlock-2/ root
uvicorn src.api.main:app --reload --port 8000
```

## Tech Stack

| Layer | Library |
|-------|---------|
| Framework | Next.js 16 (App Router + Webpack) |
| Language | TypeScript 6 |
| 3D Maps | Deck.gl 9.3 (HeatmapLayer + ScatterplotLayer + LightingEffect) |
| Basemap | react-map-gl 8 + MapLibre GL JS 5 (OSM tiles, no token) |
| AI Agent | Vercel AI SDK + DeepSeek Chat + Google Gemini (failover) |
| State | Zustand 5 (global) + TanStack Query 5 (server) |
| Styling | Tailwind CSS 4 |
| Components | shadcn/ui + Radix UI primitives |
| Animations | Motion 12 (alert toasts) + react-countup (KPIs) |
| Icons | Lucide React |
| Package Manager | pnpm 9 |

## Project Structure

```
src/
├── app/
│   ├── layout.tsx        # Root layout, Inter + JetBrains Mono fonts
│   ├── page.tsx          # Main dashboard (3 tabs: Map/Analytics/Deploy)
│   ├── api/chat/route.ts # AI agent backend (DeepSeek + Gemini + 6 tools)
│   └── globals.css       # Tailwind 4 + animations (radar-pulse, pin-drop)
├── components/
│   ├── HotspotMap.tsx    # Deck.gl HeatmapLayer + ScatterplotLayer + pulsing
│   ├── PulseOverlay.tsx  # CSS sonar wave animation on top-5 clusters
│   ├── ClusterInfoCard.tsx # Framer Motion spring card on cluster click
│   ├── AIChatPanel.tsx   # Expandable floating AI chat (useChat + tool calls)
│   ├── TimeSlider.tsx    # Hour playback slider with play/pause
│   ├── cards/KPICard.tsx # Animated count-up with trend indicators
│   ├── layout/Navbar.tsx # App name + tab triggers + API status dot
│   └── ui/              # shadcn/ui primitives (card, badge, button, etc.)
├── hooks/               # TanStack Query hooks (useHotspots, useTemporal, etc.)
├── stores/              # Zustand stores (filter, alert, toast)
├── lib/                 # api.ts, constants.ts, utils.ts
└── types/               # TypeScript interfaces matching Pydantic schemas
```

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| Map View | Full-bleed Deck.gl map + floating glass KPI bar + AI chat panel + time slider |
| Analytics | Bento grid: hour×day heatmap, daily trend, zone bars, cluster table |
| Deploy | Officer deployment recommendations + what-if simulation slider |

## AI Agent Tools

The AI chat panel (bottom-right on Map tab) supports 6 tool calls:

| Tool | Action |
|------|--------|
| `filterMap` | Filter map markers by zone, violation type, or time range |
| `flyToZone` | Animate camera flight to a specific zone + drop pin |
| `simulateEnforcement` | Run what-if scenario on congestion reduction |
| `getCongestion` | Fetch zone congestion rankings |
| `getDeployment` | Fetch officer deployment recommendations |
| `getZoneDetails` | Get detailed stats for a specific zone |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | FastAPI backend base URL |
| `DEEPSEEK_API_KEY` | — | DeepSeek Chat API key (for AI agent) |
| `GOOGLE_API_KEY` | — | Google Gemini API key (failover) |

## Build for Production

```bash
pnpm build
pnpm start
```

## Team

**Namma Traffic Lens** by OutOfJam — Subhash Medaka, Akhil Mende, Pranay Telagathoti
