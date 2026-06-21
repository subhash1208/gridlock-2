/**
 * TypeScript interfaces mirroring the FastAPI Pydantic schemas.
 * Keep in sync with src/api/schemas/*.py on the Python side.
 */

// ── Hotspots ─────────────────────────────────────────────────────────────────

export interface HotspotResponse {
  cluster_id: number;
  lat: number;
  lon: number;
  violation_count: number;
  severity: number; // 0.0 – 1.0
  zone: string;
  h3_cell: string;
}

export interface HotspotListResponse {
  hotspots: HotspotResponse[];
  total: number;
}

// ── Temporal ─────────────────────────────────────────────────────────────────

export interface HeatmapCell {
  hour: number; // 0–23
  day_of_week: number; // 1=Mon … 7=Sun
  count: number;
}

export interface HeatmapResponse {
  data: HeatmapCell[];
  zone: string | null;
}

export interface TrendPoint {
  date: string; // YYYY-MM-DD
  count: number;
}

export interface TemporalResponse {
  heatmap: HeatmapCell[];
  trend: TrendPoint[];
  peak_hours: number[];
}

// ── Zones ────────────────────────────────────────────────────────────────────

export interface ZoneItem {
  zone: string;
  violation_count: number;
  lat: number;
  lon: number;
}

// ── Alerts ───────────────────────────────────────────────────────────────────

export type AlertPriority = "HIGH" | "MEDIUM" | "LOW";

export interface AlertItem {
  zone: string;
  count: number;
  severity: number; // 0.0 – 1.0
  timestamp: string; // ISO datetime
  priority: AlertPriority;
}

export interface AlertResponse {
  alerts: AlertItem[];
  window_start: string; // ISO datetime
  window_end: string; // ISO datetime
}

// ── Forecast ──────────────────────────────────────────────────────────────────

export type ForecastTrend = "INCREASING" | "DECREASING" | "STABLE";

export interface ForecastPoint {
  week: string; // e.g. "2025-W24"
  predicted: number;
  lower: number;
  upper: number;
}

export interface ForecastResponse {
  zone: string;
  forecast: ForecastPoint[];
  trend: ForecastTrend;
}

export interface EmergingHotspot {
  h3_cell: string;
  lat: number;
  lon: number;
  trend_pct: number;
  current_count: number;
}

// ── Deployment ────────────────────────────────────────────────────────────────

export interface DeploymentRecommendation {
  zone: string;
  deploy_time: string; // e.g. "08:00–10:00"
  expected_violations: number;
  priority_score: number; // 0.0 – 1.0
  officer_count: number;
  rationale: string;
}

export interface DeploymentResponse {
  recommendations: DeploymentRecommendation[];
  generated_at: string; // ISO datetime
}

// ── Health ────────────────────────────────────────────────────────────────────

export interface HealthResponse {
  status: string;
  version: string;
  timestamp: string;
}

// ── Shared ────────────────────────────────────────────────────────────────────

export interface ApiError {
  detail: string;
  status_code: number;
}

// ── H3 Cells ─────────────────────────────────────────────────────────────────

export interface H3CellData {
  h3_index: string;
  lat: number;
  lon: number;
  count: number;
  severity: number;
}

export interface H3AggResponse {
  cells: H3CellData[];
  total_cells: number;
  resolution: number;
}

// ── Zone Boundaries ──────────────────────────────────────────────────────────

export interface ZoneBoundary {
  zone: string;
  lat_min: number;
  lat_max: number;
  lon_min: number;
  lon_max: number;
  center_lat: number;
  center_lon: number;
  violation_count: number;
}

export interface ZoneBoundariesResponse {
  zones: ZoneBoundary[];
}
