/**
 * Base fetch wrapper for the FastAPI backend.
 * Reads NEXT_PUBLIC_API_URL from environment, falls back to localhost:8000.
 */

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiClientError extends Error {
  public readonly status: number;
  public readonly detail: string;

  constructor(status: number, detail: string) {
    super(`API error ${status}: ${detail}`);
    this.status = status;
    this.detail = detail;
    this.name = "ApiClientError";
  }
}

/**
 * Core fetch wrapper. Throws ApiClientError on non-2xx responses.
 */
async function apiFetch<T>(
  path: string,
  options?: RequestInit,
): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  const response = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = "Unknown error";
    try {
      const body = await response.json();
      detail = body?.detail ?? detail;
    } catch {
      // ignore JSON parse errors
    }
    throw new ApiClientError(response.status, detail);
  }

  return response.json() as Promise<T>;
}

// ── Typed endpoint helpers ────────────────────────────────────────────────────

import type {
  AlertResponse,
  DeploymentResponse,
  ForecastResponse,
  HeatmapResponse,
  HealthResponse,
  HotspotListResponse,
  TemporalResponse,
  ZoneItem,
} from "@/types/api";

export const api = {
  /** GET /health */
  health: () => apiFetch<HealthResponse>("/health"),

  /** GET /api/v1/hotspots */
  hotspots: (params?: { zone?: string; min_count?: number }) => {
    const qs = new URLSearchParams();
    if (params?.zone) qs.set("zone", params.zone);
    if (params?.min_count != null) qs.set("min_count", String(params.min_count));
    const query = qs.toString() ? `?${qs}` : "";
    return apiFetch<HotspotListResponse>(`/api/v1/hotspots${query}`);
  },

  /** GET /api/v1/temporal */
  temporal: (params?: { zone?: string; period?: number }) => {
    const qs = new URLSearchParams();
    if (params?.zone) qs.set("zone", params.zone);
    if (params?.period != null) qs.set("period", String(params.period));
    const query = qs.toString() ? `?${qs}` : "";
    return apiFetch<TemporalResponse>(`/api/v1/temporal${query}`);
  },

  /** GET /api/v1/temporal/heatmap */
  heatmap: (params?: { zone?: string }) => {
    const qs = new URLSearchParams();
    if (params?.zone) qs.set("zone", params.zone);
    const query = qs.toString() ? `?${qs}` : "";
    return apiFetch<HeatmapResponse>(`/api/v1/temporal/heatmap${query}`);
  },

  /** GET /api/v1/zones */
  zones: () => apiFetch<ZoneItem[]>("/api/v1/zones"),

  /** GET /api/v1/alerts/15min */
  alerts: () => apiFetch<AlertResponse>("/api/v1/alerts/15min"),

  /** GET /api/v1/forecast/{zone} */
  forecast: (zone: string) =>
    apiFetch<ForecastResponse>(`/api/v1/forecast/${encodeURIComponent(zone)}`),

  /** GET /api/v1/deployment/recommendations */
  deployment: () =>
    apiFetch<DeploymentResponse>("/api/v1/deployment/recommendations"),
};
