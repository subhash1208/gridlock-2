/**
 * Application-wide constants for the Gridlock dashboard.
 */

// ── Bengaluru map center ──────────────────────────────────────────────────────

export const BENGALURU_CENTER = {
  latitude: 12.9716,
  longitude: 77.5946,
  zoom: 11,
} as const;

// ── MapLibre tile styles (free, no token) ─────────────────────────────────────

export const MAP_STYLES = {
  dark: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
  light: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
} as const;

// ── Severity colour scale (red → amber → green) ───────────────────────────────

export const SEVERITY_COLORS = {
  high: "#ef4444",   // red-500
  medium: "#f59e0b", // amber-500
  low: "#22c55e",    // green-500
} as const;

/**
 * Returns an RGBA array [r, g, b, a] using continuous interpolation.
 *
 * Maps the severity score to a green→amber→red gradient using linear
 * interpolation within the ACTUAL data range (0.50–0.85).
 * Scores below 0.50 are green, above 0.85 are red, between is a smooth blend.
 */
export function severityToRgba(severity: number): [number, number, number, number] {
  // Normalise to [0, 1] within the actual data range
  const lo = 0.50;
  const hi = 0.85;
  const t = Math.max(0, Math.min(1, (severity - lo) / (hi - lo)));

  // Colour stops: green(0) → amber(0.5) → red(1)
  let r: number, g: number, b: number;
  if (t < 0.5) {
    // green → amber
    const s = t / 0.5;
    r = Math.round(34 + (245 - 34) * s);   // 34 → 245
    g = Math.round(197 + (158 - 197) * s);  // 197 → 158
    b = Math.round(94 + (11 - 94) * s);     // 94 → 11
  } else {
    // amber → red
    const s = (t - 0.5) / 0.5;
    r = Math.round(245 + (239 - 245) * s);  // 245 → 239
    g = Math.round(158 + (68 - 158) * s);   // 158 → 68
    b = Math.round(11 + (68 - 11) * s);     // 11 → 68
  }

  return [r, g, b, 210];
}

/**
 * Returns an RGBA array based on violation count relative to max.
 * Firefly warm sequential palette: yellow → orange → red.
 * Lower counts get softer opacity for depth hierarchy.
 */
export function countToRgba(count: number, maxCount: number): [number, number, number, number] {
  const t = Math.max(0, Math.min(1, count / maxCount));

  let r: number, g: number, b: number;
  if (t < 0.5) {
    // yellow → orange
    const s = t / 0.5;
    r = Math.round(255);                    // 255 constant
    g = Math.round(220 + (140 - 220) * s);  // 220 → 140
    b = Math.round(50 + (20 - 50) * s);     // 50 → 20
  } else {
    // orange → red
    const s = (t - 0.5) / 0.5;
    r = Math.round(255 + (239 - 255) * s);  // 255 → 239
    g = Math.round(140 + (50 - 140) * s);   // 140 → 50
    b = Math.round(20 + (50 - 20) * s);     // 20 → 50
  }

  // Lower counts get softer alpha for depth hierarchy
  const alpha = Math.round(140 + 90 * t); // 140 → 230
  return [r, g, b, alpha];
}

/** Firefly legend entries for the map overlay. */
export const FIREFLY_LEGEND = [
  { label: "Critical (top zones)", color: "#ef4444" },
  { label: "High", color: "#ff8c00" },
  { label: "Medium", color: "#ffaa00" },
  { label: "Low", color: "#ffc040" },
  { label: "Minimal", color: "#ffdc50" },
] as const;

/** HexagonLayer colour range: blue → red (low → high density). */
export const HEXAGON_COLOR_RANGE: [number, number, number][] = [
  [29, 53, 87],    // deep navy
  [65, 84, 147],   // mid blue
  [79, 110, 247],  // accent blue
  [245, 158, 11],  // amber
  [239, 68, 68],   // red
];

// ── Day-of-week labels (ISO: 1=Mon … 7=Sun) ───────────────────────────────────

export const DOW_LABELS: Record<number, string> = {
  1: "Mon",
  2: "Tue",
  3: "Wed",
  4: "Thu",
  5: "Fri",
  6: "Sat",
  7: "Sun",
};

// ── Hour labels ───────────────────────────────────────────────────────────────

export function hourLabel(hour: number): string {
  const suffix = hour < 12 ? "AM" : "PM";
  const h = hour % 12 === 0 ? 12 : hour % 12;
  return `${h}${suffix}`;
}

// ── Economic impact per violation (₹) ─────────────────────────────────────────
// Conservative estimate: congestion cost ₹500 per violation-hour

export const COST_PER_VIOLATION_INR = 500;

// ── FIRE_GRADIENT for HeatmapLayer colorRange ────────────────────────────────
// purple (transparent) → red-orange → orange → yellow → near-white at peak

export const FIRE_GRADIENT: [number, number, number, number][] = [
  [65,  0,   100, 0],
  [120, 20,  200, 90],
  [200, 60,  30,  160],
  [255, 100, 0,   200],
  [255, 200, 0,   230],
  [255, 255, 200, 255],
];

// ── API pagination defaults ────────────────────────────────────────────────────

export const DEFAULT_MIN_CLUSTER_COUNT = 5;
export const ALERT_POLL_INTERVAL_MS = 60_000; // 60 seconds

// ── Chart colour palette ──────────────────────────────────────────────────────

export const CHART_COLORS = [
  "#4F6EF7", // accent blue
  "#22c55e", // green
  "#f59e0b", // amber
  "#ef4444", // red
  "#a855f7", // purple
  "#06b6d4", // cyan
  "#f97316", // orange
  "#84cc16", // lime
] as const;
