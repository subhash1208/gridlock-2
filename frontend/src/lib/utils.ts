import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

/** Merge Tailwind class names safely. */
export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

/** Format a number as Indian Rupees (₹). */
export function formatINR(value: number): string {
  if (value >= 10_000_000) {
    return `₹${(value / 10_000_000).toFixed(1)}Cr`;
  }
  if (value >= 100_000) {
    return `₹${(value / 100_000).toFixed(1)}L`;
  }
  if (value >= 1_000) {
    return `₹${(value / 1_000).toFixed(1)}K`;
  }
  return `₹${value.toLocaleString("en-IN")}`;
}

/** Format a large number with Indian number system separators. */
export function formatCount(value: number): string {
  if (value >= 100_000) return `${(value / 100_000).toFixed(1)}L`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}K`;
  return value.toLocaleString("en-IN");
}

/** Convert an ISO datetime string to a human-friendly time string. */
export function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString("en-IN", {
      hour: "2-digit",
      minute: "2-digit",
      hour12: true,
    });
  } catch {
    return iso;
  }
}

/** Convert an ISO datetime string to a human-friendly date string. */
export function formatDate(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString("en-IN", {
      day: "numeric",
      month: "short",
      year: "numeric",
    });
  } catch {
    return iso;
  }
}

/** Clamp a number to [min, max]. */
export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

/** Linear interpolation between two values. */
export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * clamp(t, 0, 1);
}

/**
 * Compute a CSS background colour on a blue → red scale from a
 * normalised value in [0, 1].
 */
export function heatColor(normalised: number): string {
  const n = clamp(normalised, 0, 1);
  if (n < 0.25) {
    // dark navy → mid blue
    const t = n / 0.25;
    return `rgba(${Math.round(lerp(15, 59, t))}, ${Math.round(lerp(23, 130, t))}, ${Math.round(lerp(42, 246, t))}, ${lerp(0.4, 0.7, t)})`;
  }
  if (n < 0.5) {
    const t = (n - 0.25) / 0.25;
    return `rgba(${Math.round(lerp(59, 79, t))}, ${Math.round(lerp(130, 110, t))}, ${Math.round(lerp(246, 247, t))}, ${lerp(0.7, 0.85, t)})`;
  }
  if (n < 0.75) {
    const t = (n - 0.5) / 0.25;
    return `rgba(${Math.round(lerp(79, 245, t))}, ${Math.round(lerp(110, 158, t))}, ${Math.round(lerp(247, 11, t))}, ${lerp(0.85, 0.9, t)})`;
  }
  const t = (n - 0.75) / 0.25;
  return `rgba(${Math.round(lerp(245, 239, t))}, ${Math.round(lerp(158, 68, t))}, ${Math.round(lerp(11, 68, t))}, ${lerp(0.9, 1.0, t)})`;
}

/**
 * Truncate a string to maxLen characters, adding "…" if needed.
 */
export function truncate(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  return `${text.slice(0, maxLen - 1)}…`;
}
