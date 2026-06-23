"use client";

/**
 * DateTimePicker — "Show me what 9am tomorrow looks like"
 * Predictive datetime picker that triggers violation forecast for a future time.
 * Fetches from /api/v1/prediction/forecast endpoint with target_datetime param.
 */

import { useState, useCallback } from "react";
import { Calendar, Clock, TrendingUp, Loader2 } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface PredictionResult {
  target_datetime: string;
  predicted_violations: number;
  top_zones: Array<{
    zone: string;
    predicted_count: number;
    risk_tier: string;
  }>;
}

export function DateTimePicker() {
  const [date, setDate] = useState(() => {
    const tomorrow = new Date();
    tomorrow.setDate(tomorrow.getDate() + 1);
    return tomorrow.toISOString().split("T")[0];
  });
  const [hour, setHour] = useState(9);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const predict = useCallback(async () => {
    setLoading(true);
    try {
      const targetDt = `${date}T${hour.toString().padStart(2, "0")}:00:00`;
      const res = await fetch(
        `${API_BASE}/api/v1/prediction/forecast?target_datetime=${targetDt}`
      );
      if (res.ok) {
        setResult(await res.json());
      }
    } catch {
      // Silently fail — backend may not have this endpoint wired yet
    } finally {
      setLoading(false);
    }
  }, [date, hour]);

  return (
    <div className="rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] p-4">
      <div className="flex items-center gap-2 mb-3">
        <TrendingUp className="h-4 w-4 text-violet-400" />
        <h3 className="text-sm font-semibold text-[#C8D6E5]">
          Predictive Forecast
        </h3>
      </div>

      <p className="text-xs text-[#64748B] mb-3">
        Select a future date and time to see predicted violation hotspots.
      </p>

      <div className="flex items-center gap-2 mb-3">
        <div className="flex items-center gap-1.5 flex-1">
          <Calendar className="h-3.5 w-3.5 text-[#94A3B8]" />
          <input
            type="date"
            value={date}
            onChange={(e) => setDate(e.target.value)}
            className="flex-1 rounded-md bg-[var(--color-bg-raised)] border border-[var(--color-border-default)] px-2 py-1.5 text-xs text-[var(--color-text-secondary)] focus:outline-none focus:border-violet-500/50"
          />
        </div>
        <div className="flex items-center gap-1.5">
          <Clock className="h-3.5 w-3.5 text-[#94A3B8]" />
          <select
            value={hour}
            onChange={(e) => setHour(Number(e.target.value))}
            className="rounded-md bg-[var(--color-bg-raised)] border border-[var(--color-border-default)] px-2 py-1.5 text-xs text-[var(--color-text-secondary)] focus:outline-none focus:border-violet-500/50"
          >
            {Array.from({ length: 24 }, (_, i) => (
              <option key={i} value={i}>
                {i.toString().padStart(2, "0")}:00
              </option>
            ))}
          </select>
        </div>
        <button
          onClick={predict}
          disabled={loading}
          className="rounded-lg bg-violet-600 hover:bg-violet-500 px-3 py-1.5 text-xs font-medium text-white transition-colors disabled:opacity-50"
        >
          {loading ? (
            <Loader2 className="h-3 w-3 animate-spin" />
          ) : (
            "Predict"
          )}
        </button>
      </div>

      {result && (
        <div className="rounded-lg bg-[var(--color-bg-raised)] border border-[var(--color-border-subtle)] p-3 animate-in fade-in duration-300">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[10px] uppercase tracking-wide text-[#94A3B8]">
              Forecast for {result.target_datetime}
            </span>
            <span className="text-sm font-bold text-amber-400">
              {result.predicted_violations} violations expected
            </span>
          </div>
          {result.top_zones && result.top_zones.length > 0 && (
            <div className="space-y-1">
              {result.top_zones.slice(0, 5).map((z, i) => (
                <div
                  key={z.zone}
                  className="flex items-center justify-between text-xs"
                >
                  <span className="text-[#C8D6E5]">
                    {i + 1}. {z.zone}
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="text-[#94A3B8]">{z.predicted_count}</span>
                    <span
                      className={`px-1.5 py-0.5 rounded text-[9px] font-medium ${
                        z.risk_tier === "CRITICAL"
                          ? "bg-red-500/20 text-red-400"
                          : z.risk_tier === "HIGH"
                          ? "bg-amber-500/20 text-amber-400"
                          : "bg-emerald-500/20 text-emerald-400"
                      }`}
                    >
                      {z.risk_tier}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
