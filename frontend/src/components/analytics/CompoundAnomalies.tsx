"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Layers } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const SIGNAL_COLORS: Record<string, string> = {
  spike: "bg-red-500/15 text-red-400",
  low_validation: "bg-amber-500/15 text-amber-400",
  temporal_shift: "bg-blue-500/15 text-blue-400",
  cluster_growth: "bg-violet-500/15 text-violet-400",
};

interface CompoundZone {
  zone: string;
  anomaly_signals: string[];
  composite_score: number;
}

export function CompoundAnomalies() {
  const { data, isLoading } = useQuery<{ zones: CompoundZone[] }>({
    queryKey: ["compound-anomalies"],
    queryFn: () => fetch(`${API_BASE}/api/v1/anomaly/compound-zones`).then(r => r.json()).catch(() => ({ zones: [] })),
    staleTime: 300_000,
  });

  const sorted = [...(data?.zones ?? [])].sort((a, b) => b.composite_score - a.composite_score);

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-amber-400" />
          Multi-Signal Anomaly Zones
        </CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">Zones flagged by 2+ independent anomaly detectors</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 4 }).map((_, i) => <div key={i} className="h-10 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !sorted.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No compound anomalies detected</p>
        ) : (
          <div className="max-h-[28rem] space-y-3 overflow-y-auto scroll-shadow">
            {sorted.map((z) => (
              <div key={z.zone} className="rounded-lg border border-[var(--color-border-subtle)] px-3 py-2">
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="text-sm font-medium text-[var(--color-text-primary)]">{z.zone}</span>
                  <span className="font-mono text-xs text-[var(--color-text-muted)]">{(z.composite_score * 100).toFixed(0)}%</span>
                </div>
                <div className="mb-2 h-1.5 overflow-hidden rounded-full bg-[var(--color-bg-raised)]">
                  <div
                    className="h-full rounded-full bg-amber-400"
                    style={{ width: `${z.composite_score * 100}%` }}
                  />
                </div>
                <div className="flex flex-wrap gap-1">
                  {z.anomaly_signals.map((sig) => (
                    <span
                      key={sig}
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${SIGNAL_COLORS[sig] ?? "bg-slate-500/15 text-slate-400"}`}
                    >
                      {sig.replace(/_/g, " ")}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
