"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { AlertTriangle } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface AnomalousZone {
  zone: string;
  expected_count: number;
  actual_count: number;
  z_score: number;
  anomaly_type: string;
}

export function AnomalyZones() {
  const { data, isLoading } = useQuery<{ zones: AnomalousZone[] }>({
    queryKey: ["anomaly-zones"],
    queryFn: () => fetch(`${API_BASE}/api/v1/anomaly/zones`).then(r => r.json()),
    staleTime: 120_000,
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 text-red-400" />
          Anomaly Detection
        </CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">Zones with statistically unusual violation patterns (z-score &gt; 2σ)</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 4 }).map((_, i) => <div key={i} className="h-10 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !data?.zones?.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No anomalies detected</p>
        ) : (
          <div className="max-h-[28rem] space-y-2 overflow-y-auto scroll-shadow">
            {data.zones.slice(0, 8).map((z) => (
              <div key={z.zone} className="flex items-center justify-between rounded-lg border border-[var(--color-border-subtle)] px-3 py-2">
                <div>
                  <div className="text-sm font-medium text-[var(--color-text-primary)]">{z.zone}</div>
                  <div className="text-xs text-[var(--color-text-muted)]">Expected {z.expected_count} → Actual {z.actual_count}</div>
                </div>
                <div className="flex items-center gap-2">
                  <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    z.anomaly_type === "SPIKE" ? "bg-red-500/15 text-red-400" : "bg-blue-500/15 text-blue-400"
                  }`}>
                    {z.anomaly_type}
                  </span>
                  <span className="text-xs font-mono text-[var(--color-text-muted)]">σ{z.z_score.toFixed(1)}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
