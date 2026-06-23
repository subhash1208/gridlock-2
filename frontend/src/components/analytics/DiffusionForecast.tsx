"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Waves } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface DiffusionZone {
  zone: string;
  current_violations: number;
  predicted_next_week: number;
  spread_probability: number;
}

export function DiffusionForecast() {
  const { data, isLoading } = useQuery<{ zones: DiffusionZone[] }>({
    queryKey: ["diffusion-forecast"],
    queryFn: () => fetch(`${API_BASE}/api/v1/diffusion/forecast`).then(r => r.json()).catch(() => ({ zones: [] })),
    staleTime: 120_000,
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Waves className="h-4 w-4 text-cyan-400" />
          Violation Spread Forecast
        </CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">Diffusion model predicts how violations propagate to neighbouring zones</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 4 }).map((_, i) => <div key={i} className="h-10 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !data?.zones?.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">Diffusion model not available</p>
        ) : (
          <div className="max-h-[28rem] space-y-2 overflow-y-auto scroll-shadow">
            {data.zones.slice(0, 8).map((z) => (
              <div key={z.zone} className="flex items-center justify-between rounded-lg border border-[var(--color-border-subtle)] px-3 py-2">
                <div>
                  <div className="text-sm font-medium text-[var(--color-text-primary)]">{z.zone}</div>
                  <div className="text-xs text-[var(--color-text-muted)]">{z.current_violations} → {z.predicted_next_week} predicted</div>
                </div>
                <div className="h-1.5 w-16 overflow-hidden rounded-full bg-[var(--color-bg-raised)]">
                  <div className="h-full rounded-full bg-cyan-400" style={{ width: `${z.spread_probability * 100}%` }} />
                </div>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
