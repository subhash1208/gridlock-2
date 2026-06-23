"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { TrendingUp } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface EmergingHotspot {
  h3_cell: string;
  lat: number;
  lon: number;
  trend_pct: number;
  current_count: number;
}

export function EmergingHotspots() {
  const { data, isLoading } = useQuery<EmergingHotspot[]>({
    queryKey: ["emerging-hotspots"],
    queryFn: () => fetch(`${API_BASE}/api/v1/forecast/emerging?top_n=8`).then(r => r.json()),
    staleTime: 120_000,
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <TrendingUp className="h-4 w-4 text-orange-400" />
          Emerging Hotspots
        </CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">Zones with fastest week-over-week violation growth</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 5 }).map((_, i) => <div key={i} className="h-8 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !data?.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No emerging hotspots detected</p>
        ) : (
          <div className="max-h-[28rem] space-y-2 overflow-y-auto scroll-shadow">
            {data.map((h, i) => (
              <div key={h.h3_cell} className="flex items-center justify-between rounded-lg border border-[var(--color-border-subtle)] px-3 py-2">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-bold text-[var(--color-text-muted)]">{i + 1}</span>
                  <span className="text-sm font-medium text-[var(--color-text-primary)]">{h.lat.toFixed(3)}°N, {h.lon.toFixed(3)}°E</span>
                  <span className="text-xs text-[var(--color-text-muted)]">{h.current_count} violations</span>
                </div>
                <span className="rounded-full bg-orange-500/15 px-2 py-0.5 text-xs font-semibold text-orange-400">
                  +{h.trend_pct.toFixed(0)}%
                </span>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
