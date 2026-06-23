"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { EyeOff } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface BlindSpot {
  zone: string;
  violation_count: number;
  validation_rate: number;
  gap_severity: number;
}

export function BlindSpots() {
  const { data, isLoading } = useQuery<BlindSpot[]>({
    queryKey: ["blind-spots"],
    queryFn: () => fetch(`${API_BASE}/api/v1/audit/blind-spots`).then(r => r.json()),
    staleTime: 120_000,
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <EyeOff className="h-4 w-4 text-amber-400" />
          Enforcement Blind Spots
        </CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">High-violation zones with low enforcement coverage — candidates for immediate patrol</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 4 }).map((_, i) => <div key={i} className="h-10 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !data?.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No blind spots detected</p>
        ) : (
          <div className="max-h-[28rem] space-y-2 overflow-y-auto scroll-shadow">
            {data.slice(0, 8).map((g) => (
              <div key={g.zone} className="flex items-center justify-between rounded-lg border border-[var(--color-border-subtle)] px-3 py-2">
                <div>
                  <div className="text-sm font-medium text-[var(--color-text-primary)]">{g.zone}</div>
                  <div className="text-xs text-[var(--color-text-muted)]">{g.violation_count} violations · {(g.validation_rate * 100).toFixed(0)}% validated</div>
                </div>
                <div className="text-right">
                  <div className={`text-sm font-bold ${g.gap_severity > 0.7 ? "text-red-400" : g.gap_severity > 0.4 ? "text-amber-400" : "text-green-400"}`}>
                    {(g.gap_severity * 100).toFixed(0)}%
                  </div>
                  <div className="text-[10px] text-[var(--color-text-muted)]">gap severity</div>
                </div>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
