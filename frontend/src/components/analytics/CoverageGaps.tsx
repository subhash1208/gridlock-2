"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ShieldOff } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface CoverageGap {
  zone: string;
  spillover_risk: number;
  nearest_patrol_km: number;
  recommended_action: string;
}

function riskBadge(risk: number) {
  if (risk >= 0.7) return <span className="rounded-full bg-red-500/15 px-2 py-0.5 text-[10px] font-semibold text-red-400">High</span>;
  if (risk >= 0.4) return <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-400">Medium</span>;
  return <span className="rounded-full bg-green-500/15 px-2 py-0.5 text-[10px] font-semibold text-green-400">Low</span>;
}

export function CoverageGaps() {
  const { data, isLoading } = useQuery<{ gaps: CoverageGap[] }>({
    queryKey: ["coverage-gaps"],
    queryFn: () => fetch(`${API_BASE}/api/v1/diffusion/coverage`).then(r => r.json()).catch(() => ({ gaps: [] })),
    staleTime: 300_000,
  });

  const sorted = [...(data?.gaps ?? [])].sort((a, b) => b.spillover_risk - a.spillover_risk);

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <ShieldOff className="h-4 w-4 text-red-400" />
          Patrol Coverage Gaps
        </CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">Zones at risk of congestion spillover with no planned patrol</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 4 }).map((_, i) => <div key={i} className="h-10 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !sorted.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No coverage gaps detected</p>
        ) : (
          <div className="max-h-[28rem] overflow-y-auto overflow-x-auto scroll-shadow">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-[var(--color-border-subtle)] text-[11px] text-[var(--color-text-muted)]">
                  <th className="pb-2 text-left font-medium">Zone</th>
                  <th className="pb-2 text-left font-medium">Risk</th>
                  <th className="pb-2 text-left font-medium">Nearest Patrol</th>
                  <th className="pb-2 text-left font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--color-border-subtle)]">
                {sorted.map((g) => (
                  <tr key={g.zone}>
                    <td className="py-2 pr-3 font-medium text-[var(--color-text-primary)]">{g.zone}</td>
                    <td className="py-2 pr-3">{riskBadge(g.spillover_risk)}</td>
                    <td className="py-2 pr-3 font-mono text-xs text-[var(--color-text-muted)]">{g.nearest_patrol_km.toFixed(1)} km</td>
                    <td className="py-2 text-xs text-[var(--color-text-muted)]">{g.recommended_action}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
