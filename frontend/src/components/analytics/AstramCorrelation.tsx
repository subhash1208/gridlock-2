"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Activity } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface CorrelationRow {
  zone: string;
  correlation: number;
  p_value: number;
  event_count: number;
}

export function AstramCorrelation() {
  const { data, isLoading } = useQuery<{ correlations: CorrelationRow[] }>({
    queryKey: ["astram-correlation"],
    queryFn: () => fetch(`${API_BASE}/api/v1/anomaly/astram`).then(r => r.json()).catch(() => ({ correlations: [] })),
    staleTime: 300_000,
  });

  const sorted = [...(data?.correlations ?? [])].sort(
    (a, b) => Math.abs(b.correlation) - Math.abs(a.correlation)
  );

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-violet-400" />
          ASTRAM Event ↔ Parking Correlation
        </CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">Cross-correlation between metro events and parking violations by zone</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 4 }).map((_, i) => <div key={i} className="h-10 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !sorted.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No correlation data available</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-[var(--color-border-subtle)] text-[11px] text-[var(--color-text-muted)]">
                  <th className="pb-2 text-left font-medium">Zone</th>
                  <th className="pb-2 text-left font-medium">Correlation</th>
                  <th className="pb-2 text-left font-medium">Significance</th>
                  <th className="pb-2 text-right font-medium">Events</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--color-border-subtle)]">
                {sorted.map((row) => (
                  <tr key={row.zone}>
                    <td className="py-2 pr-3 font-medium text-[var(--color-text-primary)]">{row.zone}</td>
                    <td className="py-2 pr-3">
                      <div className="flex items-center gap-2">
                        <div className="h-2 w-20 overflow-hidden rounded-full bg-[var(--color-bg-raised)]">
                          <div
                            className={`h-full rounded-full ${row.correlation >= 0 ? "bg-green-400" : "bg-red-400"}`}
                            style={{ width: `${Math.abs(row.correlation) * 100}%` }}
                          />
                        </div>
                        <span className="font-mono text-xs text-[var(--color-text-muted)]">{row.correlation.toFixed(2)}</span>
                      </div>
                    </td>
                    <td className="py-2 pr-3">
                      {row.p_value < 0.05 ? (
                        <span className="rounded-full bg-green-500/15 px-2 py-0.5 text-[10px] font-semibold text-green-400">Significant</span>
                      ) : (
                        <span className="rounded-full bg-slate-500/15 px-2 py-0.5 text-[10px] font-semibold text-slate-400">Not sig</span>
                      )}
                    </td>
                    <td className="py-2 text-right font-mono text-xs text-[var(--color-text-muted)]">{row.event_count}</td>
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
