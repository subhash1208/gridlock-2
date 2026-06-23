"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface CongestionZone {
  zone: string;
  violation_count: number;
  congestion_ratio: number;
  lane_blockage_pct: number;
  vehicles_delayed_per_hour: number;
  avg_delay_minutes: number;
  economic_cost_daily_inr: number;
  congestion_rank: number;
  road_type: string;
  lanes: number;
}

function getRiskLevel(ratio: number): { label: string; badge: string; bar: string } {
  if (ratio >= 0.2)  return { label: "Critical", badge: "bg-red-500/15 text-red-400",    bar: "bg-red-500" };
  if (ratio >= 0.1)  return { label: "High",     badge: "bg-amber-500/15 text-amber-400", bar: "bg-amber-500" };
  return               { label: "Moderate",      badge: "bg-green-500/15 text-green-400", bar: "bg-green-500" };
}

export function CongestionZones() {
  const { data, isLoading } = useQuery<CongestionZone[]>({
    queryKey: ["congestion-zones"],
    queryFn: () => fetch(`${API_BASE}/api/v1/congestion/zones`).then((r) => r.json()),
    staleTime: 300_000,
  });

  const sorted = [...(data ?? [])].sort((a, b) => b.congestion_ratio - a.congestion_ratio).slice(0, 10);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Zone Congestion Impact Scores</CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">Top zones ranked by congestion ratio · vehicles delayed per hour</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">
            {Array.from({ length: 5 }).map((_, i) => (
              <div key={i} className="h-10 rounded bg-[var(--color-bg-raised)] animate-pulse" />
            ))}
          </div>
        ) : !sorted.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No data available</p>
        ) : (
          <div className="max-h-[28rem] overflow-y-auto overflow-x-auto scroll-shadow">
            <table className="w-full text-[13px]" aria-label="Zone congestion impact scores">
              <thead>
                <tr className="border-b border-[var(--color-border-default)] text-slate-400">
                  <th className="pb-2 text-left font-medium">Zone</th>
                  <th className="pb-2 text-left font-medium w-32">Congestion</th>
                  <th className="pb-2 text-right font-medium">Veh/hr</th>
                  <th className="pb-2 text-right font-medium">Level</th>
                </tr>
              </thead>
              <tbody>
                {sorted.map((z) => {
                  const risk = getRiskLevel(z.congestion_ratio);
                  return (
                    <tr key={z.zone} className="border-b border-[var(--color-border-subtle)] hover:bg-[var(--color-bg-raised)]/40">
                      <td className="py-2.5 text-slate-200">{z.zone}</td>
                      <td className="py-2.5">
                        <div className="flex items-center gap-2">
                          <div className="h-2 w-24 rounded-full bg-white/[0.06] overflow-hidden">
                            <div
                              className={`h-full rounded-full ${risk.bar} transition-all duration-500`}
                              style={{ width: `${Math.min(z.congestion_ratio * 500, 100)}%` }}
                            />
                          </div>
                          <span className="text-[11px] font-mono text-slate-400">{(z.congestion_ratio * 100).toFixed(0)}%</span>
                        </div>
                      </td>
                      <td className="py-2.5 text-right tabular-nums text-slate-300">{z.vehicles_delayed_per_hour.toLocaleString("en-IN")}</td>
                      <td className="py-2.5 text-right">
                        <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${risk.badge}`}>
                          {risk.label}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
