"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ArrowUp, ArrowDown, Minus } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface RankRow {
  police_station: string;
  violation_count: number;
  naive_rank: number;
  priority_rank: number;
  rank_shift: number;
  cis: number;
}

export function RankComparison() {
  const { data, isLoading } = useQuery<{ zones: RankRow[]; total_zones: number }>({
    queryKey: ["rank-comparison"],
    queryFn: () => fetch(`${API_BASE}/api/v1/scoring/rank-comparison`).then(r => r.json()),
    staleTime: 120_000,
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle>Priority Rank vs Naive Rank</CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">CIS-weighted priority reveals hidden high-impact zones that raw violation count misses</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 5 }).map((_, i) => <div key={i} className="h-8 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !data?.zones?.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No data available</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-[13px]">
              <thead>
                <tr className="border-b border-[var(--color-border-default)] text-[var(--color-text-muted)]">
                  <th className="pb-2 text-left font-semibold">Zone</th>
                  <th className="pb-2 text-right font-semibold">Count</th>
                  <th className="pb-2 text-right font-semibold">Naive #</th>
                  <th className="pb-2 text-right font-semibold">CIS #</th>
                  <th className="pb-2 text-right font-semibold">Shift</th>
                </tr>
              </thead>
              <tbody>
                {data.zones.slice(0, 12).map((z) => (
                  <tr key={z.police_station} className="border-b border-[var(--color-border-subtle)]">
                    <td className="py-1.5 text-[var(--color-text-primary)]">{z.police_station}</td>
                    <td className="py-1.5 text-right tabular-nums">{z.violation_count.toLocaleString()}</td>
                    <td className="py-1.5 text-right tabular-nums">{z.naive_rank}</td>
                    <td className="py-1.5 text-right tabular-nums font-semibold">{z.priority_rank}</td>
                    <td className="py-1.5 text-right">
                      <span className={`inline-flex items-center gap-0.5 text-xs font-medium ${
                        z.rank_shift > 0 ? "text-green-400" : z.rank_shift < 0 ? "text-red-400" : "text-[var(--color-text-muted)]"
                      }`}>
                        {z.rank_shift > 0 ? <ArrowUp className="h-3 w-3" /> : z.rank_shift < 0 ? <ArrowDown className="h-3 w-3" /> : <Minus className="h-3 w-3" />}
                        {Math.abs(z.rank_shift)}
                      </span>
                    </td>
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
