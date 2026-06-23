"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Cpu } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface CPSATResult {
  zone: string;
  officers: number;
  allocation_fraction: number;
}

export function CPSATDispatch() {
  const { data, isLoading } = useQuery<CPSATResult[]>({
    queryKey: ["cpsat-dispatch"],
    queryFn: () => fetch(`${API_BASE}/api/v1/deployment/cpsat?n_officers=15&equity_cap=0.25`).then(r => r.json()).catch(() => []),
    staleTime: 120_000,
  });

  const sorted = [...(data ?? [])].sort((a, b) => b.allocation_fraction - a.allocation_fraction);
  const assigned = sorted.filter(d => d.officers > 0);
  const topZones = assigned.length > 0 ? assigned : sorted.slice(0, 15);
  const totalOfficers = sorted.reduce((s, d) => s + d.officers, 0);

  return (
    <Card className="border-emerald-500/20 ring-1 ring-emerald-500/10">
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/15">
              <Cpu className="h-4 w-4 text-emerald-400" />
            </div>
            <div>
              <span>CP-SAT Optimal Dispatch</span>
              <span className="ml-2 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[9px] font-bold uppercase tracking-wider text-emerald-400">AI-Powered</span>
            </div>
          </CardTitle>
        </div>
        <p className="text-[12px] text-[var(--color-text-muted)]">OR-Tools constraint solver maximizes coverage with equity cap (no zone gets &gt;25% of officers)</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 4 }).map((_, i) => <div key={i} className="h-8 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !data?.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">CP-SAT solver unavailable</p>
        ) : (
          <>
            {/* Summary KPIs */}
            <div className="mb-4 grid grid-cols-3 gap-3">
              <div className="rounded-lg bg-emerald-500/10 px-3 py-2 text-center">
                <div className="text-2xl font-bold text-emerald-400">{totalOfficers || 15}</div>
                <div className="text-[10px] text-[var(--color-text-muted)]">Officers</div>
              </div>
              <div className="rounded-lg bg-[var(--color-bg-raised)] px-3 py-2 text-center">
                <div className="text-2xl font-bold text-[var(--color-text-primary)]">{topZones.length}</div>
                <div className="text-[10px] text-[var(--color-text-muted)]">Priority Zones</div>
              </div>
              <div className="rounded-lg bg-[var(--color-bg-raised)] px-3 py-2 text-center">
                <div className="text-2xl font-bold text-[var(--color-text-primary)]">{data.length}</div>
                <div className="text-[10px] text-[var(--color-text-muted)]">Total Zones</div>
              </div>
            </div>

            {/* Zone allocation list */}
            <div className="max-h-[20rem] space-y-2 overflow-y-auto scroll-shadow">
              {topZones.map((d, i) => (
                <div key={`${d.zone}-${i}`} className="flex items-center gap-3 rounded-lg border border-[var(--color-border-subtle)] px-3 py-2.5 transition-colors hover:bg-[var(--color-bg-raised)]/50">
                  <div className="flex h-7 w-7 items-center justify-center rounded-full bg-emerald-500/20 text-xs font-bold text-emerald-400">
                    {d.officers || i + 1}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="text-sm font-medium text-[var(--color-text-primary)] truncate">{d.zone}</div>
                    <div className="flex items-center gap-2 mt-0.5">
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--color-bg-raised)]">
                        <div className="h-full rounded-full bg-emerald-500" style={{ width: `${d.allocation_fraction * 100 * 4}%` }} />
                      </div>
                      <span className="text-[10px] tabular-nums text-[var(--color-text-muted)]">{(d.allocation_fraction * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
