"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Scale } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface WorkloadTransfer {
  from_station: string;
  to_station: string;
  officers: number;
  reason: string;
}

interface WorkloadPlan {
  imbalance_severity: string;
  mean_violations_per_station: number;
  balanced: number;
  transfers: WorkloadTransfer[];
}

export function WorkloadBalance() {
  const { data, isLoading } = useQuery<WorkloadPlan>({
    queryKey: ["workload"],
    queryFn: () => fetch(`${API_BASE}/api/v1/audit/workload`).then(r => r.json()),
    staleTime: 120_000,
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Scale className="h-4 w-4 text-blue-400" />
          Workload Rebalancing
        </CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">Officer workload equity analysis with recommended transfers</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 3 }).map((_, i) => <div key={i} className="h-8 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !data ? (
          <p className="text-sm text-[var(--color-text-muted)]">Workload data unavailable</p>
        ) : (
          <>
            <div className="mb-3 flex items-center gap-3 text-xs">
              <span className={`rounded-full px-2 py-0.5 font-semibold ${
                data.imbalance_severity === "HIGH" || data.imbalance_severity === "SEVERE" ? "bg-red-500/15 text-red-400" :
                data.imbalance_severity === "MEDIUM" || data.imbalance_severity === "MODERATE" ? "bg-amber-500/15 text-amber-400" :
                "bg-green-500/15 text-green-400"
              }`}>{data.imbalance_severity}</span>
              <span className="text-[var(--color-text-muted)]">Balanced: {data.balanced} zones</span>
            </div>
            {data.transfers?.length ? (
              <div className="space-y-1.5">
                {data.transfers.slice(0, 6).map((t, i) => (
                  <div key={i} className="flex items-center gap-2 rounded border border-[var(--color-border-subtle)] px-3 py-2 text-xs">
                    <span className="text-[var(--color-text-primary)]">{t.from_station}</span>
                    <span className="text-[var(--color-text-muted)]">→</span>
                    <span className="text-[var(--color-text-primary)]">{t.to_station}</span>
                    <span className="ml-auto rounded bg-blue-500/10 px-1.5 py-0.5 text-blue-400">{t.officers} officer{t.officers > 1 ? "s" : ""}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-sm text-green-400">Workload is balanced — no transfers needed</p>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}
