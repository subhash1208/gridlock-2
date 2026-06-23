"use client";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface RiskZone {
  zone: string;
  risk_score: number;
  trend: "increasing" | "stable" | "decreasing";
  factors: string[];
}

const TREND_CONFIG = {
  increasing: { arrow: "↑", color: "text-red-400" },
  stable:     { arrow: "→", color: "text-slate-400" },
  decreasing: { arrow: "↓", color: "text-green-400" },
};

export function ViolationRisk() {
  const { data, isLoading } = useQuery<{ zones: RiskZone[] }>({
    queryKey: ["violation-risk"],
    queryFn: () => fetch(`${API_BASE}/api/v1/scoring/zone-risk?top_n=10`).then((r) => r.json()),
    staleTime: 300_000,
  });

  const top10 = (data?.zones ?? []).slice(0, 10);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Forward-Looking Violation Risk</CardTitle>
        <p className="text-[12px] text-[var(--color-text-muted)]">Predictive risk scores based on multi-factor analysis</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">
            {Array.from({ length: 6 }).map((_, i) => (
              <div key={i} className="h-10 rounded bg-[var(--color-bg-raised)] animate-pulse" />
            ))}
          </div>
        ) : !top10.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No data available</p>
        ) : (
          <div className="max-h-[28rem] space-y-3 overflow-y-auto scroll-shadow">
            {top10.map((z) => {
              const trend = TREND_CONFIG[z.trend] ?? TREND_CONFIG.stable;
              return (
                <div key={z.zone} className="space-y-1.5">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-medium text-slate-200 w-36 shrink-0 truncate">{z.zone}</span>
                    <div className="flex-1 h-2 rounded-full bg-[var(--color-bg-raised)] overflow-hidden">
                      <div
                        className="h-full rounded-full bg-violet-500 transition-all duration-500"
                        style={{ width: `${z.risk_score * 100}%` }}
                      />
                    </div>
                    <span className="text-[11px] font-mono text-slate-400 w-8 text-right">{(z.risk_score * 100).toFixed(0)}</span>
                    <span className={`text-base font-bold w-5 text-center ${trend.color}`}>{trend.arrow}</span>
                  </div>
                  <div className="flex flex-wrap gap-1 pl-[9.5rem]">
                    {z.factors.map((f) => (
                      <span key={f} className="rounded-full bg-[var(--color-bg-raised)] border border-[var(--color-border-default)] px-2 py-0.5 text-[10px] text-[var(--color-text-secondary)] capitalize">
                        {f.replaceAll("_", " ")}
                      </span>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
