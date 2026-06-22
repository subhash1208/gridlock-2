"use client";

/**
 * OffenderTable — shows top repeat parking offenders with pattern badges.
 * Fetches from GET /api/v1/offenders/top via TanStack Query.
 */

import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

interface OffenderProfile {
  vehicle_id: string;
  violation_count: number;
  zones: string[];
  pattern: string;
  primary_zone: string;
}

interface OffenderData {
  summary: {
    total_repeat_offenders: number;
    violations_by_repeaters_pct: number;
    insight: string;
  };
  top_offenders: OffenderProfile[];
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const PATTERN_COLORS: Record<string, string> = {
  fixed_location: "bg-blue-500/20 text-blue-300",
  commuter: "bg-amber-500/20 text-amber-300",
  city_wide: "bg-red-500/20 text-red-300",
};

export function OffenderTable() {
  const { data, isLoading } = useQuery<OffenderData>({
    queryKey: ["offenders-top"],
    queryFn: () => fetch(`${API_BASE}/api/v1/offenders/top?min_violations=5&top_n=15`).then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
    retry: 3,
  });

  if (isLoading) {
    return (
      <Card>
        <CardHeader><CardTitle>Repeat Offenders</CardTitle></CardHeader>
        <CardContent><div className="h-40 animate-pulse rounded bg-white/10" /></CardContent>
      </Card>
    );
  }

  if (!data || !data.top_offenders?.length) {
    return (
      <Card>
        <CardHeader><CardTitle>Repeat Offenders</CardTitle></CardHeader>
        <CardContent><p className="text-sm text-slate-500">No offender data available</p></CardContent>
      </Card>
    );
  }

  return (
    <Card className="h-full flex flex-col">
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle>Repeat Offenders</CardTitle>
          <span className="text-[11px] font-medium text-red-400">
            {data.summary.total_repeat_offenders.toLocaleString("en-IN")} offenders · {data.summary.violations_by_repeaters_pct}% of all violations
          </span>
        </div>
      </CardHeader>
      <CardContent className="flex-1 flex flex-col min-h-0">
        <p className="mb-3 text-[13px] leading-relaxed text-slate-300">{data.summary.insight}</p>
        <div className="flex-1 overflow-y-auto min-h-[380px] lg:min-h-0 lg:h-0">
          <table className="w-full text-[13px]">
            <thead>
              <tr className="border-b border-white/[0.08] text-left text-slate-300">
                <th className="pb-2.5 font-semibold">Vehicle</th>
                <th className="pb-2.5 font-semibold">Count</th>
                <th className="pb-2.5 font-semibold">Pattern</th>
                <th className="pb-2.5 font-semibold">Primary Zone</th>
              </tr>
            </thead>
            <tbody>
              {data.top_offenders.map((o) => (
                <tr key={o.vehicle_id} className="border-b border-white/[0.04] transition-colors hover:bg-white/[0.04]">
                  <td className="py-2.5 font-mono text-slate-200">{o.vehicle_id.slice(0, 12)}</td>
                  <td className="py-2.5 tabular-nums font-bold text-white">{o.violation_count}</td>
                  <td className="py-2.5">
                    <span className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ${PATTERN_COLORS[o.pattern] ?? "bg-white/10 text-slate-300"}`}>
                      {o.pattern.replace("_", " ")}
                    </span>
                  </td>
                  <td className="py-2.5 text-slate-300">{o.primary_zone}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}
