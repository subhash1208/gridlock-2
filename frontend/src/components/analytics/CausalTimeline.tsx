"use client";

/**
 * CausalTimeline — shows enforcement events with DiD causal effect estimates.
 * Fetches from GET /api/v1/causal/effectiveness via TanStack Query.
 */

import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

interface EnforcementEvent {
  zone: string;
  intervention_week: number;
  effect_pct: number;
  p_value: number | null;
  confidence: string;
  control_zone: string | null;
  interpretation: string;
}

interface CausalData {
  enforcement_events: EnforcementEvent[];
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const CONFIDENCE_COLORS: Record<string, string> = {
  HIGH: "bg-green-500/20 text-green-300 border-green-500/30",
  MEDIUM: "bg-amber-500/20 text-amber-300 border-amber-500/30",
  LOW: "bg-slate-500/20 text-slate-400 border-slate-500/30",
};

export function CausalTimeline() {
  const { data, isLoading } = useQuery<CausalData>({
    queryKey: ["causal-effectiveness"],
    queryFn: () => fetch(`${API_BASE}/api/v1/causal/effectiveness`).then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
    retry: 3,
  });

  if (isLoading) {
    return (
      <Card>
        <CardHeader><CardTitle>Enforcement Effectiveness (Causal)</CardTitle></CardHeader>
        <CardContent><div className="h-40 animate-pulse rounded bg-white/10" /></CardContent>
      </Card>
    );
  }

  if (!data || !data.enforcement_events?.length) {
    return (
      <Card>
        <CardHeader><CardTitle>Enforcement Effectiveness (Causal)</CardTitle></CardHeader>
        <CardContent><p className="text-sm text-slate-500">No enforcement events detected</p></CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle>Enforcement Effectiveness (Causal DiD)</CardTitle>
          <span className="text-[11px] font-medium text-green-400">{data.enforcement_events.length} events</span>
        </div>
        <p className="text-[12px] text-slate-300">Statistically validated enforcement impacts using Difference-in-Differences analysis with control zones.</p>
      </CardHeader>
      <CardContent>
        <div className="max-h-80 space-y-3 overflow-y-auto">
          {data.enforcement_events.map((event, idx) => (
            <div key={idx} className="rounded-lg border border-white/[0.08] bg-white/[0.03] p-4 transition-colors hover:border-white/[0.15] hover:bg-white/[0.05]">
              <div className="flex items-center justify-between">
                <span className="text-[14px] font-bold text-white">{event.zone}</span>
                <span className={`rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${CONFIDENCE_COLORS[event.confidence] ?? CONFIDENCE_COLORS.LOW}`}>
                  {event.confidence}
                </span>
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-3 text-[13px]">
                <span className={event.effect_pct < 0 ? "font-bold text-green-400" : "font-bold text-red-400"}>
                  {event.effect_pct > 0 ? "+" : ""}{event.effect_pct.toFixed(1)}%
                </span>
                <span className="text-slate-300">Week {event.intervention_week}</span>
                {event.p_value !== null && (
                  <span className="text-slate-400">p={event.p_value.toFixed(3)}</span>
                )}
                {event.control_zone && (
                  <span className="text-slate-400">vs {event.control_zone}</span>
                )}
              </div>
              <p className="mt-2 text-[12px] leading-relaxed text-slate-300">{event.interpretation}</p>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}
