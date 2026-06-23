"use client";

/**
 * RoutingSchedule — officer patrol schedule with Gantt timeline.
 * Left: priority-ordered route pills. Right: visual timeline (8AM–4PM).
 */

import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { Info } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

interface PatrolSlot {
  zone: string;
  start_hour: number;
  end_hour: number;
  expected_savings_inr: number;
}

interface OfficerSchedule {
  officer_id: number;
  schedule: PatrolSlot[];
}

interface ScheduleData {
  officers: OfficerSchedule[];
  coverage_pct: number;
  total_savings_inr: number;
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// Distinct colors per zone (consistent across officers)
const ZONE_COLORS: Record<string, string> = {};
const PALETTE = [
  "#7C3AED", "#06B6D4", "#F59E0B", "#10B981", "#EF4444",
  "#EC4899", "#8B5CF6", "#14B8A6", "#F97316", "#6366F1",
];
function getZoneColor(zone: string): string {
  if (!ZONE_COLORS[zone]) {
    ZONE_COLORS[zone] = PALETTE[Object.keys(ZONE_COLORS).length % PALETTE.length];
  }
  return ZONE_COLORS[zone];
}

export function RoutingSchedule() {
  const { data, isLoading } = useQuery<ScheduleData>({
    queryKey: ["routing-schedule"],
    queryFn: () =>
      fetch(`${API_BASE}/api/v1/routing/schedule?n_officers=5&shift_start=8&shift_hours=8`)
        .then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
    retry: 3,
  });

  // Compute shift bounds for timeline
  const { shiftStart, shiftEnd } = useMemo(() => {
    if (!data?.officers.length) return { shiftStart: 8, shiftEnd: 16 };
    let min = 24, max = 0;
    for (const officer of data.officers) {
      for (const slot of officer.schedule) {
        if (slot.start_hour < min) min = slot.start_hour;
        if (slot.end_hour > max) max = slot.end_hour;
      }
    }
    return { shiftStart: min, shiftEnd: max };
  }, [data]);

  const totalHours = shiftEnd - shiftStart;

  if (isLoading) {
    return (
      <Card>
        <CardHeader><CardTitle>Optimal Patrol Schedule</CardTitle></CardHeader>
        <CardContent><div className="h-40 animate-pulse rounded bg-white/10" /></CardContent>
      </Card>
    );
  }

  if (!data || !data.officers.length) {
    return (
      <Card>
        <CardHeader><CardTitle>Optimal Patrol Schedule</CardTitle></CardHeader>
        <CardContent><p className="text-sm text-slate-300">No schedule data available</p></CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <CardTitle>Optimal Patrol Schedule</CardTitle>
            {/* Info tooltip explaining zone concentration */}
            <div className="group relative">
              <Info className="h-4 w-4 cursor-help text-slate-400 transition-colors hover:text-white" />
              <div className="pointer-events-none absolute left-1/2 top-full z-50 mt-2 hidden w-72 -translate-x-1/2 rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] p-4 shadow-xl group-hover:block">
                <div className="text-[13px] font-bold text-white">Why only a few zones?</div>
                <p className="mt-2 text-[12px] leading-relaxed text-slate-200">
                  The optimizer concentrates officers at the highest-impact zones because deploying here saves 3× more than spreading across many zones. These top zones account for ~75% of total congestion costs.
                </p>
                <p className="mt-2 text-[11px] text-slate-400">
                  Lower-priority zones are covered by existing patrol cycles.
                </p>
                <div className="absolute left-1/2 bottom-full -translate-x-1/2 border-4 border-transparent border-b-[#0F1320]" />
              </div>
            </div>
          </div>
          <div className="flex gap-4 text-[13px]">
            <span className="text-slate-300">Coverage: <strong className="text-white">{data.coverage_pct}%</strong></span>
            <span className="text-slate-300">Savings: <strong className="text-green-400">₹{(data.total_savings_inr / 1000).toFixed(0)}K</strong></span>
          </div>
        </div>
        <p className="text-[12px] text-slate-300">AI-optimized deployment — 5 officers × 4 time slots. Same color = same zone across officers.</p>
      </CardHeader>
      <CardContent>
        {/* Gantt Timeline */}
        <div className="overflow-x-auto">
          <div className="min-w-[600px]">

            {/* Time axis header */}
            <div className="mb-2 flex items-end">
              <div className="w-24 shrink-0" />
              <div className="relative flex-1">
                <div className="flex justify-between text-[11px] text-slate-400">
                  {Array.from({ length: totalHours + 1 }, (_, i) => (
                    <span key={i} className="tabular-nums">{shiftStart + i}:00</span>
                  ))}
                </div>
              </div>
            </div>

            {/* Officer rows */}
            <div className="space-y-2">
              {data.officers.map((officer) => (
                <div key={officer.officer_id} className="flex items-center gap-0">
                  {/* Officer label */}
                  <div className="w-24 shrink-0 text-[13px] font-semibold text-slate-200">
                    Officer #{officer.officer_id}
                  </div>

                  {/* Timeline bar */}
                  <div className="relative h-10 flex-1 rounded-md bg-white/[0.04]">
                    {officer.schedule.map((slot, idx) => {
                      const left = ((slot.start_hour - shiftStart) / totalHours) * 100;
                      const width = ((slot.end_hour - slot.start_hour) / totalHours) * 100;
                      const color = getZoneColor(slot.zone);

                      return (
                        <div
                          key={idx}
                          className="group absolute inset-y-1 flex items-center justify-center overflow-hidden rounded-md border transition-all hover:brightness-125 hover:z-10 hover:scale-y-110"
                          style={{
                            left: `${left}%`,
                            width: `${width}%`,
                            backgroundColor: `${color}40`,
                            borderColor: `${color}80`,
                          }}
                          title={`${slot.zone} · ${slot.start_hour}:00–${slot.end_hour}:00 · ₹${(slot.expected_savings_inr / 1000).toFixed(0)}K savings`}
                        >
                          <span className="truncate px-2 text-[13px] font-semibold text-white">
                            {slot.zone}
                          </span>

                          {/* Hover tooltip */}
                          <div className="pointer-events-none absolute bottom-full left-1/2 z-50 mb-2 hidden w-52 -translate-x-1/2 rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] p-3 shadow-xl group-hover:block">
                            <div className="text-[13px] font-bold text-white">{slot.zone}</div>
                            <div className="mt-1 text-[12px] text-slate-200">
                              {slot.start_hour}:00–{slot.end_hour}:00 · <span className="text-green-400">₹{slot.expected_savings_inr.toLocaleString("en-IN")}</span>
                            </div>
                            <div className="absolute left-1/2 top-full -translate-x-1/2 border-4 border-transparent border-t-[#0F1320]" />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>

            {/* Zone legend */}
            <div className="mt-4 flex flex-wrap gap-3 border-t border-[var(--color-border-subtle)] pt-3">
              {Object.entries(ZONE_COLORS).map(([zone, color]) => (
                <div key={zone} className="flex items-center gap-1.5">
                  <div className="h-3 w-3 rounded-sm" style={{ backgroundColor: color }} />
                  <span className="text-[12px] text-slate-300">{zone}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
