"use client";

/**
 * CorridorList — shows detected congestion corridors with zone chains + metrics.
 * Fetches from GET /api/v1/corridors via TanStack Query.
 */

import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

interface Corridor {
  corridor_id: number;
  name: string;
  zones: string[];
  total_violations: number;
  length_km: number;
  vehicles_affected_daily: number;
  congestion_cost_daily_inr: number;
}

interface CorridorData {
  corridors: Corridor[];
  total: number;
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export function CorridorList() {
  const { data, isLoading } = useQuery<CorridorData>({
    queryKey: ["corridors"],
    queryFn: () => fetch(`${API_BASE}/api/v1/corridors?top_n=5`).then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
    retry: 3,
  });

  if (isLoading) {
    return (
      <Card>
        <CardHeader><CardTitle>Congestion Corridors</CardTitle></CardHeader>
        <CardContent><div className="h-40 animate-pulse rounded bg-white/10" /></CardContent>
      </Card>
    );
  }

  if (!data || !data.corridors?.length) {
    return (
      <Card>
        <CardHeader><CardTitle>Congestion Corridors</CardTitle></CardHeader>
        <CardContent><p className="text-sm text-slate-500">No corridors detected</p></CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle>Congestion Corridors</CardTitle>
          <span className="text-[11px] font-medium text-amber-400">{data.total} detected</span>
        </div>
        <p className="text-[12px] text-slate-300">Connected zones forming violation chains — enforcement in one zone impacts the entire corridor.</p>
      </CardHeader>
      <CardContent>
        <div className="max-h-[28rem] space-y-3 overflow-y-auto scroll-shadow">
          {data.corridors.map((c) => (
            <div key={c.corridor_id} className="rounded-lg border border-white/[0.08] bg-white/[0.03] p-4 transition-colors hover:border-white/[0.15] hover:bg-white/[0.05]">
              <div className="flex items-center justify-between">
                <span className="text-[14px] font-bold text-white">{c.name}</span>
                <span className="text-[12px] text-slate-300">{c.length_km} km</span>
              </div>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {c.zones.slice(0, 6).map((z, i) => (
                  <span key={i} className="rounded bg-[#7C3AED]/20 px-2 py-0.5 text-[11px] font-medium text-[#A78BFA]">
                    {z}
                  </span>
                ))}
                {c.zones.length > 6 && (
                  <span className="text-[11px] text-slate-400">+{c.zones.length - 6} more</span>
                )}
              </div>
              <div className="mt-3 flex gap-5 text-[13px] text-slate-300">
                <span><strong className="text-white">{c.total_violations.toLocaleString("en-IN")}</strong> violations</span>
                <span><strong className="text-white">{c.vehicles_affected_daily}</strong> vehicles/day</span>
                <span><strong className="text-amber-400">₹{(c.congestion_cost_daily_inr / 1000).toFixed(0)}K</strong>/day</span>
              </div>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}
