"use client";
import { useQuery } from "@tanstack/react-query";
import { ShieldCheck } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface IntegrityScoreResponse {
  integrity_score: number;
  label: string;
  rejection_penalty: number;
  night_spike_penalty: number;
  ghost_zone_penalty: number;
  total_records: number;
}

export function IntegrityBadge() {
  const { data } = useQuery<IntegrityScoreResponse>({
    queryKey: ["integrity"],
    queryFn: () => fetch(`${API_BASE}/api/v1/audit/integrity`).then(r => r.json()),
    staleTime: 300_000,
  });

  if (!data) return null;

  const score = data.integrity_score;
  const color = score >= 80 ? "text-green-400 bg-green-500/10 border-green-500/20" :
                score >= 60 ? "text-amber-400 bg-amber-500/10 border-amber-500/20" :
                "text-red-400 bg-red-500/10 border-red-500/20";

  const penalties = [];
  if (data.rejection_penalty > 0) penalties.push(`Rejection: ${data.rejection_penalty}`);
  if (data.night_spike_penalty > 0) penalties.push(`Night Spike: ${data.night_spike_penalty}`);
  if (data.ghost_zone_penalty > 0) penalties.push(`Ghost Zone: ${data.ghost_zone_penalty}`);
  const penaltiesStr = penalties.length > 0 ? penalties.join(", ") : "No penalties";

  return (
    <div className="group relative">
      <div
        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${color}`}
      >
        <ShieldCheck className="h-3 w-3" />
        <span>Integrity: {score}%</span>
      </div>
      <div className="pointer-events-none absolute right-0 top-full z-50 mt-2 hidden w-72 rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] p-4 shadow-xl group-hover:block">
        <div className="text-[12px] font-bold text-[var(--color-text-primary)]">Data Integrity Score: {score}%</div>
        <p className="mt-1 text-[11px] text-[var(--color-text-muted)]">
          Measures data quality across {data.total_records.toLocaleString()} records. Score below 100% due to penalties:
        </p>
        <ul className="mt-2 space-y-1 text-[11px] text-[var(--color-text-secondary)]">
          {data.rejection_penalty > 0 && <li>• Rejection penalty: <span className="font-semibold text-red-500">-{data.rejection_penalty.toFixed(1)}%</span> (invalid/duplicate records)</li>}
          {data.night_spike_penalty > 0 && <li>• Night spike penalty: <span className="font-semibold text-amber-500">-{data.night_spike_penalty.toFixed(1)}%</span> (suspicious off-hour spikes)</li>}
          {data.ghost_zone_penalty > 0 && <li>• Ghost zone penalty: <span className="font-semibold text-amber-500">-{data.ghost_zone_penalty.toFixed(1)}%</span> (zones with no patrol coverage)</li>}
          {penalties.length === 0 && <li>• No penalties detected</li>}
        </ul>
        <p className="mt-2 text-[10px] text-[var(--color-text-muted)]">Label: {data.label}</p>
      </div>
    </div>
  );
}
