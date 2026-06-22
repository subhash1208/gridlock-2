"use client";

/**
 * CISProgressBars — Visual breakdown of CIS sub-scores as horizontal bars.
 * Shows which factors drive a zone's congestion impact (AHP-weighted).
 */

interface CISBreakdown {
  freq_score: number;
  severity_score: number;
  peak_hour_frac: number;
  centrality_score: number;
  persistence_score: number;
  cis: number;
  contrastive_explanation?: string;
}

interface CISProgressBarsProps {
  data: CISBreakdown;
  zoneName: string;
  className?: string;
}

const COMPONENTS = [
  { key: "freq_score", label: "Frequency", color: "bg-red-500" },
  { key: "severity_score", label: "Severity", color: "bg-amber-500" },
  { key: "peak_hour_frac", label: "Peak Timing", color: "bg-orange-500" },
  { key: "centrality_score", label: "Centrality", color: "bg-violet-500" },
  { key: "persistence_score", label: "Persistence", color: "bg-cyan-500" },
] as const;

export function CISProgressBars({ data, zoneName, className }: CISProgressBarsProps) {
  return (
    <div className={className || "space-y-3"}>
      <div className="flex items-center justify-between mb-1.5 shrink-0">
        <h4 className="text-xs font-semibold text-[var(--color-text-muted)]">{zoneName}</h4>
        <span className="text-sm font-bold font-mono text-violet-400">
          CIS: {(data.cis * 100).toFixed(1)}
        </span>
      </div>

      <div className="flex-1 flex flex-col justify-between py-1 min-h-[160px]">
        {COMPONENTS.map(({ key, label, color }) => {
          const value = (data[key as keyof CISBreakdown] as number) ?? 0;
          const pct = Math.round(value * 100);
          return (
            <div key={key} className="flex items-center gap-2 py-0.5">
              <span className="text-[10px] text-[#94A3B8] w-20 shrink-0">
                {label}
              </span>
              <div className="flex-1 h-2 rounded-full bg-white/[0.04] overflow-hidden">
                <div
                  className={`h-full rounded-full ${color} transition-all duration-500`}
                  style={{ width: `${pct}%` }}
                />
              </div>
              <span className="text-[10px] font-mono text-[#64748B] w-8 text-right">
                {pct}%
              </span>
            </div>
          );
        })}
      </div>

      {data.contrastive_explanation && (
        <p className="mt-3 text-[10px] text-[#64748B] italic border-t border-white/[0.04] pt-2 shrink-0">
          {data.contrastive_explanation}
        </p>
      )}
    </div>
  );
}
