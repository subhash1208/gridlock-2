"use client";

import { useQuery } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import type { HotspotResponse } from "@/types/api";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface ClusterInfoCardProps {
  cluster: HotspotResponse | null;
  screenPos: { x: number; y: number };
  onClose: () => void;
  onDeploy: (zone: string) => void;
}

export function ClusterInfoCard({
  cluster,
  screenPos,
  onClose,
  onDeploy,
}: ClusterInfoCardProps) {
  if (!cluster) return null;

  const safeX =
    typeof window !== "undefined"
      ? Math.min(screenPos.x, window.innerWidth - 280)
      : screenPos.x;
  const safeY = Math.max(screenPos.y - 160, 20);

  const severityColor =
    cluster.severity >= 0.75 ? "#ef4444" : cluster.severity >= 0.65 ? "#f59e0b" : "#22c55e";
  const severityBg =
    cluster.severity >= 0.75
      ? "rgba(239,68,68,0.15)"
      : cluster.severity >= 0.65
        ? "rgba(245,158,11,0.15)"
        : "rgba(34,197,94,0.15)";

  return (
    <AnimatePresence>
      <motion.div
        key={cluster.cluster_id}
        initial={{ opacity: 0, scale: 0.85, y: 8 }}
        animate={{ opacity: 1, scale: 1, y: 0 }}
        exit={{ opacity: 0, scale: 0.9 }}
        transition={{ type: "spring", stiffness: 400, damping: 30 }}
        className="absolute z-50 w-64 rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-surface)]/95 p-3.5 shadow-2xl backdrop-blur-md"
        style={{ left: safeX, top: safeY }}
      >
        <div className="absolute -bottom-2 left-5 h-0 w-0 border-l-[7px] border-r-[7px] border-t-[7px] border-l-transparent border-r-transparent border-t-[var(--color-bg-surface)]" />

        <div className="flex items-center justify-between">
          <span className="max-w-[190px] truncate text-sm font-semibold text-[var(--color-text-primary)]">{cluster.zone}</span>
          <button onClick={onClose} className="ml-2 text-xs text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text-primary)]" aria-label="Close">✕</button>
        </div>

        <div className="mt-2.5 grid grid-cols-2 gap-2 text-xs">
          <div className="rounded-lg bg-[var(--color-bg-raised)]/50 px-2.5 py-2">
            <div className="text-[var(--color-text-muted)]">Violations</div>
            <div className="mt-0.5 font-bold tabular-nums text-[var(--color-text-primary)]">{cluster.violation_count.toLocaleString("en-IN")}</div>
          </div>
          <div className="rounded-lg px-2.5 py-2" style={{ background: severityBg }}>
            <div className="text-[var(--color-text-muted)]">Severity</div>
            <div className="mt-0.5 font-bold" style={{ color: severityColor }}>{(cluster.severity * 100).toFixed(0)}%</div>
          </div>
        </div>

        <DrillDown clusterId={cluster.cluster_id} />

        <div className="mt-2 flex items-center gap-2 text-[10px] text-[var(--color-text-muted)]">
          <span>Cluster #{cluster.cluster_id}</span>
          {cluster.h3_cell && (
            <><span>·</span><span className="font-mono">{cluster.h3_cell.slice(0, 8)}…</span></>
          )}
        </div>

        <button
          onClick={() => onDeploy(cluster.zone)}
          className="mt-3 w-full rounded-md bg-orange-500 py-1.5 text-xs font-medium text-white transition-colors hover:bg-orange-400 active:bg-orange-600"
        >
          Deploy Officer →
        </button>
      </motion.div>
    </AnimatePresence>
  );
}

function DrillDown({ clusterId }: { clusterId: number }) {
  const { data } = useQuery({
    queryKey: ["hotspot-detail", clusterId],
    queryFn: async () => {
      const r = await fetch(`${API_BASE}/api/v1/hotspots/${clusterId}`);
      if (!r.ok) return null;
      return r.json();
    },
    staleTime: 300_000,
    retry: false,
  });

  if (!data) return null;

  const topVehicles = Object.entries((data.vehicle_types ?? {}) as Record<string, number>)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);
  const maxVehicleCount = topVehicles[0]?.[1] ?? 1;

  const peakLabel = ((data.peak_hours ?? []) as number[])
    .slice(0, 3)
    .map((h) => `${String(h).padStart(2, "0")}:00`)
    .join(", ");

  return (
    <div className="mt-2.5 space-y-2 border-t border-[var(--color-border-subtle)] pt-2.5">
      {/* Top violations */}
      {((data.top_violations ?? []) as string[]).length > 0 && (
        <div className="flex flex-wrap gap-1">
          {((data.top_violations ?? []) as string[]).slice(0, 4).map((v) => (
            <span key={v} className="rounded-full bg-orange-500/15 px-2 py-0.5 text-[10px] text-orange-300">{v}</span>
          ))}
        </div>
      )}

      {/* Peak hours */}
      {peakLabel && (
        <p className="text-[10px] text-[var(--color-text-muted)]">Peak: {peakLabel}</p>
      )}

      {/* Vehicle type mini bars */}
      {topVehicles.length > 0 && (
        <div className="space-y-1">
          {topVehicles.map(([type, count]) => (
            <div key={type} className="flex items-center gap-1.5 text-[10px] text-[var(--color-text-muted)]">
              <span className="w-16 truncate">{type}</span>
              <div className="h-1 flex-1 overflow-hidden rounded-full bg-[var(--color-bg-raised)]">
                <div className="h-full rounded-full bg-violet-500" style={{ width: `${(count / maxVehicleCount) * 100}%` }} />
              </div>
              <span className="w-6 text-right tabular-nums text-[var(--color-text-muted)]">{count}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
