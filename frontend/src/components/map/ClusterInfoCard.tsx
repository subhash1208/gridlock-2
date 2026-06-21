"use client";

/**
 * ClusterInfoCard — glassmorphism popup shown when user clicks a hotspot cluster.
 *
 * Features:
 * - Framer Motion spring entrance (scale + opacity)
 * - Chat-bubble downward arrow pointing to the cluster
 * - Key stats: violation count + severity percentage
 * - "Deploy Officer" action button
 */

import { AnimatePresence, motion } from "motion/react";
import type { HotspotResponse } from "@/types/api";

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

  // Keep card inside viewport
  const safeX =
    typeof window !== "undefined"
      ? Math.min(screenPos.x, window.innerWidth - 280)
      : screenPos.x;
  const safeY = Math.max(screenPos.y - 160, 20);

  const severityColor =
    cluster.severity >= 0.75
      ? "#ef4444"
      : cluster.severity >= 0.65
        ? "#f59e0b"
        : "#22c55e";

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
        className="absolute z-50 w-64 rounded-xl border border-white/10 bg-[#161B22]/95 p-3.5 shadow-2xl backdrop-blur-md"
        style={{ left: safeX, top: safeY }}
      >
        {/* Chat-bubble downward arrow */}
        <div className="absolute -bottom-2 left-5 h-0 w-0 border-l-[7px] border-r-[7px] border-t-[7px] border-l-transparent border-r-transparent border-t-[#161B22]/95" />

        {/* Header */}
        <div className="flex items-center justify-between">
          <span className="max-w-[190px] truncate text-sm font-semibold text-white">
            {cluster.zone}
          </span>
          <button
            onClick={onClose}
            className="ml-2 text-xs text-slate-500 transition-colors hover:text-white"
            aria-label="Close"
          >
            ✕
          </button>
        </div>

        {/* Stats grid */}
        <div className="mt-2.5 grid grid-cols-2 gap-2 text-xs">
          <div className="rounded-lg bg-white/[0.04] px-2.5 py-2">
            <div className="text-slate-500">Violations</div>
            <div className="mt-0.5 font-bold tabular-nums text-white">
              {cluster.violation_count.toLocaleString("en-IN")}
            </div>
          </div>
          <div className="rounded-lg px-2.5 py-2" style={{ background: severityBg }}>
            <div className="text-slate-500">Severity</div>
            <div className="mt-0.5 font-bold" style={{ color: severityColor }}>
              {(cluster.severity * 100).toFixed(0)}%
            </div>
          </div>
        </div>

        {/* Cluster ID + H3 cell */}
        <div className="mt-2 flex items-center gap-2 text-[10px] text-slate-600">
          <span>Cluster #{cluster.cluster_id}</span>
          {cluster.h3_cell && (
            <>
              <span>·</span>
              <span className="font-mono">{cluster.h3_cell.slice(0, 8)}…</span>
            </>
          )}
        </div>

        {/* Deploy action */}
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
