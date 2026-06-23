"use client";

import { useMemo, useState, useCallback } from "react";
import { DOW_LABELS, hourLabel } from "@/lib/constants";
import { heatColor } from "@/lib/utils";
import { Skeleton } from "@/components/ui/skeleton";
import type { HeatmapCell } from "@/types/api";

interface HeatmapChartProps {
  data: HeatmapCell[];
  loading?: boolean;
  className?: string;
  /** Called when a cell, row, or column is clicked — provides hour+day filter. */
  onCellClick?: (filter: { hour?: number; dayOfWeek?: number }) => void;
}

/**
 * Interactive Hour × Day-of-Week violation heatmap.
 * - Click a cell → filters by that exact hour + day
 * - Click a row label → filters by hour (all days)
 * - Click a column label → filters by day (all hours)
 * - Hover → rich tooltip with exact count
 * - Selected cell/row/col highlights, rest dims
 */
export function HeatmapChart({
  data,
  loading = false,
  className = "",
  onCellClick,
}: HeatmapChartProps) {
  const [selection, setSelection] = useState<{ hour?: number; day?: number } | null>(null);
  const [hoveredCell, setHoveredCell] = useState<{ hour: number; day: number; count: number } | null>(null);

  const { grid, maxCount } = useMemo(() => {
    const grid: Record<number, Record<number, number>> = {};
    let max = 1;
    for (let h = 0; h < 24; h++) {
      grid[h] = {};
      for (let d = 1; d <= 7; d++) grid[h][d] = 0;
    }
    for (const cell of data) {
      grid[cell.hour][cell.day_of_week] = cell.count;
      if (cell.count > max) max = cell.count;
    }
    return { grid, maxCount: max };
  }, [data]);

  const handleCellClick = useCallback(
    (hour: number, day: number) => {
      const isSame = selection?.hour === hour && selection?.day === day;
      if (isSame) {
        setSelection(null);
        onCellClick?.({});
      } else {
        setSelection({ hour, day });
        onCellClick?.({ hour, dayOfWeek: day });
      }
    },
    [selection, onCellClick],
  );

  const handleRowClick = useCallback(
    (hour: number) => {
      const isSame = selection?.hour === hour && selection?.day === undefined;
      if (isSame) {
        setSelection(null);
        onCellClick?.({});
      } else {
        setSelection({ hour, day: undefined });
        onCellClick?.({ hour });
      }
    },
    [selection, onCellClick],
  );

  const handleColClick = useCallback(
    (day: number) => {
      const isSame = selection?.day === day && selection?.hour === undefined;
      if (isSame) {
        setSelection(null);
        onCellClick?.({});
      } else {
        setSelection({ hour: undefined, day });
        onCellClick?.({ dayOfWeek: day });
      }
    },
    [selection, onCellClick],
  );

  const isHighlighted = useCallback(
    (hour: number, day: number): boolean => {
      if (!selection) return true;
      if (selection.hour !== undefined && selection.day !== undefined) {
        return selection.hour === hour && selection.day === day;
      }
      if (selection.hour !== undefined) return selection.hour === hour;
      if (selection.day !== undefined) return selection.day === day;
      return true;
    },
    [selection],
  );

  if (loading) {
    return (
      <div className={`space-y-2 ${className}`}>
        {Array.from({ length: 8 }).map((_, i) => (
          <Skeleton key={i} className="h-7 w-full" />
        ))}
      </div>
    );
  }

  return (
    <div className={`overflow-x-auto ${className}`}>
      <div className="relative min-w-[480px]">

        {/* Clear filter button — top-right */}
        {selection && (
          <div className="mb-2 flex justify-end">
            <button
              onClick={() => {
                setSelection(null);
                onCellClick?.({});
              }}
              className="rounded-lg border border-red-400/40 bg-red-500/15 px-3.5 py-1.5 text-[13px] font-semibold text-red-300 transition-all hover:border-red-400 hover:bg-red-500/25 hover:text-white"
            >
              ✕ Clear Filter
            </button>
          </div>
        )}

        {/* Day-of-week header — clickable */}
        <div className="mb-1 grid" style={{ gridTemplateColumns: "3.5rem repeat(7, 1fr)" }}>
          <div />
          {[1, 2, 3, 4, 5, 6, 7].map((d) => (
            <button
              key={d}
              onClick={() => handleColClick(d)}
              className={`text-center text-[11px] font-semibold transition-colors hover:text-white ${
                selection?.day === d && selection?.hour === undefined
                  ? "text-[#7C3AED]"
                  : "text-slate-400"
              }`}
              title={`Filter: ${DOW_LABELS[d]} (all hours)`}
            >
              {DOW_LABELS[d]}
            </button>
          ))}
        </div>

        {/* Hour rows */}
        {Array.from({ length: 24 }, (_, h) => (
          <div
            key={h}
            className="grid items-center"
            style={{ gridTemplateColumns: "3.5rem repeat(7, 1fr)" }}
          >
            {/* Hour label — clickable */}
            <button
              onClick={() => handleRowClick(h)}
              className={`pr-2 text-right text-[11px] transition-colors hover:text-white ${
                selection?.hour === h && selection?.day === undefined
                  ? "font-bold text-[#7C3AED]"
                  : "text-slate-500"
              }`}
              title={`Filter: ${hourLabel(h)} (all days)`}
            >
              {hourLabel(h)}
            </button>

            {[1, 2, 3, 4, 5, 6, 7].map((d) => {
              const count = grid[h]?.[d] ?? 0;
              const normalised = count / maxCount;
              const bg = count > 0 ? heatColor(normalised) : "rgba(255,255,255,0.03)";
              const highlighted = isHighlighted(h, d);
              const isSelected = selection?.hour === h && selection?.day === d;

              return (
                <button
                  key={d}
                  onClick={() => handleCellClick(h, d)}
                  onMouseEnter={() => setHoveredCell({ hour: h, day: d, count })}
                  onMouseLeave={() => setHoveredCell(null)}
                  className={`m-px h-6 rounded-sm transition-all ${
                    isSelected
                      ? "ring-2 ring-[#7C3AED] ring-offset-1 ring-offset-[#080C14]"
                      : ""
                  }`}
                  style={{
                    background: bg,
                    opacity: highlighted ? 1 : 0.25,
                    transform: highlighted ? "scale(1)" : "scale(0.95)",
                  }}
                  role="cell"
                  aria-label={`${hourLabel(h)} ${DOW_LABELS[d]}: ${count} violations`}
                  title={`${hourLabel(h)} ${DOW_LABELS[d]}: ${count.toLocaleString("en-IN")} violations — click to filter`}
                />
              );
            })}
          </div>
        ))}

        {/* Floating tooltip */}
        {hoveredCell && (
          <div className="pointer-events-none absolute right-2 top-2 z-10 rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] px-3 py-2 text-[12px] shadow-xl">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              {DOW_LABELS[hoveredCell.day]} · {hourLabel(hoveredCell.hour)}
            </div>
            <div className="mt-1 text-[16px] font-bold tabular-nums text-white">
              {hoveredCell.count.toLocaleString("en-IN")}
            </div>
            <div className="text-[10px] text-slate-500">violations</div>
          </div>
        )}

        {/* Legend */}
        <div className="mt-3 flex items-center justify-end">
          <div className="flex items-center gap-2">
            <span className="text-[11px] text-slate-400">Low</span>
            {[0, 0.25, 0.5, 0.75, 1].map((n) => (
              <div
                key={n}
                className="h-3 w-6 rounded-sm"
                style={{ background: heatColor(n) }}
              />
            ))}
            <span className="text-[11px] text-slate-400">High</span>
          </div>
        </div>
      </div>
    </div>
  );
}
