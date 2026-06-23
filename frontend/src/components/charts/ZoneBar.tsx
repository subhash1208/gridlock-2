// @ts-nocheck
"use client";

import { useMemo, useCallback } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import { Skeleton } from "@/components/ui/skeleton";
import { CHART_COLORS } from "@/lib/constants";
import { useFilterStore } from "@/stores/filterStore";
import type { ZoneItem } from "@/types/api";

interface ZoneBarProps {
  zones: ZoneItem[];
  topN?: number;
  loading?: boolean;
  className?: string;
  onZoneClick?: (zone: string) => void;
}

/**
 * Horizontal bar chart for top zones by violation count.
 * Recharts BarChart — interactive with click-to-filter, hover tooltip.
 */
export function ZoneBar({ zones, topN = 12, loading = false, className = "", onZoneClick }: ZoneBarProps) {
  const { setSelectedZone } = useFilterStore();

  const items = useMemo(
    () =>
      [...zones]
        .sort((a, b) => b.violation_count - a.violation_count)
        .slice(0, topN)
        .map((z) => ({ name: z.zone, violations: z.violation_count, lat: z.lat, lon: z.lon })),
    [zones, topN],
  );

  const handleClick = useCallback(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (data: any) => {
      if (data?.name) {
        setSelectedZone(data.name);
        onZoneClick?.(data.name);
      }
    },
    [setSelectedZone, onZoneClick],
  );

  if (loading) {
    return (
      <div className={`space-y-3 ${className}`}>
        {Array.from({ length: 6 }).map((_, i) => (
          <Skeleton key={i} className="h-8 w-full" />
        ))}
      </div>
    );
  }

  if (!items.length) {
    return (
      <div className={`flex h-32 items-center justify-center text-sm text-slate-400 ${className}`}>
        No zone data available
      </div>
    );
  }

  return (
    <div className={className}>
      <ResponsiveContainer width="100%" height={Math.max(220, items.length * 28)}>
        <BarChart
          data={items}
          layout="vertical"
          margin={{ top: 4, right: 60, bottom: 4, left: 100 }}
          barCategoryGap="20%"
        >
          <CartesianGrid
            strokeDasharray="3 3"
            stroke="rgba(128,128,128,0.15)"
            horizontal={false}
          />
          <XAxis
            type="number"
            tick={{ fill: "#1F2937", fontSize: 11 }}
            axisLine={{ stroke: "rgba(128,128,128,0.2)" }}
            tickLine={false}
            tickFormatter={(v: number) => v >= 1000 ? `${(v / 1000).toFixed(0)}K` : String(v)}
          />
          <YAxis
            type="category"
            dataKey="name"
            tick={{ fill: "#1F2937", fontSize: 12, fontWeight: 500 }}
            axisLine={false}
            tickLine={false}
            width={95}
          />
          <Tooltip
            cursor={{ fill: "rgba(255,255,255,0.04)" }}
            contentStyle={{
              background: "var(--color-bg-surface)",
              border: "1px solid var(--color-border-default)",
              borderRadius: "10px",
              fontSize: "13px",
              color: "var(--color-text-primary)",
              boxShadow: "0 8px 32px rgba(0,0,0,0.2)",
            }}
            labelStyle={{ color: "#94a3b8", fontSize: "11px", marginBottom: "4px" }}
            formatter={(value: number) => [value.toLocaleString("en-IN"), "Violations"]}
          />
          <Bar
            dataKey="violations"
            radius={[0, 6, 6, 0]}
            onClick={handleClick}
            style={{ cursor: "pointer" }}
          >
            {items.map((_, idx) => (
              <Cell
                key={idx}
                fill={CHART_COLORS[idx % CHART_COLORS.length]}
                fillOpacity={0.75}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
