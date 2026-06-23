// @ts-nocheck
"use client";

import { useMemo } from "react";
import {
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Brush,
  Area,
  ComposedChart,
} from "recharts";
import { Skeleton } from "@/components/ui/skeleton";
import type { TrendPoint } from "@/types/api";

interface TrendChartProps {
  data: TrendPoint[];
  loading?: boolean;
  className?: string;
}

/**
 * Daily violation trend — Recharts LineChart with tooltip, area fill,
 * brush (zoom/pan), and crosshair.
 */
export function TrendChart({ data, loading = false, className = "" }: TrendChartProps) {
  const chartData = useMemo(
    () =>
      data.map((d) => ({
        date: d.date.slice(5), // MM-DD
        fullDate: d.date,
        count: d.count,
      })),
    [data],
  );

  if (loading) {
    return <Skeleton className={`h-[220px] w-full rounded-lg ${className}`} />;
  }

  if (!chartData.length) {
    return (
      <div className={`flex h-40 items-center justify-center text-sm text-slate-400 ${className}`}>
        No trend data available
      </div>
    );
  }

  return (
    <div className={`h-full ${className}`}>
      <ResponsiveContainer width="100%" height="100%" minHeight={160}>
        <ComposedChart data={chartData} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
          <defs>
            <linearGradient id="trendAreaGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#7C3AED" stopOpacity={0.3} />
              <stop offset="95%" stopColor="#7C3AED" stopOpacity={0.02} />
            </linearGradient>
          </defs>
          <CartesianGrid
            strokeDasharray="3 3"
            stroke="rgba(128,128,128,0.15)"
            vertical={false}
          />
          <XAxis
            dataKey="date"
            tick={{ fill: "#1F2937", fontSize: 11 }}
            axisLine={{ stroke: "rgba(128,128,128,0.2)" }}
            tickLine={false}
            interval="preserveStartEnd"
            minTickGap={40}
          />
          <YAxis
            tick={{ fill: "#1F2937", fontSize: 11 }}
            axisLine={false}
            tickLine={false}
            tickFormatter={(v: number) => v >= 1000 ? `${(v / 1000).toFixed(1)}K` : String(v)}
            width={45}
          />
          <Tooltip
            cursor={{ stroke: "rgba(124,58,237,0.4)", strokeDasharray: "4 4" }}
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
            labelFormatter={(label: string) => `Date: ${label}`}
          />
          <Area
            type="monotone"
            dataKey="count"
            fill="url(#trendAreaGrad)"
            stroke="none"
          />
          <Line
            type="monotone"
            dataKey="count"
            stroke="#7C3AED"
            strokeWidth={2.5}
            dot={false}
            activeDot={{ r: 5, fill: "#7C3AED", stroke: "#0F1320", strokeWidth: 2 }}
          />
          {/* Brush for zoom/pan — dark-themed, no tick labels */}
          {chartData.length > 30 && (
            <Brush
              dataKey="date"
              height={20}
              stroke="rgba(124,58,237,0.4)"
              fill="#131929"
              travellerWidth={6}
              startIndex={0}
              endIndex={chartData.length - 1}
              tickFormatter={() => ""}
            />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
