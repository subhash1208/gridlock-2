"use client";

import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from "recharts";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface FoldResult {
  fold: number;
  train_start: string;
  train_end: string;
  val_start: string;
  val_end: string;
  train_size: number;
  val_size: number;
  rmse: number;
  mae: number;
  r2: number;
}

export function BacktestChart() {
  const { data, isLoading } = useQuery<FoldResult[]>({
    queryKey: ["backtest"],
    queryFn: () =>
      fetch(`${API_BASE}/api/v1/prediction/walk-forward?n_splits=4`).then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
  });

  // Aggregate metrics across folds
  const avgRmse = data?.length
    ? (data.reduce((s, f) => s + f.rmse, 0) / data.length).toFixed(1)
    : null;
  const avgMae = data?.length
    ? (data.reduce((s, f) => s + f.mae, 0) / data.length).toFixed(1)
    : null;
  const avgR2 = data?.length
    ? (data.reduce((s, f) => s + f.r2, 0) / data.length).toFixed(2)
    : null;

  // Chart data: one point per fold
  const chartData = (data ?? []).map((f) => ({
    fold: `Fold ${f.fold}`,
    RMSE: Math.round(f.rmse * 10) / 10,
    MAE: Math.round(f.mae * 10) / 10,
    R2: Math.round(f.r2 * 100) / 100,
  }));

  return (
    <Card>
      <CardHeader>
        <CardTitle>Model Accuracy — Walk-Forward Backtest</CardTitle>
        {data && (
          <div className="flex gap-2 flex-wrap mt-1">
            {[
              ["Avg MAE", avgMae],
              ["Avg RMSE", avgRmse],
              ["Avg R²", avgR2],
            ].map(([label, val]) => (
              <span
                key={String(label)}
                className="text-xs px-2 py-0.5 rounded-full bg-[var(--color-bg-raised)] text-[var(--color-text-muted)]"
              >
                {label}: {val}
              </span>
            ))}
          </div>
        )}
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <Skeleton className="h-[220px] w-full" />
        ) : !data?.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No backtest data available</p>
        ) : (
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={chartData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="fold" tick={{ fontSize: 11, fill: "#1F2937" }} />
              <YAxis yAxisId="left" tick={{ fontSize: 11, fill: "#1F2937" }} />
              <YAxis yAxisId="right" orientation="right" domain={[0, 1]} tick={{ fontSize: 11, fill: "#1F2937" }} />
              <Tooltip
                contentStyle={{
                  background: "#161B22",
                  border: "1px solid rgba(255,255,255,0.1)",
                  borderRadius: 6,
                  color: "#f0f0f0",
                  fontSize: 12,
                }}
              />
              <Legend wrapperStyle={{ fontSize: 12, color: "#94a3b8" }} />
              <Line
                yAxisId="left"
                type="monotone"
                dataKey="RMSE"
                stroke="#f97316"
                dot={{ fill: "#f97316", r: 3 }}
                strokeWidth={2}
              />
              <Line
                yAxisId="left"
                type="monotone"
                dataKey="MAE"
                stroke="#94a3b8"
                dot={{ fill: "#94a3b8", r: 3 }}
                strokeWidth={2}
              />
              <Line
                yAxisId="right"
                type="monotone"
                dataKey="R2"
                stroke="#7C3AED"
                dot={{ fill: "#7C3AED", r: 3 }}
                strokeWidth={2}
              />
            </LineChart>
          </ResponsiveContainer>
        )}
      </CardContent>
    </Card>
  );
}
