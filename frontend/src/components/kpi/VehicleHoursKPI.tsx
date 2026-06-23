"use client";

/**
 * VehicleHoursKPI — Hero KPI cards for Vehicle-Hours Saved and Carbon Reduction.
 * Judge-friendly business metrics that quantify the real-world impact.
 */

import { useQuery } from "@tanstack/react-query";
import { Clock, Leaf, TrendingDown } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface CitySummary {
  total_vehicle_hours_lost: number;
  total_economic_cost_daily_inr: number;
  vehicle_hours_saved_potential: number;
  co2_idle_daily_kg: number;
  co2_saved_potential_kg: number;
  unnamed_blind_spot_pct: number;
  critical_zones: number;
  high_zones: number;
}

function formatCrore(inr: number): string {
  if (inr >= 10000000) return `${(inr / 10000000).toFixed(1)} Cr`;
  if (inr >= 100000) return `${(inr / 100000).toFixed(1)} L`;
  return inr.toLocaleString("en-IN");
}

export function VehicleHoursKPI() {
  const { data } = useQuery<CitySummary>({
    queryKey: ["city-summary"],
    queryFn: () => fetch(`${API_BASE}/api/v1/congestion/summary`).then(r => r.json()),
    staleTime: 60_000,
  });

  if (!data) return null;

  const cards = [
    {
      label: "Vehicle-Hours Lost/Day",
      value: data.total_vehicle_hours_lost?.toLocaleString() ?? "—",
      icon: Clock,
      color: "text-amber-400",
      bg: "bg-amber-500/10",
    },
    {
      label: "Potential Hours Saved",
      value: data.vehicle_hours_saved_potential?.toLocaleString() ?? "—",
      icon: TrendingDown,
      color: "text-emerald-400",
      bg: "bg-emerald-500/10",
      subtitle: "if top 10 zones enforced",
    },
    {
      label: "CO\u2082 Idle/Day",
      value: `${(data.co2_idle_daily_kg / 1000).toFixed(1)} tonnes`,
      icon: Leaf,
      color: "text-red-400",
      bg: "bg-red-500/10",
    },
    {
      label: "Monthly Cost",
      value: `\u20B9${formatCrore(data.total_economic_cost_daily_inr * 30)}`,
      icon: TrendingDown,
      color: "text-violet-400",
      bg: "bg-violet-500/10",
      subtitle: "/month city-wide",
    },
  ];

  return (
    <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
      {cards.map((card) => (
        <div
          key={card.label}
          className={`rounded-lg border border-[var(--color-border-subtle)] ${card.bg} px-3 py-2`}
        >
          <div className="flex items-center gap-1.5 mb-1">
            <card.icon className={`h-3.5 w-3.5 ${card.color}`} />
            <span className="text-[10px] uppercase tracking-wide text-[var(--color-text-muted)]">
              {card.label}
            </span>
          </div>
          <div className={`text-lg font-bold font-mono ${card.color}`}>
            {card.value}
          </div>
          {card.subtitle && (
            <div className="text-[9px] text-[var(--color-text-muted)] mt-0.5">{card.subtitle}</div>
          )}
        </div>
      ))}
    </div>
  );
}
