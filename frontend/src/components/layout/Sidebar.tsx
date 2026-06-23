"use client";

import { RefreshCw, SlidersHorizontal } from "lucide-react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import type { ZoneItem } from "@/types/api";

interface SidebarProps {
  zones: ZoneItem[];
  selectedZone: string;
  onZoneChange: (zone: string) => void;
  period: number;
  onPeriodChange: (period: number) => void;
  onRefresh: () => void;
  /** Optional panel rendered flush at the bottom (e.g. AIChatPanel, TimeSlider). */
  footer?: React.ReactNode;
}

const PERIOD_OPTIONS = [
  { value: "30", label: "Last 30 days" },
  { value: "60", label: "Last 60 days" },
  { value: "90", label: "Last 90 days" },
  { value: "180", label: "Last 6 months" },
  { value: "365", label: "Last year" },
];

export function Sidebar({
  zones,
  selectedZone,
  onZoneChange,
  period,
  onPeriodChange,
  onRefresh,
  footer,
}: SidebarProps) {
  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-[var(--color-border-default)] bg-[var(--color-bg-surface)]">
      {/* Scrollable filter section */}
      <div className="flex flex-1 flex-col gap-6 overflow-y-auto px-4 py-6">
        {/* Header */}
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-[#7C3AED]" />
          <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#637592]">
            Filters
          </span>
        </div>

        {/* Zone filter */}
        <div className="space-y-2">
          <label className="text-xs font-medium text-slate-500">
            Police Station Zone
          </label>
          <Select value={selectedZone} onValueChange={onZoneChange}>
            <SelectTrigger className="w-full">
              <SelectValue placeholder="All zones" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All zones</SelectItem>
              {zones.map((z) => (
                <SelectItem key={z.zone} value={z.zone}>
                  {z.zone}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {/* Period filter */}
        <div className="space-y-2">
          <label className="text-xs font-medium text-slate-500">
            Time Period
          </label>
          <Select
            value={String(period)}
            onValueChange={(v) => onPeriodChange(Number(v))}
          >
            <SelectTrigger className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {PERIOD_OPTIONS.map((opt) => (
                <SelectItem key={opt.value} value={opt.value}>
                  {opt.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {/* Top zones summary */}
        {zones.length > 0 && (
          <div className="space-y-2">
            <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#637592]">
              Top Zones by Violations
            </span>
            <ul className="space-y-1.5">
              {zones.slice(0, 5).map((z, i) => (
                <li
                  key={z.zone}
                  className={`flex cursor-pointer items-center justify-between rounded-lg px-2 py-1.5 text-xs transition-colors ${
                    z.zone === selectedZone
                      ? "bg-[#7C3AED]/15 text-[#7C3AED]"
                      : "hover:bg-white/[0.04]"
                  }`}
                  onClick={() => onZoneChange(z.zone)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => e.key === "Enter" && onZoneChange(z.zone)}
                >
                  <span className="flex items-center gap-2 text-[#9BACC8]">
                    <span
                      className="inline-block h-1.5 w-1.5 rounded-full"
                      style={{
                        background:
                          i === 0 ? "#ef4444" : i < 3 ? "#f59e0b" : "#7C3AED",
                      }}
                    />
                    {z.zone}
                  </span>
                  <span className="tabular-nums text-[#637592]">
                    {z.violation_count.toLocaleString()}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Refresh — pushed to bottom of scrollable area */}
        <div className="mt-auto">
          <Button
            variant="outline"
            size="sm"
            className="w-full gap-2"
            onClick={onRefresh}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh Data
          </Button>
        </div>
      </div>

      {/* Footer slot — AI chat panel, time slider, etc. */}
      {footer}
    </aside>
  );
}
