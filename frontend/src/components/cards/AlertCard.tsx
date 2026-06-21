"use client";

import { AlertTriangle, Bell, Clock } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { cn, formatTime } from "@/lib/utils";
import type { AlertItem, AlertPriority } from "@/types/api";

interface AlertCardProps {
  alert: AlertItem;
  isNew?: boolean;
  className?: string;
}

const PRIORITY_STYLES: Record<AlertPriority, { border: string; glow: string }> = {
  HIGH: { border: "border-red-500/40", glow: "shadow-[0_0_12px_rgba(239,68,68,0.2)]" },
  MEDIUM: { border: "border-amber-500/40", glow: "shadow-[0_0_8px_rgba(245,158,11,0.15)]" },
  LOW: { border: "border-white/10", glow: "" },
};

const PRIORITY_ICON_COLOR: Record<AlertPriority, string> = {
  HIGH: "text-red-400",
  MEDIUM: "text-amber-400",
  LOW: "text-blue-400",
};

/** Maps priority strings to badge variant prop. */
function priorityVariant(priority: AlertPriority) {
  if (priority === "HIGH") return "high" as const;
  if (priority === "MEDIUM") return "medium" as const;
  return "low" as const;
}

export function AlertCard({ alert, isNew = false, className }: AlertCardProps) {
  const { border, glow } = PRIORITY_STYLES[alert.priority];
  const iconColor = PRIORITY_ICON_COLOR[alert.priority];

  return (
    <div
      className={cn(
        "relative rounded-xl border bg-white/[0.04] p-4 transition-all",
        border,
        glow,
        isNew && "animate-fade-in",
        className,
      )}
    >
      {/* New badge */}
      {isNew && (
        <span className="absolute right-3 top-3 rounded-full bg-accent/20 px-2 py-0.5 text-[10px] font-semibold text-accent">
          NEW
        </span>
      )}

      <div className="flex items-start gap-3">
        {/* Icon */}
        <div
          className={cn(
            "mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg",
            alert.priority === "HIGH"
              ? "bg-red-500/15"
              : alert.priority === "MEDIUM"
                ? "bg-amber-500/15"
                : "bg-blue-500/15",
          )}
        >
          {alert.priority === "HIGH" ? (
            <AlertTriangle className={cn("h-4 w-4", iconColor)} />
          ) : (
            <Bell className={cn("h-4 w-4", iconColor)} />
          )}
        </div>

        {/* Content */}
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="truncate text-sm font-medium text-white">
              {alert.zone}
            </span>
            <Badge variant={priorityVariant(alert.priority)}>
              {alert.priority}
            </Badge>
          </div>

          <p className="mt-0.5 text-xs text-slate-400">
            {alert.count.toLocaleString()} violations detected
          </p>

          {/* Severity bar */}
          <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-white/10">
            <div
              className="h-full rounded-full transition-all duration-500"
              style={{
                width: `${Math.round(alert.severity * 100)}%`,
                background:
                  alert.severity >= 0.7
                    ? "#ef4444"
                    : alert.severity >= 0.4
                      ? "#f59e0b"
                      : "#22c55e",
              }}
            />
          </div>

          <div className="mt-1.5 flex items-center gap-1 text-[10px] text-slate-500">
            <Clock className="h-3 w-3" />
            {formatTime(alert.timestamp)}
          </div>
        </div>
      </div>
    </div>
  );
}
