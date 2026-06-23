"use client";

import CountUp from "react-countup";
import { TrendingUp, TrendingDown, Minus } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";

interface KPICardProps {
  title: string;
  value: number | string;
  /** Numeric end value for the count-up animation (uses value if not provided). */
  numericValue?: number;
  /** Formatted display string to show after animation completes. */
  formattedValue?: string;
  subtitle?: string;
  trend?: "up" | "down" | "stable";
  trendLabel?: string;
  icon?: React.ReactNode;
  accentColor?: string;
  className?: string;
}

/**
 * Animated KPI card with glassmorphism style and react-countup animation.
 *
 * When `numericValue` is set, a CountUp animation runs for 1.2 s.
 * If `formattedValue` is also set, it is displayed as a static string
 * (used for monetary values like "₹1.49 Cr" that aren't raw integers).
 */
export function KPICard({
  title,
  value,
  numericValue,
  formattedValue,
  subtitle,
  trend,
  trendLabel,
  icon,
  accentColor = "#7C3AED",
  className,
}: KPICardProps) {
  const endValue = numericValue ?? (typeof value === "number" ? value : 0);
  const isNumeric = typeof value === "number" || numericValue !== undefined;

  const TrendIcon =
    trend === "up" ? TrendingUp : trend === "down" ? TrendingDown : Minus;

  const trendColor =
    trend === "up"
      ? "text-[#F87171]"
      : trend === "down"
        ? "text-[#34D399]"
        : "text-[#9BACC8]";

  return (
    <Card
      className={cn(
        "relative overflow-hidden border-[var(--color-border-default)] transition-shadow hover:shadow-card-hover",
        className,
      )}
    >
      {/* Coloured glow */}
      <div
        className="pointer-events-none absolute -right-6 -top-6 h-20 w-20 rounded-full opacity-20 blur-2xl"
        style={{ background: accentColor ?? "#7C3AED" }}
      />

      <CardHeader className="pb-2">
        <div className="flex items-center justify-between">
          <CardTitle className="text-[13px]">{title}</CardTitle>
          {icon && (
            <div className="flex h-10 w-10 items-center justify-center rounded-[8px] bg-[rgba(124,58,237,0.15)]">
              <span className="text-[#7C3AED]">{icon}</span>
            </div>
          )}
        </div>
      </CardHeader>

      <CardContent>
        <div className="animate-count-up text-[56px] font-bold leading-none tracking-tight tabular-nums font-mono text-[var(--color-text-primary)]">
          {/* Formatted override (e.g. ₹1.49 Cr) takes priority */}
          {formattedValue ? (
            <span>{formattedValue}</span>
          ) : isNumeric ? (
            <CountUp
              end={endValue}
              duration={1.2}
              separator=","
              useEasing
              easingFn={(t, b, c, d) => {
                // Ease-out cubic — matches original animation feel
                const k = t / d - 1;
                return c * (k * k * k + 1) + b;
              }}
            />
          ) : (
            <span>{value}</span>
          )}
        </div>

        {(subtitle || trendLabel) && (
          <div className="mt-1.5 flex items-center gap-2">
            {trendLabel && (
              <span
                className={cn(
                  "flex items-center gap-0.5 text-[12px] font-medium",
                  trendColor,
                )}
              >
                <TrendIcon className="h-3 w-3" />
                {trendLabel}
              </span>
            )}
            {subtitle && <span className="text-[12px] text-[var(--color-text-muted)]">{subtitle}</span>}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
