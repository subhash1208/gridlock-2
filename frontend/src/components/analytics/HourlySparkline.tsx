"use client";

/**
 * HourlySparkline — Mini 24-hour bar chart showing violation distribution.
 * Renders inline within a cluster info card or zone detail panel.
 * No external chart library — pure CSS bars for minimal bundle size.
 */

interface HourlySparklineProps {
  /** Array of 24 values (index 0 = midnight, 23 = 11PM) */
  hourlyData: number[];
  /** Optional highlight color for peak hour */
  accentColor?: string;
  /** Height in pixels */
  height?: number;
}

export function HourlySparkline({
  hourlyData,
  accentColor = "#7C3AED",
  height = 32,
}: HourlySparklineProps) {
  if (!hourlyData || hourlyData.length !== 24) return null;

  const max = Math.max(...hourlyData, 1);
  const peakHour = hourlyData.indexOf(Math.max(...hourlyData));

  return (
    <div className="w-full">
      <div
        className="flex items-end gap-[1px] w-full"
        style={{ height: `${height}px` }}
      >
        {hourlyData.map((count, hour) => {
          const barHeight = (count / max) * 100;
          const isPeak = hour === peakHour;
          return (
            <div
              key={hour}
              className="flex-1 rounded-t-[1px] transition-all duration-300"
              style={{
                height: `${barHeight}%`,
                backgroundColor: isPeak ? accentColor : "rgba(148,163,184,0.3)",
                minHeight: count > 0 ? "2px" : "0px",
              }}
              title={`${hour}:00 — ${count} violations`}
            />
          );
        })}
      </div>
      <div className="flex justify-between mt-1">
        <span className="text-[8px] text-[#64748B]">0h</span>
        <span className="text-[8px] text-[#64748B]">12h</span>
        <span className="text-[8px] text-[#64748B]">23h</span>
      </div>
    </div>
  );
}
