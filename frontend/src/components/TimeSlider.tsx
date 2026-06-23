"use client";

/**
 * TimeSlider — hour-by-hour playback control for filtering map clusters.
 *
 * - Play/Pause button advances hour every 400 ms
 * - Manual scrub via range input
 * - Reset clears the hour filter (null = show all hours)
 */

import { useState, useEffect, useCallback } from "react";
import { Play, Pause } from "lucide-react";

interface TimeSliderProps {
  /** Called with the selected hour (0–23), or null when reset to "all hours". */
  onHourChange: (hour: number | null) => void;
}

export function TimeSlider({ onHourChange }: TimeSliderProps) {
  const [hour, setHour] = useState(0);
  const [playing, setPlaying] = useState(false);

  // Auto-advance when playing
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setHour((h) => (h + 1) % 24);
    }, 400);
    return () => clearInterval(id);
  }, [playing]);

  // Notify parent when hour changes (separate effect avoids setState-during-render)
  useEffect(() => {
    if (playing) {
      onHourChange(hour);
    }
  }, [hour, playing, onHourChange]);

  const handleScrub = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const h = Number(e.target.value);
      setHour(h);
      onHourChange(h);
    },
    [onHourChange],
  );

  const handleReset = useCallback(() => {
    setPlaying(false);
    setHour(0);
    onHourChange(null);
  }, [onHourChange]);

  const amPm = hour < 12 ? "AM" : "PM";
  const display12 = hour % 12 === 0 ? 12 : hour % 12;

  return (
    <div className="flex items-center gap-3 border-t border-[var(--color-border-default)] bg-[var(--color-bg-base)] px-4 py-2">
      {/* Play / Pause */}
      <button
        onClick={() => setPlaying((p) => !p)}
        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[#7C3AED] text-white transition-colors hover:bg-[#9333EA]"
        aria-label={playing ? "Pause time playback" : "Play time playback"}
      >
        {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
      </button>

      {/* Scrub slider */}
      <input
        type="range"
        min={0}
        max={23}
        value={hour}
        onChange={handleScrub}
        className="flex-1 accent-[#7C3AED]"
        aria-label="Hour of day"
      />

      {/* Hour label */}
      <span className="w-16 shrink-0 text-right text-xs tabular-nums text-slate-400">
        {display12}:00 {amPm}
      </span>

      {/* Reset */}
      <button
        onClick={handleReset}
        className="shrink-0 text-[10px] text-slate-500 transition-colors hover:text-white"
        aria-label="Reset to all hours"
      >
        Reset
      </button>
    </div>
  );
}
