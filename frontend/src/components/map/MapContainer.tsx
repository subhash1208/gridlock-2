"use client";

interface MapContainerProps {
  height?: string;
  className?: string;
  children: React.ReactNode;
}

/**
 * Thin wrapper that provides consistent height + loading skeleton for map panels.
 * The actual DeckGL + MapLibre map is inside HotspotMap (client-only, dynamic import).
 */
export function MapContainer({
  height = "500px",
  className = "",
  children,
}: MapContainerProps) {
  return (
    <div
      className={`relative w-full overflow-hidden rounded-xl border border-white/10 ${className}`}
      style={{ height }}
    >
      {children}
    </div>
  );
}

/** Loading placeholder shown while the map JS bundle is downloading. */
export function MapSkeleton({ height = "500px" }: { height?: string }) {
  return (
    <div
      className="relative w-full overflow-hidden bg-[var(--color-bg-base)]"
      style={{ height }}
    >
      <div className="absolute inset-0 flex flex-col items-center justify-center gap-4">
        {/* Pulsing map icon */}
        <div className="relative">
          <div className="h-12 w-12 animate-pulse rounded-full bg-[#7C3AED]/20" />
          <svg
            className="absolute inset-0 m-auto h-6 w-6 animate-spin text-[#7C3AED]"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
          >
            <circle cx="12" cy="12" r="10" strokeOpacity="0.25" />
            <path d="M12 2a10 10 0 0 1 10 10" strokeLinecap="round" />
          </svg>
        </div>
        <div className="text-center">
          <div className="text-[14px] font-semibold text-[var(--color-text-primary)]">Loading Map</div>
          <div className="mt-1 text-[12px] text-[var(--color-text-muted)]">Fetching hotspot data & map tiles...</div>
        </div>
      </div>

      {/* Subtle grid pattern background */}
      <div className="absolute inset-0 opacity-[0.03]" style={{
        backgroundImage: "linear-gradient(rgba(128,128,128,0.2) 1px, transparent 1px), linear-gradient(90deg, rgba(128,128,128,0.2) 1px, transparent 1px)",
        backgroundSize: "40px 40px",
      }} />
    </div>
  );
}
