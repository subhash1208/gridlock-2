"use client";

/**
 * SatelliteToggle — Toggle between dark basemap and Esri satellite imagery.
 * Uses free Esri World Imagery tiles (no API key required).
 * Judges see their own city from space — high demo impact.
 */

import { useState, useCallback } from "react";
import { Satellite, Map as MapIcon } from "lucide-react";

// Free tile URLs (no API key)
export const TILE_STYLES = {
  dark: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
  light: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
  satellite: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
  // MapLibre-compatible satellite style
  satelliteStyle: {
    version: 8 as const,
    sources: {
      esri: {
        type: "raster" as const,
        tiles: [
          "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        ],
        tileSize: 256,
      },
    },
    layers: [
      {
        id: "esri-satellite",
        type: "raster" as const,
        source: "esri",
        minzoom: 0,
        maxzoom: 19,
      },
    ],
  },
} as const;

interface SatelliteToggleProps {
  onStyleChange: (style: string | object) => void;
}

export function SatelliteToggle({ onStyleChange }: SatelliteToggleProps) {
  const [isSatellite, setIsSatellite] = useState(false);

  const toggle = useCallback(() => {
    const next = !isSatellite;
    setIsSatellite(next);
    onStyleChange(next ? TILE_STYLES.satelliteStyle : TILE_STYLES.dark);
  }, [isSatellite, onStyleChange]);

  return (
    <button
      onClick={toggle}
      className="flex h-10 items-center gap-2 rounded-full bg-[var(--color-bg-surface)] border border-[var(--color-border-default)] pl-3 pr-4 text-sm font-medium text-[var(--color-text-primary)] shadow-md transition-all hover:bg-[var(--color-bg-raised)] hover:border-[var(--color-border-strong)]"
      title={isSatellite ? "Switch to terrain" : "Switch to satellite"}
    >
      {isSatellite ? (
        <>
          <MapIcon className="h-4 w-4 text-[#A78BFA]" />
          <span>Terrain</span>
        </>
      ) : (
        <>
          <Satellite className="h-4 w-4 text-[#A78BFA]" />
          <span>Satellite</span>
        </>
      )}
    </button>
  );
}
