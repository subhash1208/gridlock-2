"use client";

import { useState, useCallback, useEffect, useRef, useMemo } from "react";
import { DeckGL, ScatterplotLayer, HeatmapLayer, TextLayer, ArcLayer, FlyToInterpolator } from "deck.gl";
import { GeoJsonLayer } from "@deck.gl/layers";
import { WebMercatorViewport } from "@deck.gl/core";
import { cellToBoundary } from "h3-js";
import MapView from "react-map-gl/maplibre"; // NEVER import as "Map" — shadows JS Map
import "maplibre-gl/dist/maplibre-gl.css";

import { BENGALURU_CENTER, MAP_STYLES, countToRgba, FIREFLY_LEGEND, FIRE_GRADIENT } from "@/lib/constants";
import type { HotspotResponse, H3CellData, ZoneBoundary } from "@/types/api";
import { PulseOverlay } from "./PulseOverlay";
import { ClusterInfoCard } from "./ClusterInfoCard";

// ── Props ─────────────────────────────────────────────────────────────────────

export interface HotspotMapProps {
  hotspots: HotspotResponse[];
  /** When set, the map flies to this coordinate (FlyToInterpolator). */
  flyTarget?: { latitude: number; longitude: number } | null;
  /** Currently selected zone from sidebar filter. */
  selectedZone?: string;
  /** When set, an animated orange pin is shown at this location. */
  pinLocation?: { lat: number; lon: number; label: string } | null;
  /** Called when user clicks "Deploy Officer" in the cluster card. */
  onDeploy?: (zone: string) => void;
  /** Active hour from TimeSlider (0-23), null = show all hours. */
  activeHour?: number | null;
}

// ── View state ────────────────────────────────────────────────────────────────

export interface ViewState {
  latitude: number;
  longitude: number;
  zoom: number;
  pitch: number;
  bearing: number;
  width?: number;
  height?: number;
  transitionDuration?: number;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  transitionInterpolator?: any;
}

const INITIAL_VIEW_STATE: ViewState = {
  latitude: BENGALURU_CENTER.latitude,
  longitude: BENGALURU_CENTER.longitude,
  zoom: 11,
  pitch: 0,
  bearing: 0,
};

// ── Pin overlay component ─────────────────────────────────────────────────────

interface PinOverlayProps {
  pin: { lat: number; lon: number; label: string };
  viewState: ViewState;
  containerSize: { width: number; height: number };
}

function PinOverlay({ pin, viewState, containerSize }: PinOverlayProps) {
  const vp = new WebMercatorViewport({
    ...viewState,
    width: containerSize.width,
    height: containerSize.height,
  });
  const [x, y] = vp.project([pin.lon, pin.lat]);

  return (
    <div
      className="pointer-events-none absolute z-50"
      style={{ left: x, top: y, transform: "translate(-50%, -100%)" }}
    >
      <div className="ai-pin flex flex-col items-center">
        <div className="h-4 w-4 rounded-full border-2 border-white bg-orange-500 shadow-lg shadow-orange-500/50" />
        <div className="h-3 w-0.5 bg-orange-500/70" />
      </div>
      {pin.label && (
        <span className="absolute left-5 top-0 whitespace-nowrap rounded border border-white/10 bg-[#080C14]/95 px-1.5 py-0.5 text-[10px] text-orange-400">
          {pin.label}
        </span>
      )}
    </div>
  );
}

// ── Main component ────────────────────────────────────────────────────────────

/**
 * Firefly cartography hotspot map — warm glowing points on dark basemap.
 *
 * Layer stack (bottom → top):
 * 1. HeatmapLayer "heatmap-glow"      – ambient warm glow backdrop (low opacity)
 * 2. ScatterplotLayer "hotspot-fill"  – filled core circles, sqrt-scaled, YlOrRd palette
 * 3. ScatterplotLayer "ai-pin"        – bright orange pin when AI drops a marker
 *
 * Overlays (HTML, z-50):
 * - PulseOverlay  – CSS sonar rings on top-5 clusters
 * - PinOverlay    – CSS bounce-in pin at AI-selected location
 * - ClusterInfoCard – glassmorphism popup on click
 */
export default function HotspotMap({
  hotspots,
  flyTarget,
  selectedZone: _selectedZone,
  pinLocation,
  onDeploy,
  activeHour: _activeHour,
}: HotspotMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const deckRef = useRef<any>(null);
  const [viewState, setViewState] = useState<ViewState>(INITIAL_VIEW_STATE);
  const [containerSize, setContainerSize] = useState({ width: 1000, height: 520 });
  const [selectedCluster, setSelectedCluster] = useState<HotspotResponse | null>(null);
  const [screenPos, setScreenPos] = useState({ x: 0, y: 0 });
  const [mapReady, setMapReady] = useState(false);

  // ── Track container dimensions for viewport projection ───────────────────

  useEffect(() => {
    if (!containerRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setContainerSize({
          width: entry.contentRect.width,
          height: entry.contentRect.height,
        });
      }
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  // ── FlyTo when flyTarget changes ──────────────────────────────────────────

  useEffect(() => {
    if (!flyTarget) return;
    setViewState((vs) => ({
      ...vs,
      longitude: flyTarget.longitude,
      latitude: flyTarget.latitude,
      zoom: 14,
      pitch: 0,
      bearing: 0,
      transitionDuration: 2000,
      transitionInterpolator: new FlyToInterpolator({ speed: 1.5 }),
    }));
  }, [flyTarget]);

  // ── Derived ───────────────────────────────────────────────────────────────

  const maxCount = useMemo(
    () => Math.max(...hotspots.map((h) => h.violation_count), 1),
    [hotspots],
  );

  // ── Fetch H3 hex data for choropleth layer ────────────────────────────────

  const [h3Data, setH3Data] = useState<H3CellData[]>([]);
  const [zoneBoundaries, setZoneBoundaries] = useState<ZoneBoundary[]>([]);

  useEffect(() => {
    const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

    fetch(`${apiBase}/api/v1/h3/cells?resolution=8&min_count=5`)
      .then((r) => r.json())
      .then((data: { cells?: H3CellData[] }) => {
        if (data.cells) setH3Data(data.cells);
      })
      .catch(() => {
        // Silently degrade — H3 layer simply won't render without data
      });

    fetch(`${apiBase}/api/v1/h3/zones`)
      .then((r) => r.json())
      .then((data: { zones?: ZoneBoundary[] }) => {
        if (data.zones) setZoneBoundaries(data.zones);
      })
      .catch(() => {
        // Silently degrade — zone overlay simply won't render without data
      });
  }, []);

  // ── Convert H3 cells to GeoJSON ────────────────────────────────────────────

  const h3GeoJson = useMemo(() => {
    if (h3Data.length === 0) return { type: "FeatureCollection" as const, features: [] };
    const maxH3Count = Math.max(...h3Data.map((d) => d.count), 1);
    return {
      type: "FeatureCollection" as const,
      features: h3Data.map((cell) => {
        // cellToBoundary(index, true) → [[lng, lat], …] GeoJSON order
        const boundary = cellToBoundary(cell.h3_index, true);
        return {
          type: "Feature" as const,
          geometry: {
            type: "Polygon" as const,
            coordinates: [boundary],
          },
          properties: {
            h3_index: cell.h3_index,
            count: cell.count,
            severity: cell.severity,
            normalized: cell.count / maxH3Count,
          },
        };
      }),
    };
  }, [h3Data]);

  // ── Convert zone bounding boxes to GeoJSON rectangles ────────────────────

  const zoneGeoJson = useMemo(() => {
    if (zoneBoundaries.length === 0) return { type: "FeatureCollection" as const, features: [] };
    return {
      type: "FeatureCollection" as const,
      features: zoneBoundaries.map((z) => ({
        type: "Feature" as const,
        geometry: {
          type: "Polygon" as const,
          coordinates: [[
            [z.lon_min, z.lat_min],
            [z.lon_max, z.lat_min],
            [z.lon_max, z.lat_max],
            [z.lon_min, z.lat_max],
            [z.lon_min, z.lat_min],
          ]],
        },
        properties: {
          zone: z.zone,
          violation_count: z.violation_count,
        },
      })),
    };
  }, [zoneBoundaries]);

  // ── Layer stack (only render after map tiles are ready) ─────────────────

  const layers = useMemo(
    () => mapReady ? [
      // Layer 1 (bottom): Heatmap — ambient warm glow backdrop
      new HeatmapLayer<HotspotResponse>({
        id: "heatmap-glow",
        data: hotspots,
        getPosition: (d) => [d.lon, d.lat],
        getWeight: (d) => d.violation_count,
        radiusPixels: 60,
        intensity: 2.0,
        threshold: 0.08,
        colorRange: FIRE_GRADIENT.map(([r, g, b]) => [r, g, b]) as [number, number, number][],
        opacity: 0.35,
        pickable: false,
      }),

      // Layer 1.5: Zone boundaries — subtle rectangles showing station extents
      new GeoJsonLayer({
        id: "zone-boundaries",
        data: zoneGeoJson,
        stroked: true,
        filled: false,
        getLineColor: [255, 255, 255, 25],
        getLineWidth: 1,
        lineWidthMinPixels: 0.5,
        lineWidthMaxPixels: 1.5,
        pickable: false,
      }),

      // Layer 1.7: H3 hexagonal choropleth — YlOrRd gradient, extrudes on zoom >= 13
      new GeoJsonLayer({
        id: "h3-hexagons",
        data: h3GeoJson,
        stroked: true,
        filled: true,
        extruded: viewState.zoom >= 13,
        getElevation: (f: { properties?: { count?: number } }) => {
          const count = f.properties?.count ?? 0;
          return Math.log10(count + 1) * 200;
        },
        elevationScale: viewState.zoom >= 13 ? 1 : 0,
        getFillColor: (f: { properties?: { normalized?: number } }) => {
          const t = f.properties?.normalized ?? 0;
          // Low half: yellow → orange
          if (t < 0.5) {
            const s = t / 0.5;
            return [255, Math.round(220 - 80 * s), Math.round(50 - 30 * s), Math.round(40 + 60 * s)] as [number, number, number, number];
          }
          // High half: orange → deep red
          const s = (t - 0.5) / 0.5;
          return [Math.round(255 - 16 * s), Math.round(140 - 90 * s), Math.round(20 + 30 * s), Math.round(100 + 40 * s)] as [number, number, number, number];
        },
        getLineColor: [255, 200, 50, 30] as [number, number, number, number],
        getLineWidth: 1,
        lineWidthMinPixels: 0.5,
        pickable: true,
        autoHighlight: true,
        highlightColor: [255, 255, 255, 40] as [number, number, number, number],
        updateTriggers: { getFillColor: [h3Data.length] },
      }),

      // Layer 2: Filled circles (solid core, firefly warm colors)
      new ScatterplotLayer<HotspotResponse>({
        id: "hotspot-fill",
        data: hotspots,
        getPosition: (d) => [d.lon, d.lat],
        getRadius: (d) => Math.sqrt(d.violation_count) * 28,
        getFillColor: (d) => countToRgba(d.violation_count, maxCount),
        radiusMinPixels: 8,
        radiusMaxPixels: 60,
        radiusScale: 1,
        opacity: 0.65,
        pickable: true,
        autoHighlight: true,
        highlightColor: [255, 255, 255, 60],
        transitions: {
          getRadius: { type: "spring", stiffness: 0.01, damping: 0.15 },
          getFillColor: { duration: 300 },
        },
        onClick: (info) => {
          if (info.object) {
            setSelectedCluster(info.object);
            setScreenPos({ x: info.x, y: info.y });
          }
        },
        updateTriggers: { getFillColor: [maxCount] },
      }),

      // Layer 4: Zone name labels (visible at zoom >= 12)
      new TextLayer<HotspotResponse>({
        id: "zone-labels",
        data: hotspots.filter((h) => h.violation_count > 100),
        getPosition: (d) => [d.lon, d.lat],
        getText: (d) => d.zone,
        getSize: 12,
        getColor: [240, 246, 252, 180],
        getTextAnchor: "middle",
        getAlignmentBaseline: "top",
        getPixelOffset: [0, 20],
        fontFamily: "Inter, system-ui, sans-serif",
        fontWeight: 600,
        fontSettings: { sdf: true },
        outlineColor: [8, 12, 20, 200],
        outlineWidth: 2,
        pickable: false,
        visible: viewState.zoom >= 12,
        billboard: false,
      }),

      // Layer 5: ArcLayer — enforcement coverage arcs (top-7 clusters to Police HQ)
      ...(hotspots.length > 0 ? [new ArcLayer<HotspotResponse>({
        id: "enforcement-arcs",
        data: hotspots
          .slice()
          .sort((a, b) => b.violation_count - a.violation_count)
          .slice(0, 7),
        getSourcePosition: (d) => [d.lon, d.lat],
        getTargetPosition: () => [77.5946, 12.9716],
        getSourceColor: [255, 120, 30, 180],
        getTargetColor: [124, 58, 237, 140],
        getWidth: (d) => Math.sqrt(d.violation_count) / 10,
        widthMinPixels: 1,
        widthMaxPixels: 5,
        visible: viewState.zoom <= 12,
        pickable: false,
      })] : []),

      // Layer 3: AI pin marker
      ...(pinLocation
        ? [
            new ScatterplotLayer({
              id: "ai-pin",
              data: [pinLocation],
              getPosition: (d: { lat: number; lon: number }) => [d.lon, d.lat],
              getRadius: 400,
              getFillColor: [255, 120, 30, 240],
              getLineColor: [255, 255, 255, 200],
              stroked: true,
              lineWidthMinPixels: 2,
              radiusMinPixels: 12,
              radiusMaxPixels: 30,
              opacity: 1,
              pickable: false,
            }),
          ]
        : []),
    ] : [],
    [hotspots, maxCount, pinLocation, mapReady, h3GeoJson, zoneGeoJson, h3Data.length, viewState.zoom],
  );

  const onViewStateChange = useCallback(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    ({ viewState: vs }: any) => setViewState(vs as ViewState),
    [],
  );

  // ── Render ────────────────────────────────────────────────────────────────

  return (
    <div
      ref={containerRef}
      className="relative h-full w-full transition-opacity duration-300"
      style={{ opacity: mapReady ? 1 : 0 }}
    >
      <DeckGL
        ref={deckRef}
        viewState={viewState}
        onViewStateChange={onViewStateChange}
        controller={true}
        layers={layers}
        style={{ position: "absolute", inset: "0", zIndex: "0" }}
        onClick={(info) => {
          if (!info.object) setSelectedCluster(null);
        }}
        getTooltip={(info: any) => {
          const object = info?.object;
          if (!object) return null;

          // ScatterplotLayer — HotspotResponse cluster circle
          if (object.zone && object.violation_count !== undefined) {
            return {
              html: `<div style="background:#0F1320;border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:8px 12px;font-family:Inter,system-ui,sans-serif;font-size:11px;color:#F0F6FC;min-width:140px;">
                <div style="color:#9BACC8;font-size:9px;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;">${object.zone}</div>
                <div style="font-weight:600;font-size:13px;">${object.violation_count.toLocaleString("en-IN")} violations</div>
                <div style="color:#9BACC8;margin-top:3px;">Severity: ${(object.severity * 100).toFixed(0)}%</div>
              </div>`,
              style: { background: "transparent", border: "none", padding: "0" },
            };
          }

          // GeoJsonLayer — H3 hex feature
          if (object.properties?.h3_index) {
            return {
              html: `<div style="background:#0F1320;border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:8px 12px;font-family:Inter,system-ui,sans-serif;font-size:11px;color:#F0F6FC;">
                <div style="color:#9BACC8;font-size:9px;text-transform:uppercase;letter-spacing:0.08em;">H3 Cell</div>
                <div style="font-weight:600;font-size:13px;margin-top:2px;">${object.properties.count.toLocaleString("en-IN")} violations</div>
              </div>`,
              style: { background: "transparent", border: "none", padding: "0" },
            };
          }

          return null;
        }}
      >
        <MapView mapStyle={MAP_STYLES.dark} reuseMaps onLoad={() => setMapReady(true)} />
      </DeckGL>

      {/* CSS sonar pulse overlay for top-5 critical clusters */}
      <PulseOverlay
        clusters={hotspots}
        viewState={{ ...viewState, ...containerSize }}
      />

      {/* Animated pin from AI fly-to */}
      {pinLocation && (
        <PinOverlay
          pin={pinLocation}
          viewState={viewState}
          containerSize={containerSize}
        />
      )}

      {/* Click info card */}
      <ClusterInfoCard
        cluster={selectedCluster}
        screenPos={screenPos}
        onClose={() => setSelectedCluster(null)}
        onDeploy={(zone) => {
          setSelectedCluster(null);
          onDeploy?.(zone);
        }}
      />

      {/* Legend — visible sm+ (hidden on very small phones) */}
      <div className="absolute bottom-20 left-3 z-50 hidden rounded-xl border border-white/[0.08] bg-[#080C14]/90 p-4 text-[12px] shadow-lg backdrop-blur-xl sm:block md:bottom-16 md:left-4 md:p-5">
        <div className="mb-2.5 text-[11px] font-bold uppercase tracking-[0.1em] text-slate-300">
          Violation Density
        </div>
        {FIREFLY_LEGEND.map(({ label, color }) => (
          <div key={label} className="mt-2 flex items-center gap-2.5">
            <div
              className="h-3.5 w-3.5 rounded-full"
              style={{ background: color, boxShadow: `0 0 8px ${color}80` }}
            />
            <span className="text-[13px] text-slate-200">{label}</span>
          </div>
        ))}
        <div className="mt-3 flex items-center gap-2.5 border-t border-white/10 pt-3">
          <div className="h-3.5 w-3.5 rounded-full border-2 border-red-400/60" />
          <span className="text-[12px] text-slate-300">Pulsing = Top 5 critical</span>
        </div>
      </div>

      {/* Cluster count badge — REMOVED */}

      {/* Screenshot export button — very prominent */}
      <button
        onClick={() => {
          const canvas = deckRef.current?.deck?.canvas;
          if (canvas) {
            const link = document.createElement("a");
            link.download = `gridlock-map-${new Date().toISOString().slice(0, 10)}.png`;
            link.href = canvas.toDataURL("image/png");
            link.click();
          }
        }}
        className="absolute right-4 top-4 z-50 flex items-center gap-2.5 rounded-xl border-2 border-[#7C3AED]/50 bg-[#7C3AED]/20 px-5 py-3 text-[14px] font-semibold text-white shadow-lg shadow-[#7C3AED]/10 backdrop-blur-xl transition-all hover:border-[#7C3AED] hover:bg-[#7C3AED]/30 hover:shadow-xl hover:shadow-[#7C3AED]/20"
        title="Export map as PNG"
      >
        <span className="text-xl">📷</span>
        <span>Export Map</span>
      </button>

      {/* Mini-map inset — top-left, below KPI bar */}
      <div className="absolute left-3 top-20 z-50 hidden h-24 w-24 overflow-hidden rounded-lg border border-white/[0.10] bg-[#0F1320] shadow-lg sm:block md:left-4 md:top-[5.5rem] md:h-28 md:w-28">
        <div className="relative h-full w-full">
          <div className="absolute inset-2 rounded border border-white/[0.06]" />
          <div
            className="absolute rounded border border-[#7C3AED] bg-[#7C3AED]/20"
            style={{
              width: `${Math.max(10, 100 / Math.pow(2, viewState.zoom - 9))}%`,
              height: `${Math.max(10, 100 / Math.pow(2, viewState.zoom - 9))}%`,
              left: `${50 + (viewState.longitude - 77.5946) * 200}%`,
              top: `${50 - (viewState.latitude - 12.9716) * 200}%`,
              transform: "translate(-50%, -50%)",
            }}
          />
          <span className="absolute bottom-1 left-1 text-[7px] text-slate-500">Bengaluru</span>
        </div>
      </div>

      {/* Camera hint — hidden on mobile to save space */}
      <div className="absolute bottom-14 right-3 z-50 hidden rounded-lg border border-white/[0.06] bg-[#080C14]/70 px-3 py-1.5 text-[9px] text-slate-500 backdrop-blur-sm sm:block sm:bottom-4 sm:right-4">
        Click cluster · Scroll to zoom · Ctrl+drag to tilt
      </div>
    </div>
  );
}
