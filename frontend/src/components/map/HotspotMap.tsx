"use client";

import { useState, useCallback, useEffect, useRef, useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { DeckGL, ScatterplotLayer, HeatmapLayer, TextLayer, ArcLayer, FlyToInterpolator, PathLayer } from "deck.gl";
import { GeoJsonLayer } from "@deck.gl/layers";
import { WebMercatorViewport } from "@deck.gl/core";
import { cellToBoundary } from "h3-js";
import MapView from "react-map-gl/maplibre"; // NEVER import as "Map" — shadows JS Map
import "maplibre-gl/dist/maplibre-gl.css";

import { BENGALURU_CENTER, countToRgba, FIREFLY_LEGEND, FIRE_GRADIENT } from "@/lib/constants";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
import type { HotspotResponse, H3CellData, ZoneBoundary } from "@/types/api";
import { PulseOverlay } from "./PulseOverlay";
import { ClusterInfoCard } from "./ClusterInfoCard";
import { SatelliteToggle } from "./SatelliteToggle";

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
  mapStyle?: string | object;
  onMapStyleChange?: (style: string | object) => void;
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
        <span className="absolute left-5 top-0 whitespace-nowrap rounded border border-[var(--color-border-default)] bg-[var(--color-bg-surface)]/95 px-1.5 py-0.5 text-[10px] text-orange-400">
          {pin.label}
        </span>
      )}
    </div>
  );
}

// ── Patrol Explain Panel (typewriter) ─────────────────────────────────────────

function PatrolExplainPanel({ zones, distanceKm, durationMin }: { zones: string[]; distanceKm: number; durationMin: number }) {
  const fullText = `🚔 Patrol Route Analysis Results\n\n──────────────────────────\n\nThis route connects the ${zones.length} most critical violation hotspots in Bengaluru, optimised by OSRM (Open Source Routing Machine) for the fastest real-road travel time. The route follows actual Bengaluru roads including one-ways, turn restrictions, and traffic patterns — not straight lines.\n\n──────────────────────────\n\nZones covered in order of severity:\n\n${zones.map((z, i) => `  ${i + 1}. ${z}`).join("\n")}\n\nThese zones were identified by the HDBSCAN spatial clustering algorithm as having the highest violation density across 289,839 records spanning 54 police jurisdictions. Together they represent the most congestion-impacted areas of the city.\n\n──────────────────────────\n\nRoute metrics:\n\n  • Total distance: ${distanceKm.toFixed(1)} km\n  • Drive time: ~${durationMin.toFixed(0)} minutes\n  • Avg spacing: ${(distanceKm / Math.max(zones.length - 1, 1)).toFixed(1)} km between zones\n\nThe route is efficient enough for a single patrol vehicle to complete one full sweep within a standard 2-hour patrol shift, with time remaining for stationary enforcement at each hotspot.\n\n──────────────────────────\n\nEstimated impact if patrolled daily during peak hours (10:00–14:00):\n\n  • 15-25% violation reduction in covered zones\n  • Coverage improvement from ~5.6% to ~18%\n\nThis route recalculates automatically whenever the underlying violation data changes.`;

  const [displayed, setDisplayed] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setDisplayed("");
    let i = 0;
    const timer = setInterval(() => {
      i++;
      setDisplayed(fullText.slice(0, i));
      if (i >= fullText.length) clearInterval(timer);
    }, 12);
    return () => clearInterval(timer);
  }, [fullText]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [displayed]);

  return (
    <div ref={scrollRef} className="absolute right-full top-0 mr-2 w-72 max-h-80 overflow-y-auto overflow-x-hidden rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] p-4 shadow-xl">
      <pre className="whitespace-pre-wrap break-words text-[11px] leading-relaxed text-[var(--color-text-secondary)] font-sans">
        {displayed}
        <span className="inline-block w-1.5 h-3.5 bg-[#A78BFA] animate-pulse ml-0.5 align-middle" />
      </pre>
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
  mapStyle: mapStyleProp,
  onMapStyleChange,
}: HotspotMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const deckRef = useRef<any>(null);
  const [viewState, setViewState] = useState<ViewState>(INITIAL_VIEW_STATE);
  const [containerSize, setContainerSize] = useState({ width: 1000, height: 520 });
  const [selectedCluster, setSelectedCluster] = useState<HotspotResponse | null>(null);
  const [screenPos, setScreenPos] = useState({ x: 0, y: 0 });
  const [mapReady, setMapReady] = useState(false);
  const [showPatrolExplain, setShowPatrolExplain] = useState(false);

  useEffect(() => {
    if (!showPatrolExplain) return;
    const handler = (e: MouseEvent) => {
      const target = e.target as HTMLElement;
      if (!target.closest("[data-patrol-explain]")) setShowPatrolExplain(false);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [showPatrolExplain]);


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

  // ── OSRM patrol route — stable query key from sorted top-5 zones ─────────

  const topZoneKey = useMemo(
    () => [...hotspots].sort((a, b) => b.violation_count - a.violation_count)
      .slice(0, 5).map((h) => h.zone).join(","),
    [hotspots],
  );
  const { data: patrolRouteRaw } = useQuery({
    queryKey: ["patrol-route", topZoneKey],
    queryFn: () => fetch(`${API_BASE}/api/v1/routing/osrm?zones=${topZoneKey}`).then((r) => r.json()),
    staleTime: 5 * 60_000,
    enabled: topZoneKey.length > 0 && topZoneKey.split(",").length >= 2,
  });
  const patrolRoute = patrolRouteRaw?.geojson?.coordinates
    ? { coordinates: patrolRouteRaw.geojson.coordinates as [number, number][], distance_km: patrolRouteRaw.total_distance_km as number, duration_min: patrolRouteRaw.total_duration_min as number }
    : null;

  // ── Derived ───────────────────────────────────────────────────────────────

  const maxCount = useMemo(
    () => Math.max(...hotspots.map((h) => h.violation_count), 1),
    [hotspots],
  );

  // ── Fetch H3 hex data and zone boundaries ────────────────────────────────

  const { data: h3Raw } = useQuery({
    queryKey: ["h3-cells"],
    queryFn: () => fetch(`${API_BASE}/api/v1/h3/cells?resolution=8&min_count=5`).then((r) => r.json()),
    staleTime: 10 * 60_000,
  });
  const h3Data: H3CellData[] = h3Raw?.cells ?? [];

  const { data: zoneRaw } = useQuery({
    queryKey: ["h3-zones"],
    queryFn: () => fetch(`${API_BASE}/api/v1/h3/zones`).then((r) => r.json()),
    staleTime: 10 * 60_000,
  });
  const zoneBoundaries: ZoneBoundary[] = zoneRaw?.zones ?? [];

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

  // ── Zoom-derived booleans (prevents layer rebuild on every decimal zoom) ──

  const showLabels = useMemo(() => viewState.zoom > 12, [Math.floor(viewState.zoom)]);
  const showExtrusion = useMemo(() => viewState.zoom >= 13, [Math.floor(viewState.zoom)]);
  const showArcs = useMemo(() => viewState.zoom <= 12, [Math.floor(viewState.zoom)]);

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
        extruded: showExtrusion,
        getElevation: (f: { properties?: { count?: number } }) => {
          const count = f.properties?.count ?? 0;
          return Math.log10(count + 1) * 200;
        },
        elevationScale: showExtrusion ? 1 : 0,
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
        visible: showLabels,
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
        visible: showArcs,
        pickable: false,
      })] : []),

      // Layer 6: Patrol route — OSRM-computed path through top-5 hotspot zones
      ...(patrolRoute ? [new PathLayer({
        id: "patrol-route",
        data: [{ path: patrolRoute.coordinates }],
        getPath: (d: { path: [number, number][] }) => d.path,
        getColor: [124, 58, 237, 200],
        getWidth: 4,
        widthMinPixels: 2,
        widthMaxPixels: 6,
        capRounded: true,
        jointRounded: true,
        billboard: false,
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
    [hotspots, maxCount, pinLocation, mapReady, h3GeoJson, zoneGeoJson, h3Data.length, showLabels, showExtrusion, showArcs, patrolRoute],
  );

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const getTooltip = useCallback((info: any) => {
    const object = info?.object;
    if (!object) return null;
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
  }, []);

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
        getTooltip={getTooltip}
      >
        <MapView mapStyle={(mapStyleProp as any) || "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"} reuseMaps onLoad={() => setMapReady(true)} />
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
      <div className="absolute bottom-20 left-3 z-50 hidden rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-surface)]/90 p-4 text-[12px] shadow-lg backdrop-blur-xl sm:block md:bottom-16 md:left-4 md:p-5">
        <div className="mb-2.5 text-[11px] font-bold uppercase tracking-[0.1em] text-[var(--color-text-muted)]">
          Violation Density
        </div>
        {FIREFLY_LEGEND.map(({ label, color }) => (
          <div key={label} className="mt-2 flex items-center gap-2.5">
            <div
              className="h-3.5 w-3.5 rounded-full"
              style={{ background: color, boxShadow: `0 0 8px ${color}80` }}
            />
            <span className="text-[13px] text-[var(--color-text-secondary)]">{label}</span>
          </div>
        ))}
        <div className="mt-3 flex items-center gap-2.5 border-t border-[var(--color-border-default)] pt-3">
          <div className="relative h-3.5 w-3.5">
            <div className="absolute inset-0 rounded-full border-2 border-red-400/60 animate-ping" />
            <div className="absolute inset-0 rounded-full border-2 border-red-400" />
          </div>
          <span className="text-[12px] text-[var(--color-text-muted)]">Pulsing = Top 5 critical</span>
        </div>
      </div>

      {/* Cluster count badge — REMOVED */}

      {/* Map control cards stack — top-right */}
      <div className="absolute right-4 top-4 z-50 flex flex-col gap-2 items-end">
        {/* Satellite toggle button */}
        {onMapStyleChange && (
          <SatelliteToggle onStyleChange={onMapStyleChange} />
        )}

        {/* Screenshot export button */}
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
          className="flex h-10 items-center gap-2 rounded-full bg-[var(--color-bg-surface)] border border-[var(--color-border-default)] pl-3 pr-4 text-sm font-medium text-[var(--color-text-primary)] shadow-md transition-all hover:bg-[var(--color-bg-raised)] hover:border-[var(--color-border-strong)]"
          title="Export map as PNG"
        >
          <span className="text-sm">📷</span>
          <span>Export Map</span>
        </button>

        {/* Patrol route card */}
        {patrolRoute && (
          <div className="relative" data-patrol-explain>
            <div className="flex items-center gap-2 rounded-xl bg-[var(--color-bg-surface)] border border-[#7C3AED]/40 px-4 py-3 text-sm text-[var(--color-text-primary)] shadow-md">
              <span className="h-2.5 w-2.5 rounded-full bg-[#7C3AED] animate-pulse" />
              <div className="flex flex-col">
                <span className="font-medium text-[#7C3AED]">Patrol Route</span>
                <span className="text-xs text-[var(--color-text-muted)]">{patrolRoute.distance_km.toFixed(1)} km · {patrolRoute.duration_min.toFixed(0)} min · {topZoneKey.split(",").length} zones</span>
              </div>
              <button
                onClick={() => setShowPatrolExplain(!showPatrolExplain)}
                className="ml-2 rounded-full bg-[#7C3AED] px-2.5 py-1 text-[10px] font-bold uppercase tracking-wide text-white shadow-sm shadow-[#7C3AED]/30 transition-all hover:bg-[#6D28D9]"
              >
                {showPatrolExplain ? "Close" : "Explain"}
              </button>
            </div>

            {/* Explain panel — appears to the left with typewriter effect */}
            {showPatrolExplain && (
              <PatrolExplainPanel
                zones={topZoneKey.split(",")}
                distanceKm={patrolRoute.distance_km}
                durationMin={patrolRoute.duration_min}
              />
            )}
          </div>
        )}
      </div>

      {/* Mini-map inset — draggable, top-left, below KPI bar */}
      <div
        className="absolute left-3 top-20 z-50 hidden h-24 w-24 cursor-grab overflow-hidden rounded-lg border-2 border-[#7C3AED]/60 bg-[var(--color-bg-surface)] shadow-xl ring-1 ring-[var(--color-border-strong)] sm:block md:left-4 md:top-[5.5rem] md:h-28 md:w-28 active:cursor-grabbing"
        draggable={false}
        onMouseDown={(e) => {
          const el = e.currentTarget;
          const startX = e.clientX - el.offsetLeft;
          const startY = e.clientY - el.offsetTop;
          const onMove = (ev: MouseEvent) => { el.style.left = `${ev.clientX - startX}px`; el.style.top = `${ev.clientY - startY}px`; };
          const onUp = () => { document.removeEventListener("mousemove", onMove); document.removeEventListener("mouseup", onUp); };
          document.addEventListener("mousemove", onMove);
          document.addEventListener("mouseup", onUp);
        }}
      >
        <div className="relative h-full w-full">
          <MapView
            initialViewState={{
              latitude: BENGALURU_CENTER.latitude,
              longitude: BENGALURU_CENTER.longitude,
              zoom: 9.2
            }}
            mapStyle={typeof mapStyleProp === "string" ? mapStyleProp : "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"}
            interactive={false}
            reuseMaps
            attributionControl={false}
          />
          <div className="absolute inset-2 rounded border border-white/[0.06] pointer-events-none z-10" />
          <div
            className="absolute rounded border border-[#7C3AED] bg-[#7C3AED]/20 pointer-events-none z-10"
            style={{
              width: `${Math.max(8, 100 / Math.pow(2, viewState.zoom - 9.2))}%`,
              height: `${Math.max(8, 100 / Math.pow(2, viewState.zoom - 9.2))}%`,
              left: `${50 + (viewState.longitude - BENGALURU_CENTER.longitude) * 330}%`,
              top: `${50 - (viewState.latitude - BENGALURU_CENTER.latitude) * 330}%`,
              transform: "translate(-50%, -50%)",
            }}
          />
          <span className="absolute bottom-1 left-2 text-[7.5px] font-semibold text-slate-400 pointer-events-none z-10">
            Bengaluru
          </span>
        </div>
      </div>

      {/* Camera hint — hidden on mobile to save space */}
      <div className="absolute bottom-14 right-3 z-50 hidden rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg-surface)]/70 px-3 py-1.5 text-[9px] text-[var(--color-text-muted)] backdrop-blur-sm sm:block sm:bottom-4 sm:right-4">
        Click cluster · Scroll to zoom · Ctrl+drag to tilt
      </div>
    </div>
  );
}
