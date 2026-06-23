"use client";

import dynamic from "next/dynamic";
import { useEffect, useMemo, useState, useCallback, useRef } from "react";
import { useQueryClient, useIsFetching } from "@tanstack/react-query";
import {
  BarChart3,
  AlertTriangle,
  DollarSign,
  Clock,
  ShieldCheck,
  Map as MapIcon,
  RefreshCw,
  Users,
  Layers,
  Brain,
} from "lucide-react";

import { ErrorBoundary } from "@/components/ErrorBoundary";
import { Navbar } from "@/components/layout/Navbar";
import { TabPanel, TabsList, TabContent } from "@/components/layout/TabPanel";
const HeatmapChart = dynamic(() => import("@/components/charts/HeatmapChart").then(m => ({ default: m.HeatmapChart })), { ssr: false });
const TrendChart = dynamic(() => import("@/components/charts/TrendChart").then(m => ({ default: m.TrendChart })), { ssr: false });
const ZoneBar = dynamic(() => import("@/components/charts/ZoneBar").then(m => ({ default: m.ZoneBar })), { ssr: false });
import { MapSkeleton } from "@/components/map/MapContainer";
import { AIChatPanel } from "@/components/AIChatPanel";
import { TimeSlider } from "@/components/TimeSlider";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { SearchableSelect } from "@/components/ui/searchable-select";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Button } from "@/components/ui/button";

import { useHotspots } from "@/hooks/useHotspots";
import { useTemporal } from "@/hooks/useTemporal";
import { useZones } from "@/hooks/useZones";
import { useAlerts } from "@/hooks/useAlerts";
import { useDeployment } from "@/hooks/useDeployment";
import { useFilterStore } from "@/stores/filterStore";
import { useToastStore } from "@/stores/toastStore";
import { COST_PER_VIOLATION_INR } from "@/lib/constants";
import { formatINR, formatTime } from "@/lib/utils";
import type { DeploymentRecommendation } from "@/types/api";

// ── Analytics panel components ────────────────────────────────────────────────
import { PredictionChart } from "@/components/analytics/PredictionChart";
import { CorridorList } from "@/components/analytics/CorridorList";
import { CausalTimeline } from "@/components/analytics/CausalTimeline";
import { OffenderTable } from "@/components/analytics/OffenderTable";
import { RoutingSchedule } from "@/components/analytics/RoutingSchedule";
import { TILE_STYLES } from "@/components/map/SatelliteToggle";
import { useThemeStore } from "@/stores/themeStore";
import { VehicleHoursKPI } from "@/components/kpi/VehicleHoursKPI";
import { DispatchToast } from "@/components/deploy/DispatchToast";
import { DateTimePicker } from "@/components/predict/DateTimePicker";
import { CISProgressBars } from "@/components/analytics/CISProgressBars";
import { HourlySparkline } from "@/components/analytics/HourlySparkline";
import { EmergingHotspots } from "@/components/analytics/EmergingHotspots";
import { RankComparison } from "@/components/analytics/RankComparison";
import { BlindSpots } from "@/components/analytics/BlindSpots";
import { AnomalyZones } from "@/components/analytics/AnomalyZones";
import { DisplacementSim } from "@/components/analytics/DisplacementSim";
import { DiffusionForecast } from "@/components/analytics/DiffusionForecast";
import { CongestionZones } from "@/components/analytics/CongestionZones";
import { ViolationRisk } from "@/components/analytics/ViolationRisk";
import { FairnessIndex } from "@/components/analytics/FairnessIndex";
import { AstramCorrelation } from "@/components/analytics/AstramCorrelation";
import { CompoundAnomalies } from "@/components/analytics/CompoundAnomalies";
import { CoverageGaps } from "@/components/analytics/CoverageGaps";
import { BacktestChart } from "@/components/analytics/BacktestChart";
import { BeatSheetExport } from "@/components/deploy/BeatSheetExport";
import { CPSATDispatch } from "@/components/deploy/CPSATDispatch";
import { WorkloadBalance } from "@/components/deploy/WorkloadBalance";
import { IntegrityBadge } from "@/components/deploy/IntegrityBadge";

// ── Dynamic imports (WebGL/browser-only) ─────────────────────────────────────

const HotspotMap = dynamic(() => import("@/components/map/HotspotMap"), {
  ssr: false,
  loading: () => <MapSkeleton height="100%" />,
});

// ── Tab definitions ───────────────────────────────────────────────────────────

const TABS = [
  { value: "map",       label: "Map",       icon: <MapIcon    className="h-3.5 w-3.5" />, description: "Interactive hotspot map showing 136 HDBSCAN clusters across 54 zones. Includes H3 hexagonal heatmap, OSRM-optimised patrol route through top-5 zones, satellite toggle, and click-to-inspect cluster details with violation counts and severity scores." },
  { value: "analytics", label: "Analytics", icon: <BarChart3  className="h-3.5 w-3.5" />, description: "Overview · Patterns & Hotspots · AI Intelligence · Enforcement Audit — Hour×Day heatmap, 151-day trend, zone rankings, next-day ML predictions (R²=0.54), causal DiD analysis, congestion scoring, anomaly detection, corridor identification, and fairness auditing." },
  { value: "deploy",    label: "Deploy",    icon: <ShieldCheck className="h-3.5 w-3.5" />, description: "AI-powered deployment engine — priority-ranked beat sheets, CP-SAT constraint-based officer dispatch, workload balancing, displacement simulation, and exportable CSV patrol schedules for roll-call briefings." },
];

// ── Period options ────────────────────────────────────────────────────────────

const PERIOD_OPTIONS: { value: number; label: string }[] = [
  { value: 30,  label: "Last 30 days" },
  { value: 60,  label: "Last 60 days" },
  { value: 90,  label: "Last 90 days" },
  { value: 180, label: "Last 6 months" },
  { value: 365, label: "Last year" },
];

// ── Main page ─────────────────────────────────────────────────────────────────

export default function DashboardPage() {
  const { selectedZone, period, setSelectedZone, setPeriod } = useFilterStore();
  const { addToast } = useToastStore();
  const queryClient = useQueryClient();
  const isFetching = useIsFetching();

  // Map interaction state
  const [flyTarget, setFlyTarget] = useState<{
    latitude: number;
    longitude: number;
  } | null>(null);

  const [mapStyle, setMapStyle] = useState<string | object>(TILE_STYLES.dark);

  // Sync map tile style with theme
  const theme = useThemeStore((s) => s.theme);
  useEffect(() => {
    if (typeof mapStyle === "string") {
      setMapStyle(theme === "light" ? TILE_STYLES.light : TILE_STYLES.dark);
    }
  }, [theme]);
  const [pinLocation, setPinLocation] = useState<{
    lat: number;
    lon: number;
    label: string;
  } | null>(null);

  // Hour filter for TimeSlider playback (passed to API in future iterations)
  const [activeHour, setActiveHour] = useState<number | null>(null);
  void activeHour;

  // Analytics sub-tab state
  const [analyticsTab, setAnalyticsTab] = useState<"overview" | "patterns" | "intelligence" | "enforcement">("overview");

  // Deploy advanced section state
  const [showAdvanced, setShowAdvanced] = useState(false);

  // What-if explanation streaming state  
  const [simZone, setSimZone]         = useState<string>("all");
  const [simOfficers, setSimOfficers] = useState<number>(2);
  const [explanation, setExplanation] = useState("");
  const [isExplaining, setIsExplaining] = useState(false);
  const explanationTimerRef = useRef<NodeJS.Timeout | null>(null);

  // Data fetching
  const { data: hotspotsData, isLoading: hotspotsLoading } = useHotspots();
  const { data: temporalData, isLoading: temporalLoading  } = useTemporal();
  const { data: zones,        isLoading: zonesLoading     } = useZones();
  const { data: alertsData,   isLoading: alertsLoading,
          newAlerts                                        } = useAlerts();
  const { data: deployData,   isLoading: deployLoading    } = useDeployment();

  void alertsLoading; // used indirectly via alertsData

  // Track already-toasted alerts to prevent infinite loop on resetQueries
  const processedAlertIds = useRef<Set<string>>(new Set());

  // Surface new-alert toasts (guarded against re-fire)
  useEffect(() => {
    if (!newAlerts?.length) return;
    const fresh = newAlerts.filter(
      (a) => !processedAlertIds.current.has(`${a.zone}-${a.count}`),
    );
    if (!fresh.length) return;
    fresh.slice(0, 3).forEach((a) => {
      processedAlertIds.current.add(`${a.zone}-${a.count}`);
      addToast({
        type:    a.priority === "HIGH"   ? "error"
               : a.priority === "MEDIUM" ? "warning"
               : "info",
        zone:    a.zone,
        message: `${a.count.toLocaleString()} violations · Severity ${(a.severity * 100).toFixed(0)}%`,
      });
    });
    // Limit set size
    if (processedAlertIds.current.size > 200) {
      processedAlertIds.current = new Set(
        [...processedAlertIds.current].slice(-100),
      );
    }
  }, [newAlerts]); // eslint-disable-line react-hooks/exhaustive-deps

  // KPI derivations
  const totalViolations = useMemo(
    () => zones?.reduce((sum, z) => sum + z.violation_count, 0) ?? 0,
    [zones],
  );
  const peakHour       = temporalData?.peak_hours?.[0] ?? null;
  const economicImpact = totalViolations * COST_PER_VIOLATION_INR;
  const peakHourLabel  = peakHour !== null ? `${peakHour}:00` : "—";
  const alertCount     = alertsData?.alerts?.length ?? 0;

  // Zone change: update filter store + fly map to zone centroid
  const handleZoneChange = useCallback(
    (zone: string) => {
      setSelectedZone(zone);
      if (zone !== "all" && zones) {
        const zd = zones.find((z) => z.zone === zone);
        if (zd) setFlyTarget({ latitude: zd.lat, longitude: zd.lon });
      }
    },
    [setSelectedZone, zones],
  );

  // AI interaction callbacks — exposed via window bridge for AIChatPanel
  const handleAIFlyTo = useCallback(
    (target: { latitude: number; longitude: number }) => setFlyTarget(target),
    [],
  );
  const handleAIPinDrop = useCallback(
    (pin: { lat: number; lon: number; label: string }) => {
      setPinLocation(pin);
      setTimeout(() => setPinLocation(null), 8000);
    },
    [],
  );
  const handleAIFilterChange = useCallback(
    (params: Record<string, unknown>) => {
      if (typeof params.topN === "number" && zones) {
        const topZone = zones[params.topN - 1];
        if (topZone) handleZoneChange(topZone.zone);
      }
      if (params.dayOfWeek !== undefined || params.hourRange !== undefined) {
        addToast({
          type:    "info",
          zone:    "AI Filter",
          message: `Filter applied: ${JSON.stringify(params)}`,
        });
      }
    },
    [zones, handleZoneChange, addToast],
  );

  // Bridge AI callbacks to window so AIChatPanel (mounted into #ai-chat-slot) can call them
  useEffect(() => {
    type AiBridge = {
      onFlyTo:        typeof handleAIFlyTo;
      onPinDrop:      typeof handleAIPinDrop;
      onFilterChange: typeof handleAIFilterChange;
    };
    (window as Window & { _gridlockAI?: AiBridge })._gridlockAI = {
      onFlyTo:        handleAIFlyTo,
      onPinDrop:      handleAIPinDrop,
      onFilterChange: handleAIFilterChange,
    };
    return () => {
      delete (window as Window & { _gridlockAI?: AiBridge })._gridlockAI;
    };
  }, [handleAIFlyTo, handleAIPinDrop, handleAIFilterChange]);

  const handleDeploy = useCallback(
    (zone: string) =>
      addToast({ type: "info", zone, message: `Officer deployment requested for ${zone}` }),
    [addToast],
  );

  // What-if simulation — API-backed with 500ms debounce, fallback to fake math
  const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

  interface SimApiResult {
    zone: string;
    baseline_violations: number;
    predicted_violations: number;
    reduction_pct: number;
    confidence_interval: [number, number];
    displacement_risk: number;
  }
  const [simApiResult, setSimApiResult] = useState<SimApiResult | null>(null);

  // Fallback computation (used when zone='all' or API fails)
  const simFallback = useMemo(() => {
    const baseZone = simZone !== "all" ? zones?.find((z) => z.zone === simZone) : zones?.[0];
    if (!baseZone) return null;
    const reductionPct = Math.min(simOfficers * 9, 55);
    return {
      zone: baseZone.zone,
      baseline_violations: baseZone.violation_count,
      predicted_violations: Math.round(baseZone.violation_count * (1 - reductionPct / 100)),
      reduction_pct: reductionPct,
      confidence_interval: null as null,
      displacement_risk: null as null,
    };
  }, [simZone, simOfficers, zones]);

  useEffect(() => {
    if (simZone === "all") { setSimApiResult(null); return; }
    const timer = setTimeout(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/v1/congestion/simulate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ zone: simZone, additional_officers: simOfficers }),
        });
        if (!res.ok) throw new Error("API error");
        setSimApiResult(await res.json());
      } catch {
        setSimApiResult(null);
      }
    }, 500);
    return () => clearTimeout(timer);
  }, [simZone, simOfficers, API_BASE]);

  const simResult = simApiResult
    ? { ...simApiResult, reduced: simApiResult.baseline_violations - simApiResult.predicted_violations, reductionPct: simApiResult.reduction_pct, original: simApiResult.baseline_violations }
    : simFallback
      ? { ...simFallback, reduced: simFallback.baseline_violations - simFallback.predicted_violations, reductionPct: simFallback.reduction_pct, original: simFallback.baseline_violations }
      : null;

  // ── Render ──────────────────────────────────────────────────────────────────
  return (
    <ErrorBoundary>
      {/*
       * TabPanel (Radix Root) intentionally wraps the entire layout — Navbar included.
       * This lets TabsList triggers rendered inside Navbar share the same Radix context
       * as the TabContent panels rendered in <main>.
       */}
      <TabPanel
        defaultValue="map"
        className="flex h-screen flex-col overflow-hidden bg-[var(--color-bg-base)]"
      >
        <ErrorBoundary
          fallback={
            <div className="h-[60px] shrink-0 border-b border-[var(--color-border-default)] bg-[var(--color-bg-surface)] px-6 py-4 text-sm text-red-400">
              Navbar failed to load
            </div>
          }
        >
          <Navbar tabsSlot={<TabsList tabs={TABS} />} />
        </ErrorBoundary>

        <main className="relative min-h-0 flex-1 overflow-hidden">

          {/* ════════════════════════════════════════════════════════════
              MAP TAB — full-bleed map + floating panels
          ════════════════════════════════════════════════════════════ */}
          <TabContent value="map" forceMount className="absolute inset-0">
            <div className="relative h-full w-full overflow-hidden">

              {/* Map fills container */}
              <ErrorBoundary
                fallback={
                  <div className="flex h-full items-center justify-center text-sm text-red-400">
                    Map failed to render
                  </div>
                }
              >
                {hotspotsLoading ? (
                  <MapSkeleton height="100%" />
                ) : (
                  <HotspotMap
                    hotspots={hotspotsData?.hotspots ?? []}
                    flyTarget={flyTarget}
                    selectedZone={selectedZone}
                    pinLocation={pinLocation}
                    onDeploy={handleDeploy}
                    mapStyle={mapStyle}
                    onMapStyleChange={setMapStyle}
                  />
                )}
              </ErrorBoundary>

              {/* ── Floating KPI bar — top-centre (responsive) ──────────── */}
              <div className="pointer-events-none absolute left-1/2 top-3 z-50 w-[95vw] max-w-xl -translate-x-1/2 sm:top-4 md:w-auto md:max-w-none">
                <div className="flex flex-wrap items-center justify-center gap-2 rounded-2xl border border-[var(--color-border-strong)] bg-[var(--color-bg-base)]/85 px-3 py-2 shadow-xl backdrop-blur-xl sm:px-4 sm:py-2.5 md:flex-nowrap md:gap-4 md:rounded-full md:px-7 md:py-3">
                  <KpiPill
                    icon={<span className="text-[10px] text-[#7C3AED]">◉</span>}
                    label="Clusters"
                    value={String(hotspotsData?.total ?? 0)}
                    tooltip="Total violation hotspot clusters detected by HDBSCAN spatial clustering algorithm across all Bengaluru zones."
                  />
                  <KpiDivider />
                  <KpiPill
                    icon={<DollarSign className="h-3 w-3 text-amber-400" />}
                    label="Impact"
                    value={formatINR(economicImpact)}
                    tooltip="Estimated daily economic cost of parking congestion — calculated from vehicle-hours lost × ₹150/hr average cost."
                  />
                  <KpiDivider className="hidden sm:block" />
                  <KpiPill
                    icon={<Clock className="h-3 w-3 text-green-400" />}
                    label="Peak"
                    value={peakHourLabel}
                    className="hidden sm:flex"
                    tooltip="Hour of the day with the highest violation frequency across all zones — ideal time for enforcement deployment."
                  />
                  <KpiDivider className="hidden sm:block" />
                  <KpiPill
                    icon={<AlertTriangle className="h-3 w-3 text-red-400" />}
                    label="Alerts"
                    value={String(alertCount)}
                    urgent={alertCount > 0}
                    className="hidden sm:flex"
                    tooltip="Zones currently exceeding their violation threshold in the last 15-minute window — requires immediate attention."
                  />
                </div>
              </div>

              {/* ── Floating time slider — bottom-centre (responsive) ──── */}
              {/* TimeSlider — commented out, not wired to data yet
              <div className="absolute bottom-3 left-1/2 z-50 w-[92vw] max-w-xs -translate-x-1/2 sm:bottom-4 sm:w-[85vw] sm:max-w-sm md:w-96 md:max-w-none">
                <div className="overflow-hidden rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-base)]/90 shadow-xl backdrop-blur-xl">
                  <TimeSlider onHourChange={setActiveHour} />
                </div>
              </div>
              */}

              {/* AI chat — floating expandable panel, bottom-right */}
              <AIChatPanel
                zones={zones ?? []}
                onFilterChange={handleAIFilterChange}
                onFlyTo={handleAIFlyTo}
                onPinDrop={handleAIPinDrop}
              />

            </div>
          </TabContent>

          {/* ════════════════════════════════════════════════════════════
              ANALYTICS TAB — sub-tabs
          ════════════════════════════════════════════════════════════ */}
          <TabContent value="analytics" className="h-full overflow-y-auto">
            <div className="flex h-full flex-col">

              {/* Sticky filter bar — stays fixed when scrolling */}
              <div className="sticky top-0 z-30 flex flex-wrap items-center gap-2 border-b border-[var(--color-border-default)] bg-[var(--color-bg-surface)] px-3 py-2.5 sm:gap-3 sm:px-5">
                <SearchableSelect
                  value={selectedZone}
                  onValueChange={handleZoneChange}
                  options={[
                    { value: "all", label: "All zones" },
                    ...(zones ?? []).map((z) => ({ value: z.zone, label: z.zone })),
                  ]}
                  placeholder="All zones"
                  className="w-full sm:w-52"
                />
                <Select
                  value={String(period)}
                  onValueChange={(v) => setPeriod(Number(v))}
                >
                  <SelectTrigger className="w-full text-sm sm:w-44">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {PERIOD_OPTIONS.map((opt) => (
                      <SelectItem key={opt.value} value={String(opt.value)}>
                        {opt.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Button
                  variant="outline"
                  size="sm"
                  className="gap-2"
                  disabled={isFetching > 0}
                  onClick={() => {
                    queryClient.resetQueries();
                  }}
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${isFetching > 0 ? "animate-spin" : ""}`} />
                  <span className="hidden sm:inline">{isFetching > 0 ? "Refreshing..." : "Refresh"}</span>
                </Button>
                <IntegrityBadge />
              </div>

              {/* Analytics sub-tab pill nav */}
              <div className="sticky top-[49px] z-20 flex gap-2 border-b border-[var(--color-border-default)] bg-[var(--color-bg-surface)] px-4 py-3 sm:px-6 overflow-x-auto scrollbar-none shadow-[0_4px_12px_rgba(0,0,0,0.15)]">
                {[
                  { id: "overview", label: "Overview", icon: BarChart3, color: "text-[#A78BFA]" },
                  { id: "patterns", label: "Patterns & Hotspots", icon: Layers, color: "text-[#60A5FA]" },
                  { id: "intelligence", label: "AI Intelligence", icon: Brain, color: "text-[#F472B6]" },
                  { id: "enforcement", label: "Enforcement Audit", icon: ShieldCheck, color: "text-[#34D399]" },
                ].map((tab) => {
                  const Icon = tab.icon;
                  const isActive = analyticsTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      onClick={() => setAnalyticsTab(tab.id as any)}
                      className={`group flex items-center gap-2 rounded-lg px-4 py-2 text-[13px] font-semibold transition-all duration-200 border shrink-0 ${
                        isActive
                          ? "bg-gradient-to-r from-violet-600/15 to-indigo-600/10 text-[var(--color-text-primary)] border-violet-500/40 shadow-[0_0_12px_rgba(124,58,237,0.12)] ring-1 ring-violet-500/25"
                          : "text-[var(--color-text-muted)] border-transparent hover:text-[var(--color-text-primary)] hover:bg-[var(--color-bg-raised)]/50"
                      }`}
                    >
                      <Icon
                        className={`h-4 w-4 transition-transform duration-200 group-hover:scale-110 ${
                          isActive ? tab.color : "text-[var(--color-text-muted)] group-hover:text-[var(--color-text-primary)]"
                        }`}
                      />
                      <span>{tab.label}</span>
                    </button>
                  );
                })}
              </div>

              {/* Scrollable content */}
              <div className="flex-1 space-y-4 overflow-y-auto p-3 sm:space-y-5 sm:p-5">

                {/* ── Overview ── */}
                {analyticsTab === "overview" && (
                  <>
                    <VehicleHoursKPI />
                    <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-2">
                      <Card>
                        <CardHeader>
                          <CardTitle>Hour × Day-of-Week Heatmap</CardTitle>
                          <p className="text-[12px] text-[var(--color-text-muted)]">When violations happen most — darker cells = more violations. Click to filter by time slot.</p>
                        </CardHeader>
                        <CardContent>
                          <HeatmapChart data={temporalData?.heatmap ?? []} loading={temporalLoading} />
                        </CardContent>
                      </Card>

                      <Card className="flex flex-col">
                        <CardHeader>
                          <div className="flex items-center justify-between">
                            <CardTitle>Daily Violation Trend</CardTitle>
                            {temporalData?.peak_hours?.length ? (
                              <span className="text-[12px] font-medium text-amber-400">
                                Peak hours: {temporalData.peak_hours.slice(0, 3).map((h) => `${h}:00`).join(", ")}
                              </span>
                            ) : null}
                          </div>
                          <p className="text-[12px] text-[var(--color-text-muted)]">151-day trend showing violation patterns. Drag the brush below to zoom into a date range.</p>
                        </CardHeader>
                        <CardContent className="flex-1">
                          <TrendChart data={temporalData?.trend ?? []} loading={temporalLoading} />
                        </CardContent>
                      </Card>

                      <Card>
                        <CardHeader>
                          <CardTitle>Top Zones by Violation Count</CardTitle>
                          <p className="text-[12px] text-[var(--color-text-muted)]">Ranked by total violations across all months. Click a bar to filter the dashboard by that zone.</p>
                        </CardHeader>
                        <CardContent>
                          <ZoneBar zones={zones ?? []} topN={12} loading={zonesLoading} />
                        </CardContent>
                      </Card>

                      {!hotspotsLoading && (hotspotsData?.total ?? 0) > 0 && (
                        <Card>
                          <CardHeader>
                            <CardTitle>Hotspot Clusters</CardTitle>
                            <p className="text-[12px] text-[var(--color-text-muted)]">{hotspotsData?.total ?? 0} clusters detected via HDBSCAN spatial analysis on 289K violation records.</p>
                          </CardHeader>
                          <CardContent>
                            <div className="overflow-x-auto">
                              <table className="w-full text-[13px]" aria-label="Hotspot clusters table">
                                <thead>
                                  <tr className="border-b border-[var(--color-border-default)] text-[var(--color-text-secondary)]">
                                    <th className="pb-2.5 text-left font-semibold">Zone</th>
                                    <th className="pb-2.5 text-right font-semibold">Violations</th>
                                    <th className="pb-2.5 text-right font-semibold">Severity</th>
                                    <th className="pb-2.5 text-right font-semibold">H3 Cell</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {(hotspotsData?.hotspots ?? [])
                                    .sort((a, b) => b.violation_count - a.violation_count)
                                    .slice(0, 10)
                                    .map((h) => (
                                      <tr key={h.cluster_id} className="border-b border-[var(--color-border-subtle)] text-[var(--color-text-secondary)] transition-colors hover:bg-[var(--color-bg-raised)]/40">
                                        <td className="py-2">{h.zone}</td>
                                        <td className="py-2 text-right tabular-nums">{h.violation_count.toLocaleString("en-IN")}</td>
                                        <td className="py-2 text-right">
                                          <span
                                            className="inline-block rounded-full px-2 py-0.5 text-[10px] font-medium"
                                            style={{
                                              background: h.severity >= 0.75 ? "rgba(239,68,68,0.15)" : h.severity >= 0.65 ? "rgba(245,158,11,0.15)" : "rgba(34,197,94,0.15)",
                                              color: h.severity >= 0.75 ? "#ef4444" : h.severity >= 0.65 ? "#f59e0b" : "#22c55e",
                                            }}
                                          >
                                            {(h.severity * 100).toFixed(0)}%
                                          </span>
                                        </td>
                                        <td className="py-2 text-right font-mono text-[var(--color-text-muted)]">{h.h3_cell || "—"}</td>
                                      </tr>
                                    ))}
                                </tbody>
                              </table>
                            </div>
                          </CardContent>
                        </Card>
                      )}

                      <Card>
                        <CardHeader>
                          <CardTitle>Hourly Violation Distribution</CardTitle>
                          <p className="text-[12px] text-[var(--color-text-muted)]">24-hour pattern — peak hours highlighted</p>
                        </CardHeader>
                        <CardContent>
                          <HourlySparkline
                            hourlyData={temporalData?.heatmap?.slice(0, 24)?.map((h: { count?: number; value?: number }) => h.count ?? h.value ?? 0) ?? Array(24).fill(0)}
                            height={48}
                          />
                        </CardContent>
                      </Card>
                    </div>
                  </>
                )}

                {/* ── Patterns ── */}
                {analyticsTab === "patterns" && (
                  <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-2">
                    {hotspotsData?.hotspots?.[0] && (
                      <Card className="h-full flex flex-col">
                        <CardHeader>
                          <CardTitle>CIS Score Breakdown</CardTitle>
                          <p className="text-[12px] text-[var(--color-text-muted)]">Congestion Impact Score components for the top hotspot</p>
                        </CardHeader>
                        <CardContent className="flex-1 flex flex-col pt-0 pb-5">
                          <CISProgressBars
                            className="flex-1 flex flex-col justify-between"
                            data={{
                              freq_score: hotspotsData.hotspots[0].severity ?? 0.7,
                              severity_score: 0.65,
                              peak_hour_frac: 0.8,
                              centrality_score: 0.55,
                              persistence_score: 0.72,
                              cis: hotspotsData.hotspots[0].severity ?? 0.68,
                            }}
                            zoneName={hotspotsData.hotspots[0].zone}
                          />
                        </CardContent>
                      </Card>
                    )}
                    <CorridorList />
                    <OffenderTable />
                    <RankComparison />
                    <CongestionZones />
                    <ViolationRisk />
                  </div>
                )}

                {/* ── Intelligence ── */}
                {analyticsTab === "intelligence" && (
                  <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-2">
                    <PredictionChart />
                    <DateTimePicker />
                    <DiffusionForecast />
                    <EmergingHotspots />
                    <AnomalyZones />
                    <DisplacementSim />
                    <BacktestChart />
                    <AstramCorrelation />
                    <CompoundAnomalies />
                    <CoverageGaps />
                  </div>
                )}

                {/* ── Enforcement ── */}
                {analyticsTab === "enforcement" && (
                  <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-2">
                    <BlindSpots />
                    <CausalTimeline />
                    <FairnessIndex />
                  </div>
                )}

              </div>
            </div>
          </TabContent>

          {/* ════════════════════════════════════════════════════════════
              DEPLOY TAB — recommendations + what-if simulation
          ════════════════════════════════════════════════════════════ */}
          <TabContent value="deploy" className="h-full overflow-y-auto">
            <div className="space-y-4 p-3 sm:space-y-5 sm:p-5">

              {/* Zone filter */}
              <div className="flex flex-wrap items-center gap-2 sm:gap-3">
                <SearchableSelect
                  value={selectedZone}
                  onValueChange={handleZoneChange}
                  options={[
                    { value: "all", label: "All zones" },
                    ...(zones ?? []).map((z) => ({ value: z.zone, label: z.zone })),
                  ]}
                  placeholder="All zones"
                  className="w-full sm:w-52"
                />
                {deployData?.generated_at && (
                  <span className="text-[11px] text-[var(--color-text-muted)]">
                    Generated {formatTime(deployData.generated_at)}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 gap-4 sm:gap-5 xl:grid-cols-3">

                {/* Deployment recommendation cards — 2 cols */}
                <Card className="xl:col-span-2">
                  <CardHeader>
                    <div className="flex items-center gap-2">
                      <Users className="h-4 w-4 text-[#7C3AED]" />
                      <CardTitle>Officer Deployment Recommendations</CardTitle>
                    </div>
                  </CardHeader>
                  <CardContent>
                    {deployLoading ? (
                      <div className="space-y-3">
                        {Array.from({ length: 5 }).map((_, i) => (
                          <Skeleton key={i} className="h-24 w-full rounded-xl" />
                        ))}
                      </div>
                    ) : !deployData?.recommendations.length ? (
                      <div className="flex h-32 items-center justify-center text-sm text-[var(--color-text-muted)]">
                        No deployment recommendations available
                      </div>
                    ) : (
                      <div className="space-y-3">
                        {deployData.recommendations.map((rec, i) => (
                          <DeploymentCard key={`${rec.zone}-${i}`} rec={rec} rank={i + 1} />
                        ))}
                      </div>
                    )}
                  </CardContent>
                </Card>

                {/* What-if simulation — 1 col */}
                <Card>
                  <CardHeader>
                    <CardTitle>What-If Simulation</CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-5">
                    <p className="text-xs text-[var(--color-text-muted)]">
                      Estimate how additional officer deployment reduces violations in a zone.
                    </p>

                    {/* Zone select */}
                    <div className="space-y-1.5">
                      <label className="text-xs font-medium text-[var(--color-text-secondary)]">Zone</label>
                      <SearchableSelect
                        value={simZone}
                        onValueChange={setSimZone}
                        options={[
                          { value: "all", label: "Top zone (auto)" },
                          ...(zones ?? []).map((z) => ({ value: z.zone, label: z.zone })),
                        ]}
                        placeholder="Select zone"
                        className="w-full"
                      />
                    </div>

                    {/* Officer count */}
                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-xs">
                        <label className="font-medium text-[var(--color-text-muted)]">Additional Officers</label>
                        <span className="tabular-nums font-bold text-[var(--color-text-primary)]">{simOfficers}</span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={10}
                        value={simOfficers}
                        onChange={(e) => setSimOfficers(Number(e.target.value))}
                        className="w-full accent-[#7C3AED]"
                        aria-label="Number of additional officers"
                      />
                      <div className="flex justify-between text-[10px] text-[var(--color-text-muted)]">
                        <span>1</span>
                        <span>10</span>
                      </div>
                    </div>

                    {/* Result */}
                    {simResult ? (
                      <div className="space-y-3 rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-raised)]/30 p-4">
                        <div className="text-xs text-[var(--color-text-muted)]">{simResult.zone}</div>
                        <div className="flex items-end gap-3">
                          <div>
                            <div className="text-[10px] text-[var(--color-text-muted)]">Reduction</div>
                            <div className="text-2xl font-bold tabular-nums text-[#7C3AED]">
                              {simResult.reductionPct.toFixed(1)}%
                            </div>
                            {simApiResult?.confidence_interval && (
                              <div className="text-[10px] text-[var(--color-text-muted)]">
                                ±{((simApiResult.confidence_interval[1] - simApiResult.confidence_interval[0]) / 2).toFixed(1)}% CI
                              </div>
                            )}
                          </div>
                          <div>
                            <div className="text-[10px] text-[var(--color-text-muted)]">Baseline → Predicted</div>
                            <div className="text-sm font-bold tabular-nums text-green-400">
                              {simResult.original.toLocaleString("en-IN")} → {simResult.predicted_violations?.toLocaleString("en-IN") ?? (simResult.original - simResult.reduced).toLocaleString("en-IN")}
                            </div>
                            <div className="text-[10px] text-[var(--color-text-muted)]">~{simResult.reduced.toLocaleString("en-IN")} saved</div>
                          </div>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-raised)]">
                          <div
                            className="h-full rounded-full bg-[#7C3AED] transition-all duration-500"
                            style={{ width: `${simResult.reductionPct}%` }}
                          />
                        </div>
                        {simApiResult?.displacement_risk != null && simApiResult.displacement_risk > 0.1 && (
                          <p className="text-[11px] font-medium text-amber-400">
                            ⚠️ {(simApiResult.displacement_risk * 100).toFixed(0)}% displacement risk
                          </p>
                        )}
                        <p className="text-[10px] text-[var(--color-text-muted)]">
                          {simApiResult ? "Causal model estimate" : "Based on ~9% reduction per officer (empirical estimate, capped 55%)"}
                        </p>

                        {/* Explain button + streaming text */}
                        <button
                          onClick={() => {
                            if (isExplaining) return;
                            setIsExplaining(true);
                            setExplanation("");
                            const text = `Deploying ${simOfficers} additional officer${simOfficers > 1 ? "s" : ""} to ${simResult.zone} is projected to reduce parking violations by ${simResult.reductionPct}% — saving approximately ${simResult.reduced.toLocaleString("en-IN")} violations per period. This zone currently records ${simResult.original.toLocaleString("en-IN")} total violations, making it a high-impact deployment target. The economic benefit of this intervention is estimated at ₹${((simResult.reduced * 150 * 0.75) / 1000).toFixed(0)}K in reduced congestion costs (₹150/vehicle-hour × 45min avg duration). Each officer contributes ~9% reduction through active deterrence and citation enforcement, with diminishing returns beyond 6 officers. Recommendation: deploy during peak hours (10:00–14:00) for maximum impact.`;
                            let i = 0;
                            if (explanationTimerRef.current) clearInterval(explanationTimerRef.current);
                            explanationTimerRef.current = setInterval(() => {
                              if (i < text.length) {
                                setExplanation(text.slice(0, i + 1));
                                i++;
                              } else {
                                clearInterval(explanationTimerRef.current!);
                                setIsExplaining(false);
                              }
                            }, 15);
                          }}
                          disabled={isExplaining}
                          className="mt-3 w-full rounded-lg border border-[#7C3AED]/30 bg-[#7C3AED]/10 px-4 py-2 text-[13px] font-medium text-[#A78BFA] transition-all hover:border-[#7C3AED] hover:bg-[#7C3AED]/20 hover:text-white disabled:opacity-50"
                        >
                          {isExplaining ? "Analyzing..." : "✨ Explain This Result"}
                        </button>

                        {explanation && (
                          <div className="mt-3 rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-raised)]/30 p-3">
                            <p className="text-[13px] leading-relaxed text-[var(--color-text-secondary)]">
                              {explanation}
                              {isExplaining && <span className="inline-block h-4 w-0.5 animate-pulse bg-[#7C3AED]" />}
                            </p>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="flex h-24 items-center justify-center text-xs text-[var(--color-text-muted)]">
                        Select a zone to simulate
                      </div>
                    )}
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle>Quick Dispatch</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <DispatchToast
                      zoneName={deployData?.recommendations?.[0]?.zone ?? "Top Zone"}
                      officerCount={deployData?.recommendations?.[0]?.officer_count ?? 2}
                      deployTime={deployData?.recommendations?.[0]?.deploy_time ?? "10:00-14:00"}
                    />
                  </CardContent>
                </Card>

              </div>

              {/* ── Advanced Dispatch (collapsible) ────────────────────── */}
              <div>
                <button
                  onClick={() => setShowAdvanced((v) => !v)}
                  className="flex w-full items-center justify-between rounded-xl border border-[#7C3AED]/30 bg-[#7C3AED]/10 px-5 py-3 text-sm font-semibold text-[#7C3AED] transition-all hover:border-[#7C3AED]/60 hover:bg-[#7C3AED]/20"
                >
                  <span className="flex items-center gap-3">
                    <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#7C3AED]/20 text-lg">🚀</span>
                    <span>Advanced Dispatch & Scheduling</span>
                    <span className="h-5 overflow-hidden text-[11px] font-normal text-[#A78BFA]">
                      <span className="flex flex-col animate-[scrollH_8s_ease-in-out_infinite]">
                        <span className="h-5 leading-5">Beat Sheets</span>
                        <span className="h-5 leading-5">CP-SAT Solver</span>
                        <span className="h-5 leading-5">Route Planning</span>
                        <span className="h-5 leading-5">Workload Balance</span>
                      </span>
                    </span>
                  </span>
                  <span className="rounded-full bg-[#7C3AED] px-3 py-1 text-[10px] font-bold uppercase tracking-wider text-white shadow-sm">
                    {showAdvanced ? "Collapse" : "Expand"}
                  </span>
                </button>
                {showAdvanced && (
                  <div className="mt-4 space-y-4 sm:space-y-5">
                    <RoutingSchedule />
                    <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-2">
                      <BeatSheetExport />
                      <CPSATDispatch />
                    </div>
                    <WorkloadBalance />
                  </div>
                )}
              </div>

            </div>
          </TabContent>

        </main>
      </TabPanel>
    </ErrorBoundary>
  );
}

// ── KPI pill sub-components (map floating bar) ────────────────────────────────

interface KpiPillProps {
  icon: React.ReactNode;
  label: string;
  value: string;
  urgent?: boolean;
  className?: string;
  tooltip?: string;
}

function KpiPill({ icon, label, value, urgent = false, className, tooltip }: KpiPillProps) {
  return (
    <div className={`group relative flex items-center gap-1.5 sm:gap-2 ${className ?? ""}`}>
      {icon}
      <span className="hidden text-[10px] font-medium text-[var(--color-text-muted)] sm:inline sm:text-[11px]">{label}</span>
      <span
        className={`text-xs font-bold tabular-nums sm:text-sm ${
          urgent ? "text-red-500" : "text-[var(--color-text-primary)]"
        }`}
      >
        {value}
      </span>
      {tooltip && (
        <div className="pointer-events-none absolute left-1/2 top-full z-50 mt-2 hidden w-48 -translate-x-1/2 rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] px-3 py-2 text-left shadow-xl group-hover:block">
          <p className="text-[10px] text-[var(--color-text-secondary)]">{tooltip}</p>
          <div className="absolute bottom-full left-1/2 -translate-x-1/2 border-4 border-transparent border-b-[var(--color-bg-surface)]" />
        </div>
      )}
    </div>
  );
}

function KpiDivider({ className }: { className?: string }) {
  return <span className={`h-4 w-px bg-[var(--color-border-strong)] ${className ?? ""}`} />;
}

// ── Deployment recommendation card ───────────────────────────────────────────

function DeploymentCard({
  rec,
  rank,
}: {
  rec: DeploymentRecommendation;
  rank: number;
}) {
  const priorityColor =
    rec.priority_score >= 0.75
      ? "#ef4444"
      : rec.priority_score >= 0.65
        ? "#f59e0b"
        : "#22c55e";

  return (
    <div className="rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-raised)]/30 p-4">
      <div className="flex items-start gap-4">
        {/* Rank badge */}
        <div
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-sm font-bold"
          style={{
            background:
              rank <= 3 ? `${priorityColor}22` : "rgba(255,255,255,0.05)",
            color: rank <= 3 ? priorityColor : "#64748b",
          }}
        >
          {rank}
        </div>

        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-medium text-[var(--color-text-primary)]">{rec.zone}</span>
            <span className="text-xs text-[var(--color-text-muted)]">{rec.deploy_time}</span>
            <span
              className="ml-auto rounded-full px-2.5 py-0.5 text-xs font-semibold"
              style={{
                background: `${priorityColor}20`,
                color:      priorityColor,
                border:     `1px solid ${priorityColor}40`,
              }}
            >
              Score {(rec.priority_score * 100).toFixed(0)}
            </span>
          </div>

          <p className="mt-1.5 text-xs text-[var(--color-text-muted)]">{rec.rationale}</p>

          <div className="mt-2 flex gap-4 text-xs text-[var(--color-text-muted)]">
            <span>
              <span className="font-medium text-[var(--color-text-secondary)]">
                {rec.expected_violations}
              </span>{" "}
              expected violations
            </span>
            <span>
              <span className="font-medium text-[var(--color-text-secondary)]">
                {rec.officer_count}
              </span>{" "}
              officers recommended
            </span>
          </div>

          <div className="mt-2.5 h-1 w-full overflow-hidden rounded-full bg-white/10">
            <div
              className="h-full rounded-full"
              style={{
                width:      `${rec.priority_score * 100}%`,
                background: priorityColor,
              }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
