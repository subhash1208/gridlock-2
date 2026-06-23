"use client";
import { useEffect, useState, useRef } from "react";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface DisplacementTarget {
  zone: string;
  increase_pct: number;
  distance_km: number;
}

interface DisplacementResult {
  source_zone: string;
  displacement_targets: DisplacementTarget[];
  total_displacement_pct: number;
}

function DisplacementExplain({ result }: { result: DisplacementResult | null }) {
  const fullText = result
    ? `🔄 Displacement Analysis Results\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\nWhen enforcement increases in "${result.source_zone}", our model predicts that ${result.total_displacement_pct.toFixed(1)}% of the violations deterred there will NOT disappear — they will physically relocate to ${result.displacement_targets.length} neighbouring zone${result.displacement_targets.length > 1 ? "s" : ""}.\n\nThis means if 100 violations are prevented in ${result.source_zone}, approximately ${Math.round(result.total_displacement_pct)} of them will simply shift to nearby areas rather than being truly eliminated. The net city-wide reduction is therefore only ~${100 - Math.round(result.total_displacement_pct)} violations, not 100.\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\nSpecifically, violations are predicted to spill into:\n\n${result.displacement_targets.map(t => `→ ${t.zone} (${t.distance_km.toFixed(1)} km away): will see a +${t.increase_pct.toFixed(1)}% surge in violations. ${t.increase_pct > 50 ? "This is a severe spillover — this zone will be significantly impacted and likely needs simultaneous enforcement coverage." : t.increase_pct > 15 ? "This is a moderate spillover that will noticeably worsen congestion in this zone." : "This is a mild spillover, but still represents additional violations that weren't there before."}`).join("\n\n")}\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n${result.total_displacement_pct > 50 ? "⚠️ The displacement rate is HIGH (>50%). This indicates that enforcement in " + result.source_zone + " alone will have limited net impact. A coordinated multi-zone deployment covering both the source and its spillover targets simultaneously would be far more effective." : result.total_displacement_pct > 20 ? "⚠️ The displacement rate is moderate. Single-zone enforcement will still yield positive results, but pairing it with coverage in the top spillover target would significantly improve net reduction." : "✅ The displacement rate is low (<20%). Enforcement in this zone will be highly effective — most deterred violations are genuinely eliminated rather than relocated."}`
    : `🔄 Select a zone and adjust enforcement level above to see how violations redistribute to neighbouring areas when enforcement pressure increases.`;

  const [displayed, setDisplayed] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setDisplayed("");
    let i = 0;
    const timer = setInterval(() => {
      i++;
      setDisplayed(fullText.slice(0, i));
      if (i >= fullText.length) clearInterval(timer);
    }, 10);
    return () => clearInterval(timer);
  }, [fullText]);

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [displayed]);

  return (
    <div ref={scrollRef} className="mt-3 max-h-52 overflow-y-auto rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-raised)]/50 p-3">
      <pre className="whitespace-pre-wrap text-[11px] leading-relaxed text-[var(--color-text-secondary)] font-sans">
        {displayed}
        <span className="inline-block w-1.5 h-3 bg-[#7C3AED] animate-pulse ml-0.5 align-middle" />
      </pre>
    </div>
  );
}

export function DisplacementSim() {
  const [showExplain, setShowExplain] = useState(false);
  const { data: zonesData } = useQuery<{ zone: string }[]>({
    queryKey: ["zones"],
    queryFn: () => fetch(`${API_BASE}/api/v1/zones`).then((r) => r.json()),
    staleTime: 5 * 60_000,
  });

  const zones: string[] = Array.isArray(zonesData)
    ? zonesData.map((z) => (typeof z === "string" ? z : (z as { zone: string }).zone))
    : [];

  const [selectedZone, setSelectedZone] = useState<string>("");
  const [enforcementPct, setEnforcementPct] = useState<number>(50);
  const [result, setResult] = useState<DisplacementResult | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!selectedZone) return;
    setLoading(true);
    const timer = setTimeout(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/v1/congestion/simulate-displacement`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ zone: selectedZone, enforcement_increase_pct: enforcementPct }),
        });
        if (!res.ok) throw new Error("API error");
        setResult(await res.json());
      } catch {
        setResult(null);
      } finally {
        setLoading(false);
      }
    }, 500);
    return () => { clearTimeout(timer); setLoading(false); };
  }, [selectedZone, enforcementPct]);

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle>Displacement Risk Simulation</CardTitle>
          <button
            onClick={() => setShowExplain(!showExplain)}
            className="rounded-full bg-[#7C3AED] px-3 py-1.5 text-[11px] font-bold uppercase tracking-wide text-white shadow-sm shadow-[#7C3AED]/30 transition-all hover:bg-[#6D28D9] hover:shadow-md"
          >
            {showExplain ? "✕ Close" : "? Explain"}
          </button>
        </div>
        <p className="text-[12px] text-[var(--color-text-muted)]">
          How enforcement in one zone displaces violations to adjacent areas
        </p>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Controls */}
        <div className="flex flex-wrap gap-3">
          <select
            value={selectedZone}
            onChange={(e) => setSelectedZone(e.target.value)}
            className="rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-raised)] px-3 py-1.5 text-sm text-[var(--color-text-primary)] flex-1 min-w-[160px]"
            aria-label="Select source zone"
          >
            <option value="">Select zone…</option>
            {zones.map((z) => (
              <option key={z} value={z}>{z}</option>
            ))}
          </select>

          <div className="flex flex-1 min-w-[180px] flex-col gap-1">
            <div className="flex justify-between text-xs text-slate-400">
              <span>Enforcement increase</span>
              <span className="font-bold text-white">{enforcementPct}%</span>
            </div>
            <input
              type="range"
              min={20}
              max={100}
              step={10}
              value={enforcementPct}
              onChange={(e) => setEnforcementPct(Number(e.target.value))}
              className="w-full accent-[#7C3AED]"
              aria-label="Enforcement increase percentage"
            />
          </div>
        </div>

        {/* Results */}
        {!selectedZone ? (
          <p className="text-center text-xs text-slate-500 py-4">Select a zone to simulate</p>
        ) : loading ? (
          <div className="space-y-2">
            {Array.from({ length: 3 }).map((_, i) => (
              <div key={i} className="h-9 animate-pulse rounded bg-[var(--color-bg-raised)]" />
            ))}
          </div>
        ) : result ? (
          <>
            {/* Summary badge */}
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400">Total displacement</span>
              <span
                className="rounded-full px-3 py-1 text-xs font-bold"
                style={{
                  background: result.total_displacement_pct > 15 ? "rgba(239,68,68,0.15)" : "rgba(245,158,11,0.15)",
                  color: result.total_displacement_pct > 15 ? "#ef4444" : "#f59e0b",
                }}
              >
                {result.total_displacement_pct.toFixed(1)}% displaced
              </span>
            </div>

            {/* Table */}
            {result.displacement_targets.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-[13px]" aria-label="Displacement targets">
                  <thead>
                    <tr className="border-b border-[var(--color-border-default)] text-slate-400">
                      <th className="pb-2 text-left font-medium">Target Zone</th>
                      <th className="pb-2 text-right font-medium">↑ Increase</th>
                      <th className="pb-2 text-right font-medium">Distance</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.displacement_targets.map((t) => (
                      <tr key={t.zone} className="border-b border-[var(--color-border-subtle)]">
                        <td className="py-2 text-[var(--color-text-primary)]">{t.zone}</td>
                        <td className="py-2 text-right">
                          <span
                            className="rounded px-1.5 py-0.5 text-xs font-semibold"
                            style={{
                              color: t.increase_pct >= 10 ? "#ef4444" : "#f59e0b",
                              background: t.increase_pct >= 10 ? "rgba(239,68,68,0.12)" : "rgba(245,158,11,0.12)",
                            }}
                          >
                            +{t.increase_pct.toFixed(1)}%
                          </span>
                        </td>
                        <td className="py-2 text-right text-slate-400">{t.distance_km.toFixed(1)} km</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-xs text-slate-500">No significant displacement targets found.</p>
            )}
          </>
        ) : (
          <p className="text-center text-xs text-red-400 py-4">Failed to load simulation data</p>
        )}

        {/* Explain panel */}
        {showExplain && <DisplacementExplain result={result} />}
      </CardContent>
    </Card>
  );
}
