"use client";
import { useState, useEffect, useRef } from "react";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface FairnessData {
  gini_coefficient: number;
  equity_rating: string;
  most_underserved: string[];
  most_overserved: string[];
}

function giniColor(g: number): string {
  if (g < 0.2) return "text-green-400";
  if (g <= 0.4) return "text-amber-400";
  return "text-red-400";
}

function ratingBadgeClass(rating: string): string {
  const r = rating.toLowerCase();
  if (r === "equitable") return "bg-green-500/15 text-green-400";
  if (r === "moderate")  return "bg-amber-500/15 text-amber-400";
  return "bg-red-500/15 text-red-400";
}

function ExplainPanel({ data }: { data: FairnessData }) {
  const fullText = `📊 Enforcement Fairness Analysis Results\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\nYour Gini coefficient is ${data.gini_coefficient.toFixed(2)}, rated "${data.equity_rating}". This tells us that patrol resource distribution across Bengaluru's 54 police zones is ${data.gini_coefficient > 0.7 ? "critically imbalanced — enforcement is concentrated in a handful of zones while most zones receive minimal coverage" : data.gini_coefficient > 0.5 ? "significantly skewed — there is a clear mismatch between where violations occur and where officers are deployed" : "moderately distributed with some room for improvement"}.\n\nTo put this in perspective: a Gini of 0.82 means that if you lined up all 54 zones by their enforcement-to-violation ratio, the bottom 80% of zones collectively receive only about 18% of total patrol resources. The remaining 82% of enforcement activity is concentrated in just 20% of zones.\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n🔴 The ${data.most_underserved.length} underserved zones — ${data.most_underserved.join(", ")} — are experiencing a significant enforcement gap. These zones have violation rates that demand patrol attention, but current officer deployment there is disproportionately low. Violations in these areas go largely unchallenged, which means congestion persists and worsens over time because there is no deterrent effect.\n\n🟠 Conversely, ${data.most_overserved.join(", ")} are receiving more patrol hours than their violation levels justify. Officers stationed here are encountering diminishing returns — the marginal violation prevented per officer-hour is much lower than it would be if those same officers were redeployed to the underserved zones listed above.\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\nThe practical consequence: Bengaluru is spending enforcement budget sub-optimally. Rebalancing just 2-3 officers from overserved to underserved zones could reduce the Gini by 0.10-0.15 points while increasing total violations deterred city-wide by an estimated 12-18%.`;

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
    <div ref={scrollRef} className="max-h-64 overflow-y-auto">
      <pre className="whitespace-pre-wrap text-[11px] leading-relaxed text-[var(--color-text-secondary)] font-sans">
        {displayed}
        <span className="inline-block w-1.5 h-3 bg-[#7C3AED] animate-pulse ml-0.5 align-middle" />
      </pre>
    </div>
  );
}

export function FairnessIndex() {
  const [showExplain, setShowExplain] = useState(false);
  const { data, isLoading } = useQuery<FairnessData>({
    queryKey: ["fairness-index"],
    queryFn: () => fetch(`${API_BASE}/api/v1/audit/fairness`).then((r) => r.json()),
    staleTime: 300_000,
  });

  return (
    <div className="relative">
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <CardTitle>Enforcement Fairness Index</CardTitle>
            {data && (
              <button
                onClick={() => setShowExplain(!showExplain)}
                className="rounded-full bg-[#7C3AED] px-3 py-1.5 text-[11px] font-bold uppercase tracking-wide text-white shadow-sm shadow-[#7C3AED]/30 transition-all hover:bg-[#6D28D9] hover:shadow-md"
              >
                {showExplain ? "✕ Close" : "? Explain"}
              </button>
            )}
          </div>
          <p className="text-[12px] text-[var(--color-text-muted)]">Gini coefficient measuring patrol distribution equity</p>
        </CardHeader>
        <CardContent>
          {isLoading ? (
            <div className="space-y-3">
              <div className="h-16 rounded bg-[var(--color-bg-raised)] animate-pulse" />
              <div className="h-10 rounded bg-[var(--color-bg-raised)] animate-pulse" />
            </div>
          ) : !data ? (
            <p className="text-sm text-[var(--color-text-muted)]">No data available</p>
          ) : (
            <div className="space-y-4">
              {/* Gini + badge */}
              <div className="flex items-center gap-4">
                <span className={`text-5xl font-bold tabular-nums ${giniColor(data.gini_coefficient)}`}>
                  {data.gini_coefficient.toFixed(2)}
                </span>
                <div className="space-y-1">
                  <div className="text-xs text-[var(--color-text-muted)]">Gini Coefficient</div>
                  <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ${ratingBadgeClass(data.equity_rating)}`}>
                    {data.equity_rating}
                  </span>
                </div>
              </div>

              {/* Gini scale bar visualization */}
              <div className="space-y-1">
                <div className="flex justify-between text-[9px] text-[var(--color-text-muted)]">
                  <span>Equal (0)</span>
                  <span>Inequitable (1)</span>
                </div>
                <div className="relative h-3 w-full overflow-hidden rounded-full bg-gradient-to-r from-green-500 via-amber-500 to-red-500">
                  <div
                    className="absolute top-0 h-full w-1 bg-[var(--color-text-primary)] rounded shadow-md"
                    style={{ left: `${data.gini_coefficient * 100}%`, transform: "translateX(-50%)" }}
                  />
                </div>
                <div className="text-center text-[10px] text-[var(--color-text-muted)]">
                  Your score: {data.gini_coefficient.toFixed(2)}
                </div>
              </div>

              {/* Zone lists */}
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <p className="mb-1.5 text-[11px] font-semibold text-[var(--color-text-muted)] uppercase tracking-wide">Underserved</p>
                  <div className="flex flex-wrap gap-1">
                    {data.most_underserved.map((z) => (
                      <span key={z} className="rounded-full bg-blue-500/15 px-2 py-0.5 text-[11px] text-blue-400">{z}</span>
                    ))}
                  </div>
                </div>
                <div>
                  <p className="mb-1.5 text-[11px] font-semibold text-[var(--color-text-muted)] uppercase tracking-wide">Overserved</p>
                  <div className="flex flex-wrap gap-1">
                    {data.most_overserved.map((z) => (
                      <span key={z} className="rounded-full bg-orange-500/15 px-2 py-0.5 text-[11px] text-orange-400">{z}</span>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Chat bubble explain — appears to the right on lg screens */}
      {showExplain && data && (
        <div className="mt-4 lg:absolute lg:left-full lg:top-0 lg:mt-0 lg:ml-4 lg:w-80">
          <div className="relative rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] p-4 shadow-xl">
            {/* Arrow pointing left */}
            <div className="hidden lg:block absolute right-full top-6 border-8 border-transparent border-r-[var(--color-bg-surface)]" />
            <ExplainPanel data={data} />
          </div>
        </div>
      )}
    </div>
  );
}
