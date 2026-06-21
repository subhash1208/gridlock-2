"use client";

import { useEffect, useState } from "react";
import { MapPin } from "lucide-react";
import { api } from "@/lib/api";

interface NavbarProps {
  /**
   * Centre slot — typically a <TabsList /> passed from page.tsx.
   * The Radix Tabs Root must be an ancestor of both this slot AND the
   * TabContent panels so the trigger ↔ context wiring works correctly.
   */
  tabsSlot?: React.ReactNode;
}

export function Navbar({ tabsSlot }: NavbarProps) {
  const [apiStatus, setApiStatus] = useState<"checking" | "online" | "offline">(
    "checking",
  );

  useEffect(() => {
    const checkHealth = async () => {
      try {
        await api.health();
        setApiStatus("online");
      } catch {
        setApiStatus("offline");
      }
    };

    checkHealth();
    const interval = setInterval(checkHealth, 60_000);
    return () => clearInterval(interval);
  }, []);

  return (
    <header className="sticky top-0 z-50 flex h-[52px] shrink-0 items-center border-b border-white/[0.08] bg-[#0F1320] px-3 sm:h-[60px] sm:px-6">

      {/* ── Left: logo ────────────────────────────────────────────────── */}
      <div className="flex shrink-0 items-center gap-2 sm:w-52 sm:gap-3">
        <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-[rgba(124,58,237,0.2)] sm:h-8 sm:w-8">
          <MapPin className="h-3.5 w-3.5 text-[#7C3AED] sm:h-4 sm:w-4" />
        </div>
        <span className="hidden text-[15px] font-bold tracking-tight text-[#F0F6FC] sm:inline">
          Namma Traffic Lens
        </span>
        {/* Beta badge with hover tooltip — spaced from name */}
        <div className="group relative ml-3">
          <span className="rounded-full bg-[#7C3AED]/20 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[#A78BFA] ring-1 ring-[#7C3AED]/30">
            Beta
          </span>
          <div className="pointer-events-none absolute left-0 top-full z-50 mt-2 hidden w-72 rounded-xl border border-white/[0.12] bg-[#0F1320] p-4 shadow-2xl group-hover:block">
            <div className="text-[13px] font-bold text-white">Namma Traffic Lens v1.2.1</div>
            <p className="mt-1 text-[11px] text-slate-400">Bengaluru Parking Congestion Intelligence Platform</p>

            <div className="mt-3 text-[11px] font-semibold uppercase tracking-wider text-green-400">Current Features</div>
            <ul className="mt-1.5 space-y-1 text-[12px] text-slate-200">
              <li>&#10003; AI-powered hotspot detection (HDBSCAN)</li>
              <li>&#10003; Congestion impact scoring (CIS)</li>
              <li>&#10003; Next-day violation forecasting</li>
              <li>&#10003; Optimal patrol routing</li>
              <li>&#10003; Causal enforcement analysis (DiD)</li>
              <li>&#10003; Agentic AI chat assistant</li>
            </ul>

            <div className="mt-3 text-[11px] font-semibold uppercase tracking-wider text-amber-400">Coming Soon</div>
            <ul className="mt-1.5 space-y-1 text-[12px] text-slate-400">
              <li>&#9679; Real-time CCTV feed integration</li>
              <li>&#9679; Public app: best route to avoid congestion</li>
              <li>&#9679; Mobile app for field officers</li>
              <li>&#9679; WhatsApp alert notifications</li>
            </ul>

            <div className="absolute left-6 bottom-full border-4 border-transparent border-b-[#0F1320]" />
          </div>
        </div>
      </div>

      {/* ── Centre: tab triggers ─────────────────────────────────────── */}
      <div className="flex min-w-0 flex-1 items-center justify-center">
        {tabsSlot}
      </div>

      {/* ── Right: Beta tag + connection indicator ─────────────────── */}
      <div className="flex shrink-0 items-center gap-3 justify-end sm:w-52">
        <div className="group relative">
          <span className="hidden cursor-help rounded bg-[#7C3AED] px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white sm:inline">
            Beta v1.2.1
          </span>
          <div className="pointer-events-none absolute right-0 bottom-full z-50 mb-2 hidden w-72 rounded-xl border border-white/[0.12] bg-[#0F1320] p-4 shadow-2xl group-hover:block">
            <div className="text-[13px] font-bold text-white">Namma Traffic Lens v1.2.1</div>
            <p className="mt-1 text-[11px] text-slate-400">Bengaluru Parking Congestion Intelligence Platform</p>
            <div className="mt-3 text-[11px] font-semibold uppercase tracking-wider text-green-400">Current Features</div>
            <ul className="mt-1.5 space-y-1 text-[12px] text-slate-200">
              <li>&#10003; AI-powered hotspot detection (HDBSCAN)</li>
              <li>&#10003; Congestion impact scoring (CIS)</li>
              <li>&#10003; Next-day violation forecasting</li>
              <li>&#10003; Optimal patrol routing</li>
              <li>&#10003; Causal enforcement analysis (DiD)</li>
              <li>&#10003; Agentic AI chat assistant</li>
            </ul>
            <div className="mt-3 text-[11px] font-semibold uppercase tracking-wider text-amber-400">Coming Soon</div>
            <ul className="mt-1.5 space-y-1 text-[12px] text-slate-400">
              <li>&#9679; Real-time CCTV feed integration</li>
              <li>&#9679; Public app: best route to avoid congestion</li>
              <li>&#9679; Mobile app for field officers</li>
              <li>&#9679; WhatsApp alert notifications</li>
            </ul>
          </div>
        </div>
        <div
          className={`h-2.5 w-2.5 rounded-full ${
            apiStatus === "online"
              ? "bg-green-400 shadow-sm shadow-green-400/50"
              : apiStatus === "offline"
                ? "bg-red-400 shadow-sm shadow-red-400/50"
                : "bg-slate-500 animate-pulse"
          }`}
          title={apiStatus === "online" ? "Connected" : apiStatus === "offline" ? "Backend offline" : "Connecting…"}
        />
      </div>
    </header>
  );
}
