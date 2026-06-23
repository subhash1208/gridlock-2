"use client";

import { useEffect, useState } from "react";
import { MapPin, Sun, Moon } from "lucide-react";
import { api } from "@/lib/api";
import { useThemeStore } from "@/stores/themeStore";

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

  const { theme, toggleTheme } = useThemeStore();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  return (
    <header className="sticky top-0 z-[100] flex h-[52px] shrink-0 items-center border-b border-[var(--color-border-default)] bg-[var(--color-bg-surface)] px-3 sm:h-[60px] sm:px-6">

      {/* ── Left: logo ────────────────────────────────────────────────── */}
      <div className="flex shrink-0 items-center gap-2 sm:w-52 sm:gap-3">
        <img src="/logo.png" alt="Namma Traffic Lens" className="h-7 w-7 rounded-lg sm:h-8 sm:w-8" />
        <span className="hidden whitespace-nowrap text-[15px] font-bold tracking-tight text-[var(--color-text-primary)] sm:inline">
          Namma Traffic Lens
        </span>
        {/* Beta badge with hover tooltip — spaced from name */}
        <div className="group relative ml-3">
          <span className="rounded-full bg-[#7C3AED] px-2.5 py-1 text-[11px] font-bold uppercase tracking-wider text-white shadow-sm shadow-[#7C3AED]/40">
            Beta
          </span>
          <div className="pointer-events-none absolute left-0 top-full z-50 mt-2 hidden w-72 rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] p-4 shadow-2xl group-hover:block">
            <div className="text-[13px] font-bold text-[var(--color-text-primary)]">Namma Traffic Lens v1.2.1</div>
            <p className="mt-1 text-[11px] text-[var(--color-text-muted)]">Bengaluru Parking Congestion Intelligence Platform</p>

            <div className="mt-3 text-[11px] font-semibold uppercase tracking-wider text-green-500">Current Features</div>
            <ul className="mt-1.5 space-y-1 text-[12px] text-[var(--color-text-secondary)]">
              <li>&#10003; AI-powered hotspot detection (HDBSCAN)</li>
              <li>&#10003; Congestion impact scoring (CIS)</li>
              <li>&#10003; Next-day violation forecasting</li>
              <li>&#10003; Optimal patrol routing</li>
              <li>&#10003; Causal enforcement analysis (DiD)</li>
              <li>&#10003; Agentic AI chat assistant</li>
            </ul>

            <div className="mt-3 text-[11px] font-semibold uppercase tracking-wider text-amber-500">Coming Soon</div>
            <ul className="mt-1.5 space-y-1 text-[12px] text-[var(--color-text-muted)]">
              <li>&#9679; Real-time CCTV feed integration</li>
              <li>&#9679; Public app: best route to avoid congestion</li>
              <li>&#9679; Mobile app for field officers</li>
              <li>&#9679; WhatsApp alert notifications</li>
            </ul>

            <div className="absolute left-6 bottom-full border-4 border-transparent border-b-[var(--color-bg-surface)]" />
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
          <span className="hidden cursor-help rounded-full bg-[#7C3AED] px-2.5 py-1 text-[11px] font-bold uppercase tracking-wider text-white shadow-sm shadow-[#7C3AED]/40 sm:inline">
            Beta v1.2.1
          </span>
          <div className="pointer-events-none absolute right-0 top-full z-50 mt-2 hidden w-72 rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] p-4 shadow-2xl group-hover:block">
            <div className="text-[13px] font-bold text-[var(--color-text-primary)]">Namma Traffic Lens v1.2.1</div>
            <p className="mt-1 text-[11px] text-[var(--color-text-muted)]">Bengaluru Parking Congestion Intelligence Platform</p>
            <div className="mt-3 text-[11px] font-semibold uppercase tracking-wider text-green-500">Current Features</div>
            <ul className="mt-1.5 space-y-1 text-[12px] text-[var(--color-text-secondary)]">
              <li>&#10003; AI-powered hotspot detection (HDBSCAN)</li>
              <li>&#10003; Congestion impact scoring (CIS)</li>
              <li>&#10003; Next-day violation forecasting</li>
              <li>&#10003; Optimal patrol routing</li>
              <li>&#10003; Causal enforcement analysis (DiD)</li>
              <li>&#10003; Agentic AI chat assistant</li>
            </ul>
            <div className="mt-3 text-[11px] font-semibold uppercase tracking-wider text-amber-500">Coming Soon</div>
            <ul className="mt-1.5 space-y-1 text-[12px] text-[var(--color-text-muted)]">
              <li>&#9679; Real-time CCTV feed integration</li>
              <li>&#9679; Public app: best route to avoid congestion</li>
              <li>&#9679; Mobile app for field officers</li>
              <li>&#9679; WhatsApp alert notifications</li>
            </ul>
          </div>
        </div>
        <button
          onClick={toggleTheme}
          className="flex h-8 w-8 items-center justify-center rounded-lg transition-colors hover:bg-[var(--color-bg-raised)]"
          aria-label="Toggle theme"
        >
          {mounted && theme === 'dark' ? (
            <Sun className="h-4 w-4 text-[var(--color-text-muted)]" />
          ) : (
            <Moon className="h-4 w-4 text-[var(--color-text-muted)]" />
          )}
        </button>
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
