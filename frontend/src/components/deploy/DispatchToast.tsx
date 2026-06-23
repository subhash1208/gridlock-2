"use client";

/**
 * DispatchToast — Simulates sending a patrol dispatch command.
 * Shows a toast notification: "SMS sent to Patrol Unit X — ETA 8 min"
 * Highest-ROI demo feature for hackathon judges.
 */

import { useState, useCallback } from "react";
import { Send, CheckCircle2, Loader2 } from "lucide-react";

interface DispatchToastProps {
  zoneName: string;
  officerCount: number;
  deployTime: string;
}

type DispatchState = "idle" | "sending" | "sent";

export function DispatchToast({ zoneName, officerCount, deployTime }: DispatchToastProps) {
  const [state, setState] = useState<DispatchState>("idle");

  const handleDispatch = useCallback(() => {
    setState("sending");
    // Simulate network delay (500ms)
    setTimeout(() => {
      setState("sent");
      // Reset after 4 seconds
      setTimeout(() => setState("idle"), 4000);
    }, 500);
  }, []);

  if (state === "sent") {
    return (
      <div className="flex items-center gap-2 rounded-lg bg-emerald-500/10 border border-emerald-500/30 px-3 py-2 text-xs text-emerald-400 animate-in fade-in slide-in-from-right-2 duration-300">
        <CheckCircle2 className="h-3.5 w-3.5" />
        <span>
          SMS sent to Patrol Unit — {officerCount} officers dispatched to{" "}
          <span className="font-semibold text-emerald-300">{zoneName}</span>
          {" "}for {deployTime}. ETA 8 min.
        </span>
      </div>
    );
  }

  return (
    <button
      onClick={handleDispatch}
      disabled={state === "sending"}
      className="flex items-center gap-1.5 rounded-lg bg-violet-600/20 hover:bg-violet-600/30 border border-violet-500/30 px-3 py-1.5 text-xs text-violet-300 transition-all duration-200 disabled:opacity-50"
    >
      {state === "sending" ? (
        <Loader2 className="h-3 w-3 animate-spin" />
      ) : (
        <Send className="h-3 w-3" />
      )}
      <span>{state === "sending" ? "Dispatching..." : "Dispatch Unit"}</span>
    </button>
  );
}
