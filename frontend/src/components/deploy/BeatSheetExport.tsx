"use client";
import { useQuery } from "@tanstack/react-query";
import { useCallback } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Download, FileSpreadsheet } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface BeatEntry {
  Patrol: string;
  Time: string;
  Location: string;
  Risk: string;
  Violations: number;
  Officers: number;
  Watch_Plate: string;
}

export function BeatSheetExport() {
  const { data, isLoading } = useQuery<BeatEntry[]>({
    queryKey: ["beat-sheet"],
    queryFn: () => fetch(`${API_BASE}/api/v1/deployment/beat-sheet?top_n=10`).then(r => r.json()),
    staleTime: 120_000,
  });

  const downloadCSV = useCallback(() => {
    if (!data?.length) return;
    const header = "Patrol,Time,Location,Risk,Violations,Officers,Watch_Plate\n";
    const rows = data.map(r => `${r.Patrol},${r.Time},${r.Location},${r.Risk},${r.Violations},${r.Officers},${r.Watch_Plate}`).join("\n");
    const blob = new Blob([header + rows], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "patrol-beat-sheet.csv";
    a.click();
    URL.revokeObjectURL(url);
  }, [data]);

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle className="flex items-center gap-2">
            <FileSpreadsheet className="h-4 w-4 text-[#7C3AED]" />
            Patrol Beat Sheet
          </CardTitle>
          <button
            onClick={downloadCSV}
            disabled={!data?.length}
            className="flex items-center gap-1.5 rounded-lg border border-[#7C3AED]/30 bg-[#7C3AED]/10 px-3 py-1.5 text-xs font-medium text-[#A78BFA] transition-all hover:bg-[#7C3AED]/20 disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </button>
        </div>
        <p className="text-[12px] text-[var(--color-text-muted)]">Daily patrol assignments for roll-call briefing</p>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <div className="space-y-2">{Array.from({ length: 5 }).map((_, i) => <div key={i} className="h-8 rounded bg-[var(--color-bg-raised)] animate-pulse" />)}</div>
        ) : !data?.length ? (
          <p className="text-sm text-[var(--color-text-muted)]">No beat sheet data</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-[12px]">
              <thead>
                <tr className="border-b border-[var(--color-border-default)] text-[var(--color-text-muted)]">
                  <th className="pb-2 text-left">Patrol</th>
                  <th className="pb-2 text-left">Location</th>
                  <th className="pb-2 text-left">Risk</th>
                  <th className="pb-2 text-left">Time</th>
                  <th className="pb-2 text-right">Officers</th>
                </tr>
              </thead>
              <tbody>
                {data.map((r, i) => (
                  <tr key={`${r.Location}-${i}`} className="border-b border-[var(--color-border-subtle)]">
                    <td className="py-1.5 font-bold text-[var(--color-text-muted)]">{r.Patrol}</td>
                    <td className="py-1.5 text-[var(--color-text-primary)]">{r.Location}</td>
                    <td className="py-1.5"><span className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${r.Risk === "CRITICAL" ? "bg-red-500/15 text-red-400" : r.Risk === "HIGH" ? "bg-amber-500/15 text-amber-400" : "bg-green-500/15 text-green-400"}`}>{r.Risk}</span></td>
                    <td className="py-1.5 text-[var(--color-text-muted)]">{r.Time}</td>
                    <td className="py-1.5 text-right tabular-nums font-semibold text-[var(--color-text-primary)]">{r.Officers}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
