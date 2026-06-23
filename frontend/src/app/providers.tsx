"use client";

import { useState, useEffect } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ReactQueryDevtools } from "@tanstack/react-query-devtools";
import { AnimatePresence, motion } from "motion/react";
import { useToastStore } from "@/stores/toastStore";
import { useThemeStore } from "@/stores/themeStore";

// ── Toast type → Tailwind class map ──────────────────────────────────────────

const typeStyles: Record<"info" | "warning" | "error" | "success", string> = {
  info: "border-blue-500/40 bg-blue-500/10 text-blue-600 dark:text-blue-300",
  warning: "border-amber-500/40 bg-amber-500/10 text-amber-600 dark:text-amber-300",
  error: "border-red-500/40 bg-red-500/10 text-red-600 dark:text-red-300",
  success: "border-green-500/40 bg-green-500/10 text-green-600 dark:text-green-300",
};

// ── Theme syncer ──────────────────────────────────────────────────────────────

function ThemeSync() {
  const theme = useThemeStore((s) => s.theme);
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);
  return null;
}

// ── Provider tree ─────────────────────────────────────────────────────────────

export function Providers({ children }: { children: React.ReactNode }) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            staleTime: 60 * 1000,
            retry: 2,
            refetchOnWindowFocus: false,
          },
        },
      }),
  );

  return (
    <QueryClientProvider client={queryClient}>
      <ThemeSync />
      {children}
      <ToastContainer />
      {process.env.NODE_ENV === "development" && <ReactQueryDevtools initialIsOpen={false} />}
    </QueryClientProvider>
  );
}

// ── Animated toast container (bottom-right) ───────────────────────────────────

function ToastContainer() {
  const { toasts, removeToast, clearAll } = useToastStore();

  return (
    <div
      className="fixed bottom-4 right-4 z-[100] flex flex-col gap-2"
      role="region"
      aria-label="Notifications"
    >
      {toasts.length > 1 && (
        <button
          onClick={clearAll}
          className="self-end rounded-md bg-[var(--color-bg-surface)] border border-[var(--color-border-default)] px-2.5 py-1 text-[10px] font-semibold text-[var(--color-text-muted)] shadow-md transition-all hover:text-[var(--color-text-primary)] hover:border-[var(--color-border-strong)]"
        >
          Clear all
        </button>
      )}
      <AnimatePresence>
        {toasts.map((toast) => (
          <motion.div
            key={toast.id}
            initial={{ opacity: 0, y: 20, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, x: 100, scale: 0.95 }}
            transition={{ duration: 0.2 }}
            className={`flex max-w-xs items-start gap-3 rounded-xl border px-4 py-3 text-sm shadow-xl backdrop-blur-sm ${typeStyles[toast.type]}`}
          >
            <div className="flex-1">
              {toast.zone && (
                <div className="mb-0.5 font-semibold">{toast.zone}</div>
              )}
              <div className="opacity-90">{toast.message}</div>
            </div>
            <button
              onClick={() => removeToast(toast.id)}
              className="mt-0.5 text-current opacity-60 hover:opacity-100"
              aria-label="Dismiss"
            >
              ×
            </button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}
