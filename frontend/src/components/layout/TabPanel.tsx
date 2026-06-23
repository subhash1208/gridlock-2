"use client";

import * as TabsPrimitive from "@radix-ui/react-tabs";
import { cn } from "@/lib/utils";

/** Radix Tabs Root — wrap the entire page so triggers inside Navbar share context. */
const TabPanel = TabsPrimitive.Root;

interface TabItem {
  value: string;
  label: string;
  icon?: React.ReactNode;
  description?: string;
}

interface TabsListProps {
  tabs: TabItem[];
  className?: string;
}

/**
 * Renders the tab trigger pills.
 * Designed to sit inside the Navbar centre slot — no outer card border/bg.
 * The Radix Root must be an ancestor (even if it lives in page.tsx wrapping the whole layout).
 */
function TabsList({ tabs, className }: TabsListProps) {
  return (
    <TabsPrimitive.List
      className={cn(
        "inline-flex items-center gap-0.5 rounded-full border border-[var(--color-border-default)] bg-[var(--color-bg-raised)]/50 p-0.5 sm:gap-1 sm:p-1",
        className,
      )}
    >
      {tabs.map((tab) => (
        <TabsPrimitive.Trigger
          key={tab.value}
          value={tab.value}
          className="group relative inline-flex items-center justify-center gap-1.5 rounded-full px-2.5 py-1.5 text-xs font-medium text-[var(--color-text-muted)] transition-all hover:bg-[var(--color-bg-raised)] hover:text-[var(--color-text-primary)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#7C3AED] focus-visible:ring-offset-2 data-[state=active]:bg-[#7C3AED] data-[state=active]:text-white data-[state=active]:shadow-sm sm:px-4 sm:text-sm"
        >
          {tab.icon}
          <span className="hidden sm:inline">{tab.label}</span>
          {tab.description && (
            <div className="pointer-events-none absolute left-1/2 top-full z-[999] mt-2 hidden w-72 -translate-x-1/2 rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-surface)] px-3 py-2 text-left shadow-xl group-hover:block">
              <div className="text-[11px] font-semibold text-[var(--color-text-primary)]">{tab.label}</div>
              <p className="mt-0.5 text-[10px] text-[var(--color-text-muted)]">{tab.description}</p>
              <div className="absolute bottom-full left-1/2 -translate-x-1/2 border-4 border-transparent border-b-[var(--color-bg-surface)]" />
            </div>
          )}
        </TabsPrimitive.Trigger>
      ))}
    </TabsPrimitive.List>
  );
}

/**
 * Wraps a single Radix Tabs content panel.
 * Pass `className="h-full"` for full-bleed panels (map tab) or
 * `className="h-full overflow-y-auto"` for scrollable panels (analytics, deploy).
 */
function TabContent({
  value,
  children,
  className,
  forceMount,
}: {
  value: string;
  children: React.ReactNode;
  className?: string;
  forceMount?: true;
}) {
  return (
    <TabsPrimitive.Content
      value={value}
      forceMount={forceMount}
      className={cn(
        "ring-offset-bg-base focus-visible:outline-none data-[state=active]:animate-tab-in",
        forceMount && "data-[state=inactive]:hidden",
        className,
      )}
    >
      {children}
    </TabsPrimitive.Content>
  );
}

export { TabPanel, TabsList, TabContent };
