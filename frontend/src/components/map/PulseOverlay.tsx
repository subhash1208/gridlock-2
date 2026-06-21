"use client";

/**
 * PulseOverlay — renders CSS sonar-wave rings on the top-5 critical clusters.
 *
 * Positioning: geo-coordinates are projected to screen pixels via
 * WebMercatorViewport so the rings track cluster locations exactly
 * as the user pans/zooms.
 */

import { WebMercatorViewport } from "@deck.gl/core";
import type { HotspotResponse } from "@/types/api";
import type { ViewState } from "./HotspotMap";

interface PulseOverlayProps {
  clusters: HotspotResponse[];
  /** Must include width + height (added by HotspotMap via ResizeObserver). */
  viewState: ViewState & { width: number; height: number };
}

export function PulseOverlay({ clusters, viewState }: PulseOverlayProps) {
  const viewport = new WebMercatorViewport(viewState);

  const topClusters = clusters
    .slice()
    .sort((a, b) => b.violation_count - a.violation_count)
    .slice(0, 5);

  return (
    <div className="pointer-events-none absolute inset-0 z-40">
      {topClusters.map((cluster) => {
        const [x, y] = viewport.project([cluster.lon, cluster.lat]);

        // Skip if projected off-screen
        if (
          x < -100 ||
          y < -100 ||
          x > viewState.width + 100 ||
          y > viewState.height + 100
        ) {
          return null;
        }

        return (
          <div
            key={cluster.cluster_id}
            className="absolute"
            style={{ left: x, top: y, transform: "translate(-50%, -50%)" }}
          >
            <span className="ring ring-1" />
            <span className="ring ring-2" />
            <span className="ring ring-3" />
          </div>
        );
      })}
    </div>
  );
}
