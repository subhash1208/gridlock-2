"use client";

import { useQuery } from '@tanstack/react-query';
import { api } from '@/lib/api';
import { useFilterStore } from '@/stores/filterStore';

export function useHotspots() {
  const zone = useFilterStore((s) => s.selectedZone);
  const zoneFilter = zone === 'all' ? undefined : zone;

  return useQuery({
    queryKey: ['hotspots', zoneFilter],
    queryFn: () => api.hotspots({ zone: zoneFilter, min_count: 5 }),
    staleTime: 30 * 1000,
  });
}
