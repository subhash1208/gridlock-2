"use client";

import { useQuery } from '@tanstack/react-query';
import { api } from '@/lib/api';
import { useFilterStore } from '@/stores/filterStore';

export function useTemporal() {
  const zone = useFilterStore((s) => s.selectedZone);
  const period = useFilterStore((s) => s.period);
  const zoneFilter = zone === 'all' ? undefined : zone;

  return useQuery({
    queryKey: ['temporal', zoneFilter, period],
    queryFn: () => api.temporal({ zone: zoneFilter, period }),
    staleTime: 60 * 1000,
  });
}
