"use client";

import { useQuery } from '@tanstack/react-query';
import { api } from '@/lib/api';

export function useForecast(zone: string | null) {
  return useQuery({
    queryKey: ['forecast', zone],
    queryFn: () => api.forecast(zone!),
    enabled: !!zone && zone !== 'all',
    staleTime: 5 * 60 * 1000,
  });
}
