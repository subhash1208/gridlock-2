"use client";

import { useQuery } from '@tanstack/react-query';
import { api } from '@/lib/api';

export function useZones() {
  return useQuery({
    queryKey: ['zones'],
    queryFn: () => api.zones(),
    staleTime: 5 * 60 * 1000, // zones change rarely
  });
}
