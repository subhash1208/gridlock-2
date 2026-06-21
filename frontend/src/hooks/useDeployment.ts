"use client";

import { useQuery } from '@tanstack/react-query';
import { api } from '@/lib/api';

export function useDeployment() {
  return useQuery({
    queryKey: ['deployment'],
    queryFn: () => api.deployment(),
    staleTime: 5 * 60 * 1000,
  });
}
