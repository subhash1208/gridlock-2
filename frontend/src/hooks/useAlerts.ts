"use client";

import { useQuery } from '@tanstack/react-query';
import { useRef, useMemo } from 'react';
import { api } from '@/lib/api';
import type { AlertItem } from '@/types/api';

export function useAlerts() {
  const prevAlertsRef = useRef<AlertItem[]>([]);

  const query = useQuery({
    queryKey: ['alerts'],
    queryFn: () => api.alerts(),
    refetchInterval: 30 * 1000, // 30s polling
  });

  const newAlerts = useMemo(() => {
    if (!query.data?.alerts) return [];
    const prevTimestamps = new Set(prevAlertsRef.current.map((a) => a.timestamp));
    const fresh = query.data.alerts.filter((a) => !prevTimestamps.has(a.timestamp));
    prevAlertsRef.current = query.data.alerts;
    return fresh;
  }, [query.data?.alerts]);

  return { ...query, newAlerts };
}
