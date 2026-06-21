import { create } from 'zustand';

interface FilterState {
  selectedZone: string;
  period: number;
  setSelectedZone: (zone: string) => void;
  setPeriod: (period: number) => void;
  reset: () => void;
}

export const useFilterStore = create<FilterState>((set) => ({
  selectedZone: 'all',
  period: 90,
  setSelectedZone: (zone) => set({ selectedZone: zone }),
  setPeriod: (period) => set({ period }),
  reset: () => set({ selectedZone: 'all', period: 90 }),
}));
