import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

import { incidentSeverity } from "./data";
import type { ChatbotFilter, IncidentEvent, IncidentType, TimeWindow } from "./types";

interface DashboardContextValue {
  timeWindow: TimeWindow;
  setTimeWindow: (value: TimeWindow) => void;
  chatbot: ChatbotFilter;
  setChatbot: (value: ChatbotFilter) => void;
  incidents: IncidentEvent[];
  triggerIncident: (type: IncidentType) => void;
  resetSimulation: () => void;
  simulationRunning: boolean;
  setSimulationRunning: (value: boolean) => void;
  lastUpdated: string;
  refreshKey: number;
  refresh: () => void;
}

const DashboardContext = createContext<DashboardContextValue | null>(null);

export function DashboardProvider({ children }: { children: ReactNode }) {
  const [timeWindow, setTimeWindow] = useState<TimeWindow>("24h");
  const [chatbot, setChatbot] = useState<ChatbotFilter>("all");
  const [incidents, setIncidents] = useState<IncidentEvent[]>([]);
  const [simulationRunning, setSimulationRunning] = useState(false);
  const [lastUpdated, setLastUpdated] = useState("Just now");
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    setLastUpdated(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
  }, []);

  const value = useMemo<DashboardContextValue>(
    () => ({
      timeWindow,
      setTimeWindow,
      chatbot,
      setChatbot,
      incidents,
      triggerIncident: (type) => {
        const event: IncidentEvent = {
          id: `manual-${type}-${Date.now()}`,
          type,
          timestamp: `Just now · ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`,
          chatbot,
          severity: incidentSeverity(type),
          source: "manual",
        };
        setIncidents((current) => [event, ...current]);
        setLastUpdated(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
      },
      resetSimulation: () => {
        setIncidents([]);
        setSimulationRunning(false);
        setLastUpdated(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
        setRefreshKey((current) => current + 1);
      },
      simulationRunning,
      setSimulationRunning,
      lastUpdated,
      refreshKey,
      refresh: () => {
        setLastUpdated(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
        setRefreshKey((current) => current + 1);
      },
    }),
    [timeWindow, chatbot, incidents, simulationRunning, lastUpdated, refreshKey],
  );

  return <DashboardContext.Provider value={value}>{children}</DashboardContext.Provider>;
}

export function useDashboard(): DashboardContextValue {
  const context = useContext(DashboardContext);
  if (context === null) throw new Error("useDashboard must be used inside DashboardProvider");
  return context;
}