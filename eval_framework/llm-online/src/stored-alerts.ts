import { useEffect, useState } from "react";

import { API_URL, mapChatbotName, parseServerTime } from "./api";
import type { ChatbotFilter, IncidentEvent, IncidentType, Severity } from "./types";

// Alerts stored by the backend alert job (backend/app/alerts.py, rules in backend/alert_rules.yaml).

interface BackendAlert {
  id: number;
  rule_id: string;
  rule_name: string;
  severity: string;
  chatbot_name: string;
  message: string;
  value: number | null;
  threshold: number | null;
  status: "active" | "resolved";
  fired_at: string;
  last_seen_at: string;
  resolved_at: string | null;
}

const TYPE_BY_RULE: Record<string, IncidentType> = {
  "slow-responses": "latency",
  "error-burst": "errors",
  "unhappy-users": "feedback",
  "quality-drop": "groundedness",
  "usage-spike": "tokens",
  "attack-attempts": "safety",
  "statistical-anomaly": "latency",
};

function toIncident(alert: BackendAlert): IncidentEvent | null {
  const chatbot = mapChatbotName(alert.chatbot_name);
  if (!chatbot) return null;
  const severity: Severity = alert.severity === "Critical" || alert.severity === "Information" ? alert.severity : "Warning";
  const fired = parseServerTime(alert.fired_at).toLocaleString();
  return {
    id: `alert-${alert.id}`,
    type: TYPE_BY_RULE[alert.rule_id] ?? "latency",
    timestamp: alert.status === "resolved" && alert.resolved_at ? `${fired} → resolved ${parseServerTime(alert.resolved_at).toLocaleTimeString()}` : fired,
    chatbot,
    severity,
    source: "live",
    ruleId: alert.rule_id,
    ruleName: alert.rule_name,
    metric: alert.message,
    status: alert.status === "active" ? "Active" : "Resolved",
  };
}

/** Stored alerts for the selected chatbot, newest first. Refreshes every 15 seconds. */
export function useStoredAlerts(chatbot: ChatbotFilter, intervalMs = 15000) {
  const [alerts, setAlerts] = useState<IncidentEvent[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const response = await fetch(`${API_URL}/alerts?limit=200`);
        if (!response.ok) throw new Error(`Alerts API failed: ${response.status}`);
        const data: BackendAlert[] = await response.json();
        if (active) {
          setAlerts(data.map(toIncident).filter((a): a is IncidentEvent => a !== null));
          setError(null);
        }
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Could not load alerts");
      }
    };
    load();
    const id = window.setInterval(load, intervalMs);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [intervalMs]);

  return {
    alerts: alerts.filter((a) => chatbot === "all" || a.chatbot === chatbot),
    error,
  };
}
