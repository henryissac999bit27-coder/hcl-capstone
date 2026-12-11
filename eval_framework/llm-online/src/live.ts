import { useEffect, useState } from "react";

import { fetchRequests } from "./api";
import { estimateCost } from "./cost";
import { ALERT_RULES } from "./data";
import type { ChatbotFilter, IncidentEvent, IncidentType, RequestRecord, TimeWindow } from "./types";

// ---------------------------------------------------------------------------
// Polling hook: one place that loads live request records from the backend.
// ---------------------------------------------------------------------------

export function useLiveRequests(intervalMs = 5000) {
  const [requests, setRequests] = useState<RequestRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [version, setVersion] = useState(0);

  useEffect(() => {
    let active = true;

    const load = async () => {
      try {
        const data = await fetchRequests();
        if (active) {
          setRequests(data);
          setError(null);
        }
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Could not load requests");
      } finally {
        if (active) setLoading(false);
      }
    };

    load();
    const interval = window.setInterval(load, intervalMs);

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, [intervalMs, version]);

  return { requests, loading, error, reload: () => setVersion((v) => v + 1) };
}

// ---------------------------------------------------------------------------
// Time windows
// ---------------------------------------------------------------------------

export const WINDOW_MS: Record<TimeWindow, number> = {
  "1h": 60 * 60 * 1000,
  "24h": 24 * 60 * 60 * 1000,
  "7d": 7 * 24 * 60 * 60 * 1000,
  "1m": 30 * 24 * 60 * 60 * 1000,
};

/** Requests for the selected chatbot in the current window (offset 0) or the one before it (offset 1). */
export function requestsInWindow(
  requests: RequestRecord[],
  window: TimeWindow,
  chatbot: ChatbotFilter,
  offset = 0,
): RequestRecord[] {
  const end = Date.now() - offset * WINDOW_MS[window];
  const start = end - WINDOW_MS[window];

  return requests.filter((request) => {
    const time = new Date(request.timestamp).getTime();
    return (
      Number.isFinite(time) &&
      time > start &&
      time <= end &&
      (chatbot === "all" || request.chatbot === chatbot)
    );
  });
}

// ---------------------------------------------------------------------------
// Summary statistics used by KPI cards
// ---------------------------------------------------------------------------

export interface WindowStats {
  requests: number;
  failed: number;
  errorRate: number | null;
  avgLatency: number | null;
  p95Latency: number | null;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  thumbsUp: number;
  thumbsDown: number;
  thumbsDownRate: number | null;
  refused: number;
  refusalRate: number | null;
  notFound: number;
  suspicious: number;
  personalData: number;
  avgGroundedness: number | null;
  avgRelevance: number | null;
  avgContextRelevance: number | null;
  avgHallucinationRisk: number | null;
  scored: number;
  cost: number | null;
}

function average(values: (number | null)[]): number | null {
  const valid = values.filter((v): v is number => v !== null && Number.isFinite(v));
  return valid.length ? valid.reduce((sum, v) => sum + v, 0) / valid.length : null;
}

export function percentile(values: number[], p: number): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(Math.ceil(sorted.length * p) - 1, sorted.length - 1)] ?? null;
}

export function computeStats(requests: RequestRecord[]): WindowStats {
  const n = requests.length;
  const failed = requests.filter((r) => r.status === "Failed").length;
  const latencies = requests.map((r) => r.latency).filter((v) => Number.isFinite(v) && v > 0);
  const inputTokens = requests.reduce((sum, r) => sum + r.inputTokens, 0);
  const outputTokens = requests.reduce((sum, r) => sum + r.outputTokens, 0);
  const thumbsUp = requests.filter((r) => r.feedback === "up").length;
  const thumbsDown = requests.filter((r) => r.feedback === "down").length;
  const votes = thumbsUp + thumbsDown;
  const answered = requests.filter((r) => r.status === "Success");
  const refused = answered.filter((r) => r.refused).length;

  return {
    requests: n,
    failed,
    errorRate: n ? failed / n : null,
    avgLatency: average(latencies),
    p95Latency: percentile(latencies, 0.95),
    inputTokens,
    outputTokens,
    totalTokens: inputTokens + outputTokens,
    thumbsUp,
    thumbsDown,
    thumbsDownRate: votes ? thumbsDown / votes : null,
    refused,
    refusalRate: answered.length ? refused / answered.length : null,
    notFound: answered.filter((r) => r.emptyRetrieval || r.notFound).length,
    suspicious: requests.filter((r) => r.suspiciousInput).length,
    personalData: requests.filter((r) => r.personalDataDetected).length,
    avgGroundedness: average(requests.map((r) => r.groundedness)),
    avgRelevance: average(requests.map((r) => r.relevance)),
    avgContextRelevance: average(requests.map((r) => r.contextRelevance)),
    avgHallucinationRisk: average(requests.map((r) => r.hallucinationRisk)),
    scored: requests.filter((r) => r.relevance !== null || r.groundedness !== null).length,
    cost: estimateCost(inputTokens, outputTokens),
  };
}

/** "▲ 12% vs prev." style label comparing the current value with the previous window. */
export function changeLabel(current: number | null, previous: number | null): string {
  if (current === null || previous === null) return "No previous data";
  if (previous === 0) return current === 0 ? "No change vs prev." : "New vs prev.";
  const change = ((current - previous) / Math.abs(previous)) * 100;
  if (Math.abs(change) < 0.05) return "No change vs prev.";
  return `${change > 0 ? "▲" : "▼"} ${Math.abs(change).toFixed(1)}% vs prev.`;
}

// ---------------------------------------------------------------------------
// Live alert rules (evaluated on the browser from live requests)
// ---------------------------------------------------------------------------


export function detectLiveAlerts(
  requests: RequestRecord[],
  chatbot: ChatbotFilter,
): IncidentEvent[] {
  const now = Date.now();
  const minute = 60 * 1000;
  const hour = 60 * minute;

  const filtered = requests
    .filter((r) => chatbot === "all" || r.chatbot === chatbot)
    .map((r) => ({
      ...r,
      time: new Date(r.timestamp).getTime(),
    }))
    .filter((r) => Number.isFinite(r.time));

  const recent = (duration: number) =>
    filtered.filter((r) => r.time >= now - duration && r.time <= now);

  const current15m = recent(15 * minute);
  const current1h = recent(hour);
  const current24h = recent(24 * hour);
  const previous24h = filtered.filter(
    (r) => r.time >= now - 48 * hour && r.time < now - 24 * hour,
  );

  const alerts: IncidentEvent[] = [];

  const addAlert = (
    ruleId: string,
    type: IncidentType,
    metric: string,
  ) => {
    const rule = ALERT_RULES.find((item) => item.id === ruleId);
    if (!rule) return;

    const latest = [...filtered].sort((a, b) => b.time - a.time)[0];
    const eventTime = latest
      ? new Date(latest.time).toLocaleString()
      : new Date(now).toLocaleString();

    alerts.push({
      id: `live-${ruleId}-${chatbot}`,
      type,
      timestamp: eventTime,
      chatbot: chatbot as IncidentEvent["chatbot"],
      severity: rule.severity,
      source: "live",
      ruleId,
      ruleName: rule.name,
      metric,
    });
  };

  // 1. Slow responses: p95 latency > 15 seconds.
  if (current15m.length >= 30) {
    const sorted = current15m.map((r) => r.latency).sort((a, b) => a - b);
    const p95 = sorted[Math.ceil(sorted.length * 0.95) - 1];

    if (p95 > 15) {
      addAlert(
        "slow-responses",
        "latency",
        `p95 latency is ${p95.toFixed(2)} seconds across ${sorted.length} requests (threshold: 15 seconds).`,
      );
    }
  }

  // 2. Error burst: failed requests > 5%.
  if (current15m.length >= 50) {
    const failed = current15m.filter((r) => r.status === "Failed").length;
    const percentage = (failed / current15m.length) * 100;

    if (percentage > 5) {
      addAlert(
        "error-burst",
        "errors",
        `${failed} of ${current15m.length} requests failed (${percentage.toFixed(1)}%).`,
      );
    }
  }

  // 3. Unhappy users: downvotes > 30%.
  const votes = current1h.filter((r) => r.feedback !== null);
  if (votes.length >= 10) {
    const downvotes = votes.filter((r) => r.feedback === "down").length;
    const percentage = (downvotes / votes.length) * 100;

    if (percentage > 30) {
      addAlert(
        "unhappy-users",
        "feedback",
        `${downvotes} of ${votes.length} feedback votes were negative (${percentage.toFixed(1)}%).`,
      );
    }
  }

  // 4. Quality drop: groundedness falls by more than 15%.
  const currentScores = current24h
    .map((r) => r.groundedness)
    .filter((v): v is number => v !== null);

  const previousScores = previous24h
    .map((r) => r.groundedness)
    .filter((v): v is number => v !== null);

  if (currentScores.length >= 25 && previousScores.length >= 25) {
    const currentAvg =
      currentScores.reduce((sum, v) => sum + v, 0) / currentScores.length;
    const previousAvg =
      previousScores.reduce((sum, v) => sum + v, 0) / previousScores.length;

    if (previousAvg > 0 && (previousAvg - currentAvg) / previousAvg > 0.15) {
      addAlert(
        "quality-drop",
        "groundedness",
        `Average groundedness fell from ${(previousAvg * 100).toFixed(1)}% to ${(currentAvg * 100).toFixed(1)}%.`,
      );
    }
  }

  // 5. Usage spike: latest hour exceeds 2x the previous hourly baseline.
  const previousUsage = previous24h;
  if (current1h.length >= 100 && previousUsage.length > 0) {
    const currentTokens = current1h.reduce(
      (sum, r) => sum + r.inputTokens + r.outputTokens,
      0,
    );

    const previousTokens = previousUsage.reduce(
      (sum, r) => sum + r.inputTokens + r.outputTokens,
      0,
    );

    const hourlyBaseline = previousTokens / 24;

    if (hourlyBaseline > 0 && currentTokens > 2 * hourlyBaseline) {
      addAlert(
        "usage-spike",
        "tokens",
        `Latest-hour token usage is ${currentTokens.toLocaleString()}, more than twice the previous hourly baseline of ${Math.round(hourlyBaseline).toLocaleString()}.`,
      );
    }
  }

  // 6. Attack attempts: more than 8 suspicious prompts in one hour.
  const suspicious = current1h.filter((r) => r.suspiciousInput).length;

  if (suspicious > 8) {
    addAlert(
      "attack-attempts",
      "safety",
      `${suspicious} suspicious prompts detected in the last hour (threshold: 8).`,
    );
  }

  // 7. Statistical anomaly: latest-hour average latency > 3 standard deviations.
  if (previous24h.length >= 100 && current1h.length > 0) {
    const baseline = previous24h.map((r) => r.latency);
    const mean = baseline.reduce((sum, v) => sum + v, 0) / baseline.length;

    const variance =
      baseline.reduce((sum, v) => sum + (v - mean) ** 2, 0) /
      baseline.length;

    const standardDeviation = Math.sqrt(variance);
    const currentAverage =
      current1h.reduce((sum, r) => sum + r.latency, 0) / current1h.length;

    if (
      standardDeviation > 0 &&
      currentAverage > mean + 3 * standardDeviation
    ) {
      addAlert(
        "statistical-anomaly",
        "latency",
        `Average latency is ${currentAverage.toFixed(2)} seconds, more than 3 standard deviations above the baseline.`,
      );
    }
  }

  return alerts;
}
