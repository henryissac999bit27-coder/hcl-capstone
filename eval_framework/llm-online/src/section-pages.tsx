import { useEffect, useMemo, useState } from "react";
import { fetchRequests } from "./api";
import { changeLabel, computeStats, requestsInWindow, useLiveRequests } from "./live";
import { useStoredAlerts } from "./stored-alerts";
import { REVIEW_REASONS } from "./review";
import { COST_CONFIGURED, estimateCost } from "./cost";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  BarChart,
  Bar,
} from "recharts";
import type {
  IncidentEvent,
  IncidentType,
  RequestRecord,
  TimeWindow,
} from "./types";
import {
  Activity,
  AlertTriangle,
  ArrowDownWideNarrow,
  ArrowUpRight,
  BarChart3,
  CheckCircle2,
  CircleDollarSign,
  Clock3,
  Database,
  Fingerprint,
  Gauge,
  MessageSquareText,
  Search,
  ShieldAlert,
  ShieldCheck,
  ThumbsDown,
  ThumbsUp,
  Users,
  Zap,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { MetricCard, PageHeader, Panel, StatusBadge, formatCompact, formatPercent } from "./components";
import { useDashboard } from "./context";
import {
  ALERT_RULES,
  buildLiveSeries,
  CHATBOTS,
  getChatbotName,
  getIncidentMetric,
  getIncidentName,
  getTimeWindowLabel,
} from "./data";
import { AlertDetailDrawer, RequestDetailDrawer } from "./detail-drawer";
import {
  ErrorChart,
  FeedbackChart,
  FeedbackComparisonChart,
  LatencyChart,
  QualityChart,
  RequestsChart,
  TokenCostTrend,
  TokenUsageChart,
} from "./charts";

function formatScore(score: number | null): string {
  return score === null ? "N/A" : score.toFixed(2);
}

function isLowScore(score: number | null, threshold = 0.6): boolean {
  return score !== null && score < threshold;
}

function sortByLowestScore(a: RequestRecord, b: RequestRecord): number {
  const scoreA = Math.min(
    a.groundedness ?? Infinity,
    a.relevance ?? Infinity
  );

  const scoreB = Math.min(
    b.groundedness ?? Infinity,
    b.relevance ?? Infinity
  );

  return scoreA - scoreB;
}

function getPercentile(values: number[], percentile: number): number {
  if (values.length === 0) return 0;

  const sorted = [...values].sort((a, b) => a - b);
  const index = (percentile / 100) * (sorted.length - 1);
  const lower = Math.floor(index);
  const upper = Math.ceil(index);

  if (lower === upper) return sorted[lower];

  return (
    sorted[lower] +
    (sorted[upper] - sorted[lower]) * (index - lower)
  );
}

function buildPerformanceChartData(
  requests: RequestRecord[],
  timeWindow: TimeWindow
) {
  const duration: Record<TimeWindow, number> = {
    "1h": 60 * 60 * 1000,
    "24h": 24 * 60 * 60 * 1000,
    "7d": 7 * 24 * 60 * 60 * 1000,
    "1m": 30 * 24 * 60 * 60 * 1000,
  };

  const bucketSize: Record<TimeWindow, number> = {
    "1h": 5 * 60 * 1000,
    "24h": 60 * 60 * 1000,
    "7d": 6 * 60 * 60 * 1000,
    "1m": 24 * 60 * 60 * 1000,
  };

  const now = Date.now();
  const cutoff = now - duration[timeWindow];
  const grouped = new Map<number, RequestRecord[]>();

  requests.forEach((request) => {
    const timestamp = new Date(request.timestamp).getTime();

    if (
      Number.isNaN(timestamp) ||
      timestamp < cutoff ||
      timestamp > now ||
      request.latency <= 0
    ) {
      return;
    }

    const bucket =
      Math.floor(timestamp / bucketSize[timeWindow]) *
      bucketSize[timeWindow];

    const existing = grouped.get(bucket) ?? [];
    existing.push(request);
    grouped.set(bucket, existing);
  });

  return [...grouped.entries()]
    .sort(([a], [b]) => a - b)
    .map(([bucket, items]) => {
      const latencies = items.map((item) => item.latency);

      return {
        time: new Date(bucket).toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
          ...(timeWindow === "7d" || timeWindow === "1m"
            ? { day: "2-digit", month: "short" }
            : {}),
        }),
        requests: items.length,
        averageLatency:
          latencies.reduce((sum, value) => sum + value, 0) /
          latencies.length,
        p50: getPercentile(latencies, 50),
        p95: getPercentile(latencies, 95),
      };
    });
}

export function PerformancePage() {
  const { timeWindow, chatbot } = useDashboard();

  const [requests, setRequests] = useState<RequestRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function loadRequests() {
      try {
        const result = await fetchRequests();

        if (!cancelled) {
          setRequests(result);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Could not load performance data."
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadRequests();

    const interval = window.setInterval(loadRequests, 10000);

    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, []);

  const filteredRequests = useMemo(() => {
    const now = Date.now();

    const durations: Record<string, number> = {
      "1h": 60 * 60 * 1000,
      "24h": 24 * 60 * 60 * 1000,
      "7d": 7 * 24 * 60 * 60 * 1000,
      "1m": 30 * 24 * 60 * 60 * 1000,
    };

    const cutoff = now - durations[timeWindow];

    return requests.filter((request) => {
      const timestamp = new Date(request.timestamp).getTime();

      const matchesChatbot =
        chatbot === "all" || request.chatbot === chatbot;

      const matchesTime =
        !Number.isNaN(timestamp) && timestamp >= cutoff;

      return matchesChatbot && matchesTime;
    });
  }, [requests, chatbot, timeWindow]);

  const latencies = filteredRequests
    .map((request) => request.latency)
    .filter((latency) => Number.isFinite(latency) && latency > 0);

  const averageLatency =
    latencies.length > 0
      ? latencies.reduce((sum, value) => sum + value, 0) /
        latencies.length
      : 0;

  const p50 = getPercentile(latencies, 50);
  const p95 = getPercentile(latencies, 95);

  const successful = filteredRequests.filter(
    (request) => request.status === "Success"
  ).length;

  const failed = filteredRequests.filter(
    (request) => request.status === "Failed"
  ).length;

  const total = filteredRequests.length;

  const successRate = successful / Math.max(total, 1);
  const failureRate = failed / Math.max(total, 1);

  const bands = [
    {
      label: "Under 2 seconds",
      count: latencies.filter((value) => value < 2).length,
    },
    {
      label: "2–8 seconds",
      count: latencies.filter((value) => value >= 2 && value <= 8).length,
    },
    {
      label: "Over 8 seconds",
      count: latencies.filter((value) => value > 8).length,
    },
  ];

  const chartData = useMemo(
  () => buildPerformanceChartData(filteredRequests, timeWindow),
  [filteredRequests, timeWindow]
);

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader
        eyebrow="Response health"
        title="Performance & latency"
        description={`Actual recorded response times · ${getChatbotName(chatbot)} · ${getTimeWindowLabel(timeWindow)}`}
        action={
          <span className="inline-flex items-center gap-1.5 rounded-sm border border-observe-teal/25 bg-observe-teal/10 px-2.5 py-1.5 text-[10px] font-semibold text-observe-teal">
            <span className="status-dot" />
            Live backend data
          </span>
        }
      />

      {error && (
        <p className="rounded-md border border-observe-warning/30 bg-observe-warning/10 p-3 text-xs">
          Could not load performance data: {error}
        </p>
      )}

      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Average latency"
          value={loading ? "Loading..." : averageLatency.toFixed(2)}
          suffix="s"
          comparison={`${latencies.length} measured responses`}
          change="Actual average"
          direction="flat"
          trend="neutral"
          icon={Clock3}
          tone="blue"
        />

        <MetricCard
          label="P50 latency"
          value={loading ? "Loading..." : p50.toFixed(2)}
          suffix="s"
          comparison="50th percentile"
          change="Median response time"
          direction="flat"
          trend="neutral"
          icon={Activity}
          tone="violet"
        />

        <MetricCard
          label="P95 latency"
          value={loading ? "Loading..." : p95.toFixed(2)}
          suffix="s"
          comparison="95th percentile"
          change="Slow-response indicator"
          direction="flat"
          trend="neutral"
          icon={Gauge}
          tone="warning"
        />

        <MetricCard
          label="Successful responses"
          value={loading ? "Loading..." : formatPercent(successRate)}
          comparison={`${successful} successful · ${failed} failed`}
          change="Actual request outcomes"
          direction="flat"
          trend="neutral"
          icon={CheckCircle2}
          tone="teal"
        />
      </section>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">

<Panel
  title="Latency trend"
  description="Average, P50 and P95 latency per time bucket"
>
  {chartData.length === 0 ? (
    <p className="py-12 text-center text-xs text-muted-foreground">
      No latency data available for this time window.
    </p>
  ) : (
    <div className="h-[280px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis
            dataKey="time"
            tick={{ fontSize: 10 }}
            stroke="var(--muted-foreground)"
          />
          <YAxis
            tick={{ fontSize: 10 }}
            stroke="var(--muted-foreground)"
            unit="s"
          />
          <Tooltip />
          <Line
            type="monotone"
            dataKey="averageLatency"
            name="Average"
            stroke="#2563eb"
            strokeWidth={2}
            dot={true}
          />
          <Line
            type="monotone"
            dataKey="p50"
            name="P50"
            stroke="#8b5cf6"
            strokeWidth={2}
            dot={true}
          />
          <Line
            type="monotone"
            dataKey="p95"
            name="P95"
            stroke="#f59e0b"
            strokeWidth={2}
            dot={true}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )}
</Panel>

<Panel
  title="Request volume"
  description="Actual requests recorded in each time bucket"
>
  {chartData.length === 0 ? (
    <p className="py-12 text-center text-xs text-muted-foreground">
      No request data available for this time window.
    </p>
  ) : (
    <div className="h-[280px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={chartData}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis
            dataKey="time"
            tick={{ fontSize: 10 }}
            stroke="var(--muted-foreground)"
          />
          <YAxis
            allowDecimals={false}
            tick={{ fontSize: 10 }}
            stroke="var(--muted-foreground)"
          />
          <Tooltip />
          <Bar
            dataKey="requests"
            name="Requests"
            fill="#2563eb"
            radius={[4, 4, 0, 0]}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )}
</Panel>

        <Panel
          title="Latency summary"
          description="Calculated from individual recorded requests"
        >
          <div className="space-y-4 py-3">
            {[
              { label: "Average", value: averageLatency },
              { label: "P50", value: p50 },
              { label: "P95", value: p95 },
            ].map((item) => (
              <div
                key={item.label}
                className="flex items-center justify-between border-b border-border/70 pb-3"
              >
                <span className="text-xs text-muted-foreground">
                  {item.label}
                </span>
                <span className="text-sm font-semibold tabular-nums">
                  {loading ? "Loading..." : `${item.value.toFixed(2)} s`}
                </span>
              </div>
            ))}
          </div>
        </Panel>

        <Panel
          title="Response-time distribution"
          description="Requests grouped by measured latency"
        >
          <div className="space-y-5 py-3">
            {bands.map((band) => {
              const share = band.count / Math.max(latencies.length, 1);

              return (
                <div key={band.label}>
                  <div className="mb-2 flex justify-between text-xs">
                    <span>{band.label}</span>
                    <span className="tabular-nums text-muted-foreground">
                      {loading ? "—" : `${band.count} · ${formatPercent(share)}`}
                    </span>
                  </div>

                  <div className="h-2 overflow-hidden rounded-full bg-muted">
                    <div
                      className="h-full rounded-full bg-observe-blue"
                      style={{ width: `${share * 100}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </Panel>

        <Panel
          title="Request outcomes"
          description="Successful and failed recorded requests"
        >
          <div className="grid grid-cols-2 gap-4 py-4">
            <div>
              <p className="text-xs text-muted-foreground">Successful</p>
              <p className="mt-2 text-2xl font-semibold text-observe-positive">
                {loading ? "—" : successful}
              </p>
            </div>
            <div>
              <p className="text-xs text-muted-foreground">Failed</p>
              <p className="mt-2 text-2xl font-semibold text-observe-negative">
                {loading ? "—" : failed}
              </p>
            </div>
          </div>
          <div className="border-t border-border/70 pt-3 text-xs text-muted-foreground">
            Error rate: {loading ? "—" : formatPercent(failureRate)}
          </div>
        </Panel>

        <Panel
          title="Request volume"
          description="Recorded chatbot interactions in the selected time window"
        >
          <div className="py-5">
            <p className="text-3xl font-semibold tabular-nums">
              {loading ? "Loading..." : total.toLocaleString()}
            </p>
            <p className="mt-2 text-xs text-muted-foreground">
              Total recorded requests
            </p>
          </div>
        </Panel>
      </div>

      {!loading && total === 0 && (
        <p className="rounded-md border border-border bg-card p-4 text-center text-xs text-muted-foreground">
          No recorded requests found for this chatbot and time window.
        </p>
      )}

      <p className="text-xs text-muted-foreground">
        Metrics are calculated from recorded backend requests. Percentiles use
        the nearest interpolated position in the sorted latency values.
      </p>
    </div>
  );
}


export function TokenUsagePage() {
  const { timeWindow, chatbot } = useDashboard();

  const [requests, setRequests] = useState<RequestRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Fetch actual requests from the backend and refresh periodically.
  useEffect(() => {
    let active = true;

    const loadRequests = async () => {
      try {
        const data = await fetchRequests();

        if (active) {
          setRequests(data);
          setError(null);
        }
      } catch (err) {
        if (active) {
          setError(
            err instanceof Error ? err.message : "Unable to load token data."
          );
        }
      } finally {
        if (active) setLoading(false);
      }
    };

    loadRequests();
    const interval = window.setInterval(loadRequests, 5000);

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  const chartData = useMemo(() => {
    const durations = {
      "1h": 60 * 60 * 1000,
      "24h": 24 * 60 * 60 * 1000,
      "7d": 7 * 24 * 60 * 60 * 1000,
      "1m": 30 * 24 * 60 * 60 * 1000,
    };

    const bucketSizes = {
      "1h": 5 * 60 * 1000,
      "24h": 60 * 60 * 1000,
      "7d": 6 * 60 * 60 * 1000,
      "1m": 24 * 60 * 60 * 1000,
    };

    const now = Date.now();
    const cutoff = now - durations[timeWindow];

    const filtered = requests.filter((request) => {
      const timestamp = new Date(request.timestamp).getTime();

      return (
        (chatbot === "all" || request.chatbot === chatbot) &&
        !Number.isNaN(timestamp) &&
        timestamp >= cutoff &&
        timestamp <= now
      );
    });

    const grouped = new Map<
      number,
      { inputTokens: number; outputTokens: number; requests: number }
    >();

    filtered.forEach((request) => {
      const timestamp = new Date(request.timestamp).getTime();
      const bucket =
        Math.floor(timestamp / bucketSizes[timeWindow]) *
        bucketSizes[timeWindow];

      const current = grouped.get(bucket) ?? {
        inputTokens: 0,
        outputTokens: 0,
        requests: 0,
      };

      current.inputTokens += request.inputTokens;
      current.outputTokens += request.outputTokens;
      current.requests += 1;

      grouped.set(bucket, current);
    });

    const rows = [...grouped.entries()]
      .sort(([a], [b]) => a - b)
      .map(([bucket, values]) => ({
        label: new Date(bucket).toLocaleString([], {
          month: "short",
          day: "2-digit",
          hour: timeWindow === "1h" || timeWindow === "24h"
            ? "2-digit"
            : undefined,
          minute: timeWindow === "1h" || timeWindow === "24h"
            ? "2-digit"
            : undefined,
        }),
        ...values,
        totalTokens: values.inputTokens + values.outputTokens,
      }));

    return { filtered, rows };
  }, [requests, chatbot, timeWindow]);

  const totalInput = chartData.filtered.reduce(
    (sum, request) => sum + request.inputTokens,
    0
  );

  const totalOutput = chartData.filtered.reduce(
    (sum, request) => sum + request.outputTokens,
    0
  );

  const totalTokens = totalInput + totalOutput;
  const rows = chartData.rows.slice(-8).reverse();

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader
        eyebrow="Consumption"
        title="Token usage"
        description={`Actual prompt and completion tokens · ${getChatbotName(chatbot)} · ${getTimeWindowLabel(timeWindow)}`}
        action={
          <span className="rounded-sm border border-border bg-card px-2.5 py-1.5 text-[10px] text-muted-foreground">
            Live backend data
          </span>
        }
      />

      {error && (
        <p className="rounded-md border border-destructive/30 bg-destructive/5 p-3 text-xs text-destructive">
          {error}
        </p>
      )}

      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Total tokens"
          value={formatCompact(totalTokens)}
          comparison="Recorded requests"
          change="Actual data"
          direction="flat"
          trend="neutral"
          icon={Database}
          tone="blue"
        />
        <MetricCard
          label="Input tokens"
          value={formatCompact(totalInput)}
          comparison="Prompt volume"
          change="Actual data"
          direction="flat"
          trend="neutral"
          icon={ArrowDownWideNarrow}
          tone="violet"
        />
        <MetricCard
          label="Output tokens"
          value={formatCompact(totalOutput)}
          comparison="Completion volume"
          change="Actual data"
          direction="flat"
          trend="neutral"
          icon={Zap}
          tone="teal"
        />
        <MetricCard
          label="Estimated cost"
          value={COST_CONFIGURED ? "$" + (estimateCost(totalInput, totalOutput) ?? 0).toFixed(4) : "Not configured"}
          comparison={COST_CONFIGURED ? "From configured token rates" : "Set VITE_COST_INPUT_PER_1M / VITE_COST_OUTPUT_PER_1M"}
          change={COST_CONFIGURED ? "Estimated" : "Not calculated"}
          direction="flat"
          trend="neutral"
          icon={CircleDollarSign}
          tone="warning"
        />
      </section>

      {loading ? (
        <p className="py-8 text-center text-xs text-muted-foreground">
          Loading token usage...
        </p>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <Panel
              title="Input and output token volume"
              description="Actual token consumption per time bucket"
            >
              {chartData.rows.length === 0 ? (
                <p className="py-12 text-center text-xs text-muted-foreground">
                  No token data available for this time window.
                </p>
              ) : (
                <div className="h-[280px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData.rows}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Bar
                        dataKey="inputTokens"
                        name="Input tokens"
                        fill="#8b5cf6"
                      />
                      <Bar
                        dataKey="outputTokens"
                        name="Output tokens"
                        fill="#14b8a6"
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </Panel>

            <Panel
              title="Token consumption trend"
              description="Total input and output tokens over time"
            >
              {chartData.rows.length === 0 ? (
                <p className="py-12 text-center text-xs text-muted-foreground">
                  No token data available for this time window.
                </p>
              ) : (
                <div className="h-[280px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData.rows}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Line
                        type="monotone"
                        dataKey="totalTokens"
                        name="Total tokens"
                        stroke="#2563eb"
                        strokeWidth={2}
                        dot
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </Panel>
          </div>

          <Panel
            title="Recent token breakdown"
            description="Actual recorded requests grouped by time bucket"
          >
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>Bucket</TableHead>
                    <TableHead className="text-right">Requests</TableHead>
                    <TableHead className="text-right">Input tokens</TableHead>
                    <TableHead className="text-right">Output tokens</TableHead>
                    <TableHead className="text-right">Total tokens</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {rows.map((row) => (
                    <TableRow key={row.label}>
                      <TableCell className="whitespace-nowrap text-xs text-muted-foreground">
                        {row.label}
                      </TableCell>
                      <TableCell className="text-right text-xs">
                        {row.requests}
                      </TableCell>
                      <TableCell className="text-right text-xs tabular-nums">
                        {row.inputTokens.toLocaleString()}
                      </TableCell>
                      <TableCell className="text-right text-xs tabular-nums">
                        {row.outputTokens.toLocaleString()}
                      </TableCell>
                      <TableCell className="text-right text-xs font-semibold tabular-nums">
                        {row.totalTokens.toLocaleString()}
                      </TableCell>
                    </TableRow>
                  ))}

                  {rows.length === 0 && (
                    <TableRow>
                      <TableCell
                        colSpan={5}
                        className="h-24 text-center text-xs text-muted-foreground"
                      >
                        No recorded requests in this time window.
                      </TableCell>
                    </TableRow>
                  )}
                </TableBody>
              </Table>
            </div>
          </Panel>
        </>
      )}

      <p className="text-[10px] leading-5 text-muted-foreground">
        Token counts come from recorded backend requests. Estimated cost is
        calculated only when per-million-token rates are set in the frontend
        .env (self-hosted SLMs can leave them unset).
      </p>
    </div>
  );
}



export function FeedbackPage() {
  const { timeWindow, chatbot } = useDashboard();

  const [requests, setRequests] = useState<RequestRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [ratingFilter, setRatingFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<RequestRecord | null>(null);

  // Fetch actual feedback records and refresh every 5 seconds.
  useEffect(() => {
    let active = true;

    const loadRequests = async () => {
      try {
        const data = await fetchRequests();

        if (active) {
          setRequests(data);
          setError(null);
        }
      } catch (err) {
        if (active) {
          setError(
            err instanceof Error
              ? err.message
              : "Unable to load feedback records."
          );
        }
      } finally {
        if (active) setLoading(false);
      }
    };

    loadRequests();
    const interval = window.setInterval(loadRequests, 5000);

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  const durations = {
    "1h": 60 * 60 * 1000,
    "24h": 24 * 60 * 60 * 1000,
    "7d": 7 * 24 * 60 * 60 * 1000,
    "1m": 30 * 24 * 60 * 60 * 1000,
  };

  const cutoff = Date.now() - durations[timeWindow];

  const filteredRequests = requests.filter((request) => {
    const timestamp = new Date(request.timestamp).getTime();

    return (
      (chatbot === "all" || request.chatbot === chatbot) &&
      !Number.isNaN(timestamp) &&
      timestamp >= cutoff &&
      timestamp <= Date.now()
    );
  });

  const botFeedback = filteredRequests.filter(
    (request) => request.feedback !== null
  );

  const positive = botFeedback.filter(
    (request) => request.feedback === "up"
  ).length;

  const negative = botFeedback.filter(
    (request) => request.feedback === "down"
  ).length;

  const totalFeedback = positive + negative;
  const downRate =
    totalFeedback > 0 ? negative / totalFeedback : 0;

  const normalizedSearch = search.trim().toLowerCase();

  const logs = botFeedback
    .filter(
      (request) =>
        (ratingFilter === "all" || request.feedback === ratingFilter) &&
        (!normalizedSearch ||
          `${request.requestId} ${request.question} ${
            request.feedbackComment ?? ""
          }`
            .toLowerCase()
            .includes(normalizedSearch))
    )
    .sort(
      (a, b) =>
        new Date(b.timestamp).getTime() -
        new Date(a.timestamp).getTime()
    )
    .slice(0, 40);

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader
        eyebrow="User sentiment"
        title="Feedback analytics"
        description={`Actual user-submitted feedback · ${getChatbotName(chatbot)} · ${getTimeWindowLabel(timeWindow)}`}
        action={
          <span className="rounded-sm border border-border bg-card px-2.5 py-1.5 text-[10px] text-muted-foreground">
            Live backend data
          </span>
        }
      />

      {error && (
        <p className="rounded-md border border-destructive/30 bg-destructive/5 p-3 text-xs text-destructive">
          {error}
        </p>
      )}

      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Feedback received"
          value={totalFeedback.toLocaleString()}
          comparison="Actual recorded ratings"
          change="Backend data"
          direction="flat"
          trend="neutral"
          icon={MessageSquareText}
          tone="blue"
        />

        <MetricCard
          label="Thumbs-up"
          value={positive.toLocaleString()}
          comparison="Positive feedback"
          change="Actual data"
          direction="flat"
          trend="positive"
          icon={ThumbsUp}
          tone="teal"
        />

        <MetricCard
          label="Thumbs-down"
          value={negative.toLocaleString()}
          comparison="Negative feedback"
          change="Actual data"
          direction="flat"
          trend="neutral"
          icon={ThumbsDown}
          tone="negative"
        />

        <MetricCard
          label="Thumbs-down rate"
          value={
            totalFeedback > 0
              ? formatPercent(downRate)
              : "Not available"
          }
          comparison="Negative ratings / total ratings"
          change={totalFeedback > 0 ? "Actual data" : "No feedback yet"}
          direction="flat"
          trend="neutral"
          icon={AlertTriangle}
          tone="warning"
        />
      </section>

      <Panel
        title="Feedback summary"
        description="Ratings received from monitored chatbot interactions"
      >
        {loading ? (
          <p className="py-8 text-center text-xs text-muted-foreground">
            Loading feedback...
          </p>
        ) : totalFeedback === 0 ? (
          <div className="py-10 text-center">
            <MessageSquareText className="mx-auto mb-3 size-8 text-muted-foreground" />
            <p className="text-sm font-medium">
              No feedback has been collected yet.
            </p>
            <p className="mt-2 text-xs text-muted-foreground">
              Connect thumbs-up and thumbs-down submissions from the chatbot
              UI to the monitoring backend to populate this section.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div className="rounded-md border border-border p-4">
              <p className="text-xs text-muted-foreground">Positive feedback</p>
              <p className="mt-2 text-2xl font-semibold">{positive}</p>
            </div>
            <div className="rounded-md border border-border p-4">
              <p className="text-xs text-muted-foreground">Negative feedback</p>
              <p className="mt-2 text-2xl font-semibold">{negative}</p>
            </div>
          </div>
        )}
      </Panel>

      <Panel
        title="Feedback log"
        description="Actual feedback records accepted by the monitoring backend"
      >
        <div className="mb-4 flex flex-col gap-2 border-b border-border/70 pb-4 sm:flex-row sm:items-center">
          <div className="relative min-w-48 flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input
              aria-label="Search feedback"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search request or comment..."
              className="h-9 rounded-md pl-9 text-xs"
            />
          </div>

          <Select value={ratingFilter} onValueChange={setRatingFilter}>
            <SelectTrigger
              aria-label="Feedback rating filter"
              className="h-9 w-full rounded-md text-xs sm:w-40"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All ratings</SelectItem>
              <SelectItem value="up">Thumbs-up</SelectItem>
              <SelectItem value="down">Thumbs-down</SelectItem>
            </SelectContent>
          </Select>
        </div>

        {loading ? (
          <p className="py-8 text-center text-xs text-muted-foreground">
            Loading feedback records...
          </p>
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Timestamp</TableHead>
                  <TableHead>Request ID</TableHead>
                  <TableHead>Chatbot</TableHead>
                  <TableHead className="min-w-52">User question</TableHead>
                  <TableHead>Rating</TableHead>
                  <TableHead className="min-w-32">Comment</TableHead>
                </TableRow>
              </TableHeader>

              <TableBody>
                {logs.map((request) => (
                  <TableRow
                    key={request.requestId}
                    role="button"
                    tabIndex={0}
                    className="table-row-interactive"
                    onClick={() => setSelected(request)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        setSelected(request);
                      }
                    }}
                  >
                    <TableCell className="whitespace-nowrap text-[11px] text-muted-foreground">
                      {request.timeLabel}
                    </TableCell>
                    <TableCell className="whitespace-nowrap font-mono text-[10px] text-primary">
                      {request.requestId}
                    </TableCell>
                    <TableCell className="whitespace-nowrap text-xs">
                      {CHATBOTS.find(
                        (item) => item.id === request.chatbot
                      )?.shortName}
                    </TableCell>
                    <TableCell>
                      <p className="max-w-72 truncate text-xs">
                        {request.question}
                      </p>
                    </TableCell>
                    <TableCell>
                      {request.feedback === "up" ? (
                        <span className="inline-flex items-center gap-1.5 text-xs font-medium text-observe-positive">
                          <ThumbsUp className="size-3.5" />
                          Thumbs-up
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 text-xs font-medium text-observe-negative">
                          <ThumbsDown className="size-3.5" />
                          Thumbs-down
                        </span>
                      )}
                    </TableCell>
                    <TableCell className="max-w-48 truncate text-xs text-muted-foreground">
                      {request.feedbackComment ?? "—"}
                    </TableCell>
                  </TableRow>
                ))}

                {!logs.length && (
                  <TableRow>
                    <TableCell
                      colSpan={6}
                      className="h-24 text-center text-xs text-muted-foreground"
                    >
                      No feedback records match these filters.
                    </TableCell>
                  </TableRow>
                )}
              </TableBody>
            </Table>
          </div>
        )}
      </Panel>

      <RequestDetailDrawer
        request={selected}
        onClose={() => setSelected(null)}
      />
    </div>
  );
}


export function QualityPage() {
  const { timeWindow, chatbot } = useDashboard();
  const [selected, setSelected] = useState<RequestRecord | null>(null);
  const { requests: liveRequests } = useLiveRequests();
  const series = useMemo(
    () => buildLiveSeries(liveRequests, timeWindow, chatbot),
    [liveRequests, timeWindow, chatbot],
  );
  const current = useMemo(() => computeStats(requestsInWindow(liveRequests, timeWindow, chatbot)), [liveRequests, timeWindow, chatbot]);
  const previous = useMemo(() => computeStats(requestsInWindow(liveRequests, timeWindow, chatbot, 1)), [liveRequests, timeWindow, chatbot]);
  const score = (value: number | null) => (value === null ? "n/a" : value.toFixed(2));
  const pct = (count: number) => (current.requests ? formatPercent(count / current.requests) : "—");
  // Quality view: the lowest judge-scored answers (spec: "lowest-scoring answers").
  // The Review requests page is the full human queue (safety, failures, feedback, latency).
  const candidates = requestsInWindow(liveRequests, timeWindow, chatbot)
    .filter((request) => request.relevance !== null || request.groundedness !== null || request.emptyRetrieval || request.notFound)
    .sort(sortByLowestScore)
    .slice(0, 16);
  const qualityNote = (request: RequestRecord) => {
    if (request.emptyRetrieval || request.notFound) return "Empty retrieval / not found";
    if (isLowScore(request.groundedness, 0.65)) return "Low groundedness";
    if (isLowScore(request.relevance, 0.65)) return "Low answer relevance";
    if (request.hallucinationRisk !== null && request.hallucinationRisk > 0.5) return "High hallucination risk";
    return "OK";
  };
  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader eyebrow="Reference-free checks" title="Quality monitoring" description={`Reference-free quality and safety signals from live requests · ${getChatbotName(chatbot)} · ${getTimeWindowLabel(timeWindow)}`} action={<span className="inline-flex items-center gap-1.5 rounded-sm border border-observe-violet/20 bg-observe-violet/10 px-2.5 py-1.5 text-[10px] font-semibold text-observe-violet"><Fingerprint className="size-3.5" />{current.scored} of {current.requests} scored by LLM judge</span>} />
      <div className="rounded-md border border-observe-blue/20 bg-observe-blue/5 px-4 py-3 text-xs leading-5 text-foreground"><ShieldAlert className="mr-2 inline size-3.5 text-observe-blue" />Scores come from the LLM judge (Azure gpt-5-mini) on each live request. They do not compare answers with golden answers, so they do not replace offline evaluation. Groundedness, context relevance and hallucination risk need retrieved contexts and show n/a for chatbots that return none.</div>
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Avg. groundedness" value={score(current.avgGroundedness)} comparison="judge score, 0–1" change={changeLabel(current.avgGroundedness, previous.avgGroundedness)} icon={ShieldCheck} tone="blue" />
        <MetricCard label="Answer relevance" value={score(current.avgRelevance)} comparison="judge score, 0–1" change={changeLabel(current.avgRelevance, previous.avgRelevance)} icon={MessageSquareText} tone="teal" />
        <MetricCard label="Context relevance" value={score(current.avgContextRelevance)} comparison="retrieval quality" change={changeLabel(current.avgContextRelevance, previous.avgContextRelevance)} icon={Database} tone="violet" />
        <MetricCard label="Hallucination risk" value={score(current.avgHallucinationRisk)} comparison="lower is better" change={changeLabel(current.avgHallucinationRisk, previous.avgHallucinationRisk)} icon={AlertTriangle} tone="warning" />
        <MetricCard label="Empty retrieval / not found" value={current.notFound.toLocaleString()} comparison={`${current.requests.toLocaleString()} requests`} change={pct(current.notFound)} icon={Search} tone="warning" />
        <MetricCard label="Refused responses" value={current.refused.toLocaleString()} comparison="refusal-style answers" change={current.refusalRate === null ? "—" : formatPercent(current.refusalRate)} icon={ShieldAlert} tone="violet" />
        <MetricCard label="Suspicious input patterns" value={current.suspicious.toLocaleString()} comparison="prompt-injection / jailbreak patterns" change={pct(current.suspicious)} icon={ShieldAlert} tone="negative" />
        <MetricCard label="Personal data in answers" value={current.personalData.toLocaleString()} comparison="emails / phone numbers (masked)" change={pct(current.personalData)} icon={Fingerprint} tone="negative" />
      </section>
      <Panel title="Quality score trend" description="Average groundedness and answer relevance per bucket, on a 0–1 scale (empty buckets show 0)"><QualityChart data={series} /></Panel>
      <Panel title="Lowest-scoring answers" description="Answers ranked by LLM-judge score (lowest first), plus empty-retrieval and not-found answers. Safety, failures and feedback are handled on Review requests.">
        <div className="overflow-x-auto"><Table><TableHeader><TableRow className="hover:bg-transparent"><TableHead>Timestamp</TableHead><TableHead>Chatbot</TableHead><TableHead className="min-w-56">User question</TableHead><TableHead>Groundedness</TableHead><TableHead>Relevance</TableHead><TableHead>Quality note</TableHead><TableHead>Review status</TableHead></TableRow></TableHeader><TableBody>{candidates.map((request) => <TableRow key={request.requestId} role="button" tabIndex={0} className="table-row-interactive" onClick={() => setSelected(request)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); setSelected(request); } }}><TableCell className="whitespace-nowrap text-[11px] text-muted-foreground">{request.timeLabel}</TableCell><TableCell className="whitespace-nowrap text-xs">{CHATBOTS.find((item) => item.id === request.chatbot)?.shortName}</TableCell><TableCell><p className="max-w-80 truncate text-xs">{request.question}</p></TableCell><TableCell
  className={
    isLowScore(request.groundedness)
      ? "font-semibold text-observe-negative"
      : "text-xs tabular-nums"
  }
>
  {formatScore(request.groundedness)}
</TableCell>

<TableCell className="text-xs tabular-nums">
  {formatScore(request.relevance)}
</TableCell><TableCell className={qualityNote(request) === "OK" ? "max-w-48 truncate text-xs text-muted-foreground" : "max-w-48 truncate text-xs font-medium text-observe-negative"}>{qualityNote(request)}</TableCell><TableCell><StatusBadge status={request.reviewStatus} /></TableCell></TableRow>)}{!candidates.length ? <TableRow><TableCell colSpan={7} className="h-24 text-center text-xs text-muted-foreground">No judge-scored answers in this view.</TableCell></TableRow> : null}</TableBody></Table></div>
      </Panel>
      <RequestDetailDrawer request={selected} onClose={() => setSelected(null)} />
    </div>
  );
}

export function AlertsPage() {
  const { chatbot } = useDashboard();
  const { alerts: allVisibleIncidents } = useStoredAlerts(chatbot);
  const [selected, setSelected] = useState<IncidentEvent | null>(null);
  const incidentTypeByRule: Record<string, IncidentType> = {
    "slow-responses": "latency",
    "error-burst": "errors",
    "unhappy-users": "feedback",
    "quality-drop": "groundedness",
    "usage-spike": "tokens",
    "attack-attempts": "safety",
    "statistical-anomaly": "latency",
  };
  const openRule = (ruleId: string) => {
    const type = incidentTypeByRule[ruleId] ?? "latency";
    const rule = ALERT_RULES.find((item) => item.id === ruleId);
    setSelected({ id: `rule-${ruleId}`, type, timestamp: "Rule configuration", chatbot, severity: rule?.severity ?? "Information", source: "baseline", ruleId, ruleName: rule?.name, metric: rule ? `${rule.description} · minimum sample ${rule.sample}` : undefined });
  };
  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader eyebrow="Threshold monitoring" title="Errors & alerts" description="Rules from backend/alert_rules.yaml, checked by the backend every minute. Each rule needs a minimum sample and has a cooldown." action={<span className="inline-flex items-center gap-1.5 rounded-sm border border-observe-warning/25 bg-observe-warning/10 px-2.5 py-1.5 text-[10px] font-semibold text-foreground"><AlertTriangle className="size-3.5 text-observe-warning" />{allVisibleIncidents.length} total alerts</span>} />
      <section className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
        {ALERT_RULES.map((rule) => <Panel key={rule.id} title={rule.name} description={rule.description} action={<StatusBadge status={rule.severity} />}>
          <div className="flex items-end justify-between gap-3"><div><p className="text-[10px] font-semibold uppercase tracking-wide text-muted-foreground">Trigger</p><p className="mt-1 text-sm font-semibold text-foreground">{rule.threshold}</p></div><Button type="button" variant="ghost" size="sm" className="h-8 shrink-0 rounded-md px-2 text-xs" onClick={() => openRule(rule.id)}>Details <ArrowUpRight className="size-3.5" /></Button></div>
          <div className="mt-4 grid grid-cols-2 gap-2 border-t border-border/70 pt-3"><div><p className="text-[10px] text-muted-foreground">Minimum sample</p><p className="mt-1 text-xs font-medium text-foreground">{rule.sample}</p></div><div><p className="text-[10px] text-muted-foreground">Cooldown</p><p className="mt-1 text-xs font-medium text-foreground">{rule.cooldown}</p></div></div>
        </Panel>)}
      </section>
      <Panel title="Alert history" description="Alerts stored by the backend for the selected chatbot, newest first">
        <div className="overflow-x-auto"><Table><TableHeader><TableRow className="hover:bg-transparent"><TableHead>Timestamp</TableHead><TableHead>Alert name</TableHead><TableHead>Chatbot</TableHead><TableHead>Severity</TableHead><TableHead className="min-w-48">Triggered metric</TableHead><TableHead>Threshold</TableHead><TableHead>Status</TableHead></TableRow></TableHeader><TableBody>{allVisibleIncidents.map((incident) => <TableRow key={incident.id} role="button" tabIndex={0} className="table-row-interactive" onClick={() => setSelected(incident)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); setSelected(incident); } }}><TableCell className="whitespace-nowrap text-[11px] text-muted-foreground">{incident.timestamp}</TableCell><TableCell className="whitespace-nowrap text-xs font-semibold">{incident.ruleName ?? getIncidentName(incident.type)}</TableCell><TableCell className="whitespace-nowrap text-xs">{getChatbotName(incident.chatbot)}</TableCell><TableCell><StatusBadge status={incident.severity} /></TableCell><TableCell className="text-xs text-muted-foreground">{incident.metric ?? getIncidentMetric(incident.type)}</TableCell><TableCell className="whitespace-nowrap text-xs font-mono">{ALERT_RULES.find((rule) => rule.id === incident.ruleId)?.threshold ?? thresholdFor(incident.type)}</TableCell><TableCell><span className={incident.status === "Active" ? "text-xs font-medium text-observe-negative" : "text-xs text-muted-foreground"}>{incident.status ?? "Active"}</span></TableCell></TableRow>)}{!allVisibleIncidents.length ? <TableRow><TableCell colSpan={7} className="h-24 text-center text-xs text-muted-foreground">No alerts have fired for this chatbot yet.</TableCell></TableRow> : null}</TableBody></Table></div>
      </Panel>
      <div className="rounded-md border border-border bg-card p-4 text-xs leading-5 text-muted-foreground"><ShieldAlert className="mr-2 inline size-3.5 text-observe-blue" />An alert stays Active while its condition holds and becomes Resolved when it clears. After firing, the same rule stays quiet for its cooldown. To change a threshold, edit backend/alert_rules.yaml; it takes effect at the next check (no restart needed).</div>
      <AlertDetailDrawer incident={selected} onClose={() => setSelected(null)} />
    </div>
  );
}

function thresholdFor(type: IncidentType): string {
  const thresholds: Record<IncidentType, string> = { latency: "p95 > 15s", feedback: "Downvotes > 30%", groundedness: "Groundedness −15%", tokens: "> 2× baseline", errors: "Errors > 5%", safety: "> 8 patterns / hr" };
  return thresholds[type];
}

export function ReviewRequestsPage() {
  const { chatbot } = useDashboard();
  const [search, setSearch] = useState("");
  const [reasonFilter, setReasonFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("open");
  const [selected, setSelected] = useState<RequestRecord | null>(null);
  const { requests, reload } = useLiveRequests();

  const normalizedSearch = search.trim().toLowerCase();

  // Review reasons are computed once in api.ts (see review.ts).
  const visibleRequests = requests.filter(
    (request) =>
      request.reviewReason !== null &&
      (chatbot === "all" || request.chatbot === chatbot),
  );

  const reviewRequests = visibleRequests
    .filter(
      (request) =>
        (statusFilter === "all" ||
          (statusFilter === "open" ? request.reviewStatus !== "Resolved" : request.reviewStatus === statusFilter)) &&
        (reasonFilter === "all" || request.reviewReason === reasonFilter) &&
        (!normalizedSearch ||
          `${request.question} ${request.answer} ${request.requestId} ${request.reviewReason}`
            .toLowerCase()
            .includes(normalizedSearch)),
    )
    .sort(sortByLowestScore);

  // Summary counts cover unresolved requests, independent of search and reason filters.
  const open = visibleRequests.filter((request) => request.reviewStatus !== "Resolved");
  const counts = {
    lowScore: open.filter((request) => request.reviewReason === "Low judge score").length,
    negative: open.filter((request) => request.feedback === "down").length,
    suspicious: open.filter((request) => request.suspiciousInput).length,
    refused: open.filter((request) => request.refused).length,
    empty: open.filter((request) => request.emptyRetrieval || request.notFound).length,
    slow: open.filter((request) => request.reviewReason === "Unusually high latency").length,
  };

  const reasons = REVIEW_REASONS;

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader eyebrow="Human-in-the-loop" title="Review requests" description="Prioritize responses that need a closer look across quality, feedback, safety signals, retrieval, and latency." action={<span className="rounded-sm border border-border bg-card px-2.5 py-1.5 text-[10px] text-muted-foreground">{reviewRequests.filter((request) => request.reviewStatus !== "Resolved").length} pending in view</span>} />
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
        <ReviewCount label="Low score" value={counts.lowScore} icon={Gauge} tone="violet" />
        <ReviewCount label="Thumbs-down" value={counts.negative} icon={ThumbsDown} tone="negative" />
        <ReviewCount label="Suspicious input" value={counts.suspicious} icon={ShieldAlert} tone="warning" />
        <ReviewCount label="Refused" value={counts.refused} icon={ShieldCheck} tone="violet" />
        <ReviewCount label="Empty retrieval" value={counts.empty} icon={Database} tone="blue" />
        <ReviewCount label="High latency" value={counts.slow} icon={Clock3} tone="teal" />
      </section>
      <Panel title="Human review queue" description="Select a request to inspect the question, evidence, answer, scores, and current status">
        <div className="mb-4 flex flex-col gap-2 border-b border-border/70 pb-4 sm:flex-row">
          <div className="relative min-w-48 flex-1"><Search className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" /><Input aria-label="Search review requests" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search question, answer, request ID…" className="h-9 rounded-md pl-9 text-xs" /></div>
          <Select value={statusFilter} onValueChange={setStatusFilter}><SelectTrigger aria-label="Review status filter" className="h-9 w-full rounded-md text-xs sm:w-44"><SelectValue /></SelectTrigger><SelectContent><SelectItem value="open">Open (not resolved)</SelectItem><SelectItem value="Needs review">Needs review</SelectItem><SelectItem value="In review">In review</SelectItem><SelectItem value="Resolved">Resolved</SelectItem><SelectItem value="all">All statuses</SelectItem></SelectContent></Select>
          <Select value={reasonFilter} onValueChange={setReasonFilter}><SelectTrigger aria-label="Review reason filter" className="h-9 w-full rounded-md text-xs sm:w-56"><SelectValue /></SelectTrigger><SelectContent><SelectItem value="all">All review reasons</SelectItem>{reasons.map((reason) => <SelectItem key={reason} value={reason}>{reason}</SelectItem>)}</SelectContent></Select>
        </div>
        <div className="overflow-x-auto"><Table><TableHeader><TableRow className="hover:bg-transparent"><TableHead>Timestamp</TableHead><TableHead>Chatbot</TableHead><TableHead className="min-w-52">Question</TableHead><TableHead className="min-w-44">Answer preview</TableHead><TableHead>Groundedness</TableHead><TableHead>Relevance</TableHead><TableHead>Feedback</TableHead><TableHead className="min-w-40">Reason for review</TableHead><TableHead>Status</TableHead></TableRow></TableHeader><TableBody>{reviewRequests.slice(0, 40).map((request) => <TableRow key={request.requestId} role="button" tabIndex={0} className="table-row-interactive" onClick={() => setSelected(request)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); setSelected(request); } }}><TableCell className="whitespace-nowrap text-[11px] text-muted-foreground">{request.timeLabel}</TableCell><TableCell className="whitespace-nowrap text-xs">{CHATBOTS.find((item) => item.id === request.chatbot)?.shortName}</TableCell><TableCell><p className="max-w-64 truncate text-xs">{request.question}</p></TableCell><TableCell><p className="max-w-56 truncate text-xs text-muted-foreground">{request.answer}</p></TableCell><TableCell
  className={
    isLowScore(request.groundedness)
      ? "font-semibold text-observe-negative"
      : "text-xs tabular-nums"
  }
>
  {formatScore(request.groundedness)}
</TableCell>

<TableCell className="text-xs tabular-nums">
  {formatScore(request.relevance)}
</TableCell><TableCell className="text-xs">{request.feedback === "down" ? <span className="inline-flex items-center gap-1 text-observe-negative"><ThumbsDown className="size-3" />Down</span> : request.feedback === "up" ? <span className="inline-flex items-center gap-1 text-observe-positive"><ThumbsUp className="size-3" />Up</span> : <span className="text-muted-foreground">—</span>}</TableCell><TableCell className="text-xs text-muted-foreground">{request.reviewReason}</TableCell><TableCell><StatusBadge status={request.reviewStatus} /></TableCell></TableRow>)}{!reviewRequests.length ? <TableRow><TableCell colSpan={9} className="h-24 text-center text-xs text-muted-foreground">No review requests match these filters.</TableCell></TableRow> : null}</TableBody></Table></div>
      </Panel>
      <RequestDetailDrawer request={selected} onClose={() => setSelected(null)} onUpdated={reload} />
    </div>
  );
}

function ReviewCount({ label, value, icon: Icon, tone }: { label: string; value: number; icon: typeof AlertTriangle; tone: "violet" | "negative" | "warning" | "blue" | "teal" }) {
  return <div className="flex min-w-0 items-center gap-3 rounded-md border border-border bg-card p-3 shadow-sm"><span className={`metric-icon metric-icon-${tone}`}><Icon className="size-4" /></span><div className="min-w-0"><p className="truncate text-[10px] text-muted-foreground">{label}</p><p className="mt-0.5 text-lg font-semibold tabular-nums text-foreground">{value}</p></div></div>;
}