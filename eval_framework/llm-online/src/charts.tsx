import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { ChartTooltip, formatCompact } from "./components";
import type { MetricPoint } from "./types";

const axisTick = { fill: "var(--color-muted-foreground)", fontSize: 10 };
const axisStroke = "var(--color-border)";

function ChartGrid() {
  return <CartesianGrid vertical={false} stroke="var(--color-border)" strokeDasharray="3 4" />;
}

function ChartAxes({ valueFormatter }: { valueFormatter?: (value: number) => string }) {
  return (
    <>
      <XAxis dataKey="label" tick={axisTick} tickLine={false} axisLine={{ stroke: axisStroke }} tickMargin={8} interval="preserveStartEnd" minTickGap={26} />
      <YAxis tick={axisTick} tickLine={false} axisLine={false} width={45} tickFormatter={(value: number) => valueFormatter ? valueFormatter(value) : formatCompact(value)} />
    </>
  );
}

export function LatencyChart({ data }: { data: MetricPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={224}>
      <LineChart data={data} margin={{ top: 8, right: 10, left: -12, bottom: 0 }}>
        <ChartGrid /><ChartAxes valueFormatter={(value) => `${value}s`} /><Tooltip content={<ChartTooltip />} />
        <Line type="monotone" dataKey="p50Latency" name="p50 latency (s)" stroke="var(--observe-blue)" strokeWidth={2.2} dot={false} activeDot={{ r: 4 }} />
        <Line type="monotone" dataKey="p95Latency" name="p95 latency (s)" stroke="var(--observe-violet)" strokeWidth={2.2} dot={false} activeDot={{ r: 4 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function TokenUsageChart({ data }: { data: MetricPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={224}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
        <ChartGrid /><ChartAxes /><Tooltip content={<ChartTooltip />} />
        <Bar dataKey="inputTokens" name="Input tokens" stackId="tokens" fill="var(--observe-blue)" radius={[0, 0, 0, 0]} />
        <Bar dataKey="outputTokens" name="Output tokens" stackId="tokens" fill="var(--observe-teal)" radius={[3, 3, 0, 0]} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function RequestsChart({ data }: { data: MetricPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={224}>
      <AreaChart data={data} margin={{ top: 8, right: 10, left: -12, bottom: 0 }}>
        <ChartGrid /><ChartAxes /><Tooltip content={<ChartTooltip />} />
        <Area type="monotone" dataKey="requests" name="Questions asked" stroke="var(--observe-blue)" fill="var(--observe-blue)" fillOpacity={0.12} strokeWidth={2} activeDot={{ r: 4 }} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export function FeedbackChart({ data }: { data: MetricPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={224}>
      <BarChart data={data} margin={{ top: 8, right: 10, left: -12, bottom: 0 }}>
        <ChartGrid /><ChartAxes /><Tooltip content={<ChartTooltip />} />
        <Bar dataKey="thumbsUp" name="Thumbs-up" stackId="feedback" fill="var(--observe-teal)" />
        <Bar dataKey="thumbsDown" name="Thumbs-down" stackId="feedback" fill="var(--observe-violet)" radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function ErrorChart({ data }: { data: MetricPoint[] }) {
  const rows = data.map((point) => ({ ...point, errorRate: point.requests === 0 ? 0 : (point.failed / point.requests) * 100 }));
  return (
    <ResponsiveContainer width="100%" height={224}>
      <ComposedChart data={rows} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
        <ChartGrid /><ChartAxes /><Tooltip content={<ChartTooltip />} />
        <Bar dataKey="successful" name="Successful" stackId="requests" fill="var(--observe-teal)" />
        <Bar dataKey="failed" name="Failed" stackId="requests" fill="var(--observe-negative)" />
        <Line yAxisId={0} type="monotone" dataKey="errorRate" name="Error rate (%)" stroke="var(--observe-violet)" strokeWidth={2} dot={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function RouteDistributionChart({ data }: { data: MetricPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={224}>
      <BarChart data={data} stackOffset="expand" margin={{ top: 8, right: 10, left: -12, bottom: 0 }}>
        <ChartGrid /><ChartAxes valueFormatter={(value) => `${Math.round(value * 100)}%`} /><Tooltip content={<ChartTooltip />} />
        <Bar dataKey="smallTalk" name="small_talk" stackId="routes" fill="var(--observe-blue)" />
        <Bar dataKey="retrieve" name="retrieve" stackId="routes" fill="var(--observe-violet)" />
        <Bar dataKey="directAnswer" name="direct_answer" stackId="routes" fill="var(--observe-teal)" />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function QualityChart({ data }: { data: MetricPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={224}>
      <LineChart data={data} margin={{ top: 8, right: 10, left: -12, bottom: 0 }}>
        <ChartGrid /><ChartAxes valueFormatter={(value) => value.toFixed(1)} /><Tooltip content={<ChartTooltip />} />
        <Line type="monotone" dataKey="groundedness" name="Groundedness" stroke="var(--observe-blue)" strokeWidth={2.2} dot={false} activeDot={{ r: 4 }} />
        <Line type="monotone" dataKey="relevance" name="Answer relevance" stroke="var(--observe-teal)" strokeWidth={2.2} dot={false} activeDot={{ r: 4 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}


export function NotFoundChart({ data }: { data: MetricPoint[] }) {
  const rows = data.map((point) => ({
    ...point,
    notFoundPercent: point.notFoundRate * 100,
    refusalPercent: (point.refusalRate ?? 0) * 100,
  }));

  return (
    <ResponsiveContainer width="100%" height={224}>
      <AreaChart
        data={rows}
        margin={{ top: 8, right: 10, left: -12, bottom: 0 }}
      >
        <ChartGrid />
        <ChartAxes valueFormatter={(value) => `${value}%`} />
        <Tooltip content={<ChartTooltip />} />

        <Area
          type="monotone"
          dataKey="notFoundPercent"
          name="Not-found rate (%)"
          stroke="var(--observe-blue)"
          fill="var(--observe-blue)"
          fillOpacity={0.10}
          strokeWidth={2}
          activeDot={{ r: 4 }}
        />

        <Area
          type="monotone"
          dataKey="refusalPercent"
          name="Refusal rate (%)"
          stroke="var(--observe-violet)"
          fill="var(--observe-violet)"
          fillOpacity={0.10}
          strokeWidth={2}
          activeDot={{ r: 4 }}
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}


export function FeedbackComparisonChart({ data }: { data: { name: string; positive: number; negative: number }[] }) {
  return (
    <ResponsiveContainer width="100%" height={230}>
      <BarChart data={data} margin={{ top: 8, right: 10, left: -10, bottom: 0 }}>
        <ChartGrid /><XAxis dataKey="name" tick={axisTick} tickLine={false} axisLine={{ stroke: axisStroke }} interval="preserveStartEnd" />
        <YAxis tick={axisTick} tickLine={false} axisLine={false} width={42} tickFormatter={formatCompact} /><Tooltip content={<ChartTooltip />} />
        <Bar dataKey="positive" name="Thumbs-up" stackId="rate" fill="var(--observe-teal)" />
        <Bar dataKey="negative" name="Thumbs-down" stackId="rate" fill="var(--observe-violet)" radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function QualityMetricTrend({ data }: { data: MetricPoint[] }) {
  return <QualityChart data={data} />;
}

export function TokenCostTrend({ data }: { data: MetricPoint[] }) {
  const rows = data.map((point) => ({ ...point, costCents: point.estimatedCost * 100 }));
  return (
    <ResponsiveContainer width="100%" height={224}>
      <LineChart data={rows} margin={{ top: 8, right: 10, left: -12, bottom: 0 }}>
        <ChartGrid /><ChartAxes valueFormatter={(value) => `${value.toFixed(1)}¢`} /><Tooltip content={<ChartTooltip />} />
        <Line type="monotone" dataKey="costCents" name="Estimated cost (¢)" stroke="var(--observe-violet)" strokeWidth={2.2} dot={false} activeDot={{ r: 4 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}