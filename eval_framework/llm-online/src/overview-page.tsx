import { useMemo, useState } from "react";
import { COST_CONFIGURED } from "./cost";
import { changeLabel, computeStats, requestsInWindow, useLiveRequests } from "./live";
import { useStoredAlerts } from "./stored-alerts";
import {
  AlertTriangle,
  Check,
  Clock3,
  Database,
  Gauge,
  MessageSquareText,
  Fingerprint,
  Search,
  ShieldAlert,
  ShieldCheck,
  ThumbsDown,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { MetricCard, PageHeader, Panel, StatusBadge, formatPercent } from "./components";
import { buildLiveSeries, getChatbotName, getIncidentMetric, getIncidentName } from "./data";
import { useDashboard } from "./context";
import { AlertDetailDrawer, RequestDetailDrawer } from "./detail-drawer";
import {
  ErrorChart,
  FeedbackChart,
  LatencyChart,
  NotFoundChart,
  QualityChart,
  RequestsChart,
  RouteDistributionChart,
  TokenUsageChart,
} from "./charts";
import type { IncidentEvent, RequestRecord, TimeWindow } from "./types";

const BUCKET_LABEL: Record<TimeWindow, string> = {
  "1h": "5-minute",
  "24h": "hourly",
  "7d": "daily",
  "1m": "daily",
};

export function OverviewPage() {
  const { timeWindow, chatbot } = useDashboard();
  const { requests: liveRequests, loading, error } = useLiveRequests();
  const [selectedIncident, setSelectedIncident] = useState<IncidentEvent | null>(null);
  const [selectedRequest, setSelectedRequest] = useState<RequestRecord | null>(null);

  const series = useMemo(
    () => buildLiveSeries(liveRequests, timeWindow, chatbot),
    [liveRequests, timeWindow, chatbot],
  );
  const windowRequests = useMemo(
    () => requestsInWindow(liveRequests, timeWindow, chatbot),
    [liveRequests, timeWindow, chatbot],
  );
  const current = useMemo(() => computeStats(windowRequests), [windowRequests]);
  const previous = useMemo(
    () => computeStats(requestsInWindow(liveRequests, timeWindow, chatbot, 1)),
    [liveRequests, timeWindow, chatbot],
  );
  const { alerts: liveAlerts } = useStoredAlerts(chatbot);
  const selectedIncidents = liveAlerts.slice(0, 3);

  const safetyRequests = windowRequests
    .filter((request) => request.suspiciousInput || request.refused || request.personalDataDetected)
    .slice(0, 3);

  const show = (value: string) => (loading ? "Loading..." : value);
  const pct = (value: number | null) => (value === null ? "—" : formatPercent(value));
  const seconds = (value: number | null) => (value === null ? "—" : value.toFixed(2));

  const cards = [
    {
      label: "Total questions asked",
      value: show(current.requests.toLocaleString()),
      comparison: "Live requests",
      change: changeLabel(current.requests, previous.requests),
      icon: MessageSquareText,
      tone: "blue" as const,
    },
    {
      label: "Average latency",
      value: show(seconds(current.avgLatency)),
      suffix: "s",
      comparison: "End-to-end",
      change: changeLabel(current.avgLatency, previous.avgLatency),
      icon: Clock3,
      tone: "violet" as const,
    },
    {
      label: "P95 latency",
      value: show(seconds(current.p95Latency)),
      suffix: "s",
      comparison: "End-to-end",
      change: changeLabel(current.p95Latency, previous.p95Latency),
      icon: Gauge,
      tone: "warning" as const,
    },
    {
      label: "Total tokens used",
      value: show(current.totalTokens.toLocaleString()),
      comparison: COST_CONFIGURED && current.cost !== null ? `≈ $${current.cost.toFixed(4)}` : "Input + output",
      change: changeLabel(current.totalTokens, previous.totalTokens),
      icon: Database,
      tone: "teal" as const,
    },
    {
      label: "Error rate",
      value: show(pct(current.errorRate)),
      comparison: `${current.failed} failed`,
      change: changeLabel(current.errorRate, previous.errorRate),
      icon: AlertTriangle,
      tone: "negative" as const,
    },
    {
      label: "Thumbs-down rate",
      value: show(pct(current.thumbsDownRate)),
      comparison: `${current.thumbsUp + current.thumbsDown} votes`,
      change: current.thumbsDownRate === null ? "No feedback yet" : changeLabel(current.thumbsDownRate, previous.thumbsDownRate),
      icon: ThumbsDown,
      tone: "violet" as const,
    },
    {
      label: "Refusal rate",
      value: show(pct(current.refusalRate)),
      comparison: `${current.refused} refused`,
      change: changeLabel(current.refusalRate, previous.refusalRate),
      icon: ShieldCheck,
      tone: "blue" as const,
    },
    {
      label: "Safety flags",
      value: show((current.suspicious + current.personalData).toLocaleString()),
      comparison: `${current.suspicious} suspicious · ${current.personalData} personal data`,
      change: changeLabel(current.suspicious + current.personalData, previous.suspicious + previous.personalData),
      icon: ShieldAlert,
      tone: "negative" as const,
    },
  ];

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader eyebrow="System overview" title="At a glance" description={`Live data · ${getChatbotName(chatbot)} · ${BUCKET_LABEL[timeWindow]} buckets · compared with the previous period`} action={<span className="inline-flex items-center gap-1.5 rounded-sm border border-observe-teal/25 bg-observe-teal/10 px-2.5 py-1.5 text-[10px] font-semibold uppercase tracking-wide text-observe-teal"><span className="status-dot" />{error ? "Backend unreachable" : "Live backend"}</span>} />

      <section aria-label="Key performance indicators" className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {cards.map((card) => <MetricCard key={card.label} {...card} />)}
      </section>

      {error ? (
        <p className="text-xs text-observe-warning">Live data unavailable: {error}</p>
      ) : (
        <p className="text-xs text-muted-foreground">All values come from requests stored by the evaluation backend and refresh every 5 seconds.</p>
      )}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel title="Latency monitoring" description="p50 and p95 response time · seconds" action={<ChartLegend entries={["p50", "p95"]} />}><LatencyChart data={series} /></Panel>
        <Panel title="Token usage" description="Input + output tokens per bucket" action={<ChartLegend entries={["Input", "Output"]} />}>
          <TokenUsageChart data={series} />
          <div className="mt-2 flex items-center justify-between border-t border-border/70 pt-3 text-xs"><span className="text-muted-foreground">Estimated cost</span><span className="font-semibold tabular-nums text-foreground">{COST_CONFIGURED && current.cost !== null ? `$${current.cost.toFixed(4)}` : "Not configured"}</span></div>
        </Panel>
        <Panel title="Questions asked" description="Request volume across the selected time window"><RequestsChart data={series} /></Panel>
        <Panel title="User feedback" description={`Thumbs-up and thumbs-down · ${current.thumbsUp.toLocaleString()} positive · ${current.thumbsDown.toLocaleString()} negative`} action={<span className="rounded-sm bg-muted px-2 py-1 text-[10px] font-semibold text-foreground">{pct(current.thumbsDownRate)} down</span>}><FeedbackChart data={series} /></Panel>
        <Panel title="Error rate" description={`${current.failed.toLocaleString()} failed · ${(current.requests - current.failed).toLocaleString()} successful requests`} action={<span className="text-xs font-semibold tabular-nums text-observe-negative">{pct(current.errorRate)}</span>}><ErrorChart data={series} /></Panel>
        <Panel title="Route distribution" description="Share of small_talk, retrieve, and direct_answer responses (only chatbots that report a route)" action={<ChartLegend entries={["small_talk", "retrieve", "direct_answer"]} />}><RouteDistributionChart data={series} /></Panel>
        <Panel title="Reference-free quality" description="Groundedness and answer relevance from the LLM judge" action={<span className="rounded-sm bg-observe-violet/10 px-2 py-1 text-[10px] font-medium text-observe-violet">{current.scored} scored</span>}><QualityChart data={series} /></Panel>
        <Panel title="Not-found and refusal rate" description="Share of answers with empty retrieval or a not-found reply, and share of refusals" action={<ChartLegend entries={["Not-found", "Refusal"]} />}><NotFoundChart data={series} /></Panel>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[1.2fr_0.8fr]">
        <Panel title="Safety monitoring" description="Prompt-injection attempts, refusals, not-found answers and personal data in the selected window" action={<span className="inline-flex items-center gap-1.5 text-[10px] text-muted-foreground"><span className="status-dot" />Live</span>}>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {[
              { label: "Suspicious inputs", value: current.suspicious, icon: ShieldAlert },
              { label: "Refused answers", value: current.refused, icon: ShieldCheck },
              { label: "Not found / empty", value: current.notFound, icon: Search },
              { label: "Personal data", value: current.personalData, icon: Fingerprint },
            ].map(({ label, value, icon: Icon }) => <div key={label} className="rounded-md border border-border p-3"><p className="flex items-center gap-1.5 text-[10px] text-muted-foreground"><Icon className="size-3.5 text-observe-blue" />{label}</p><p className="mt-1 text-lg font-semibold tabular-nums text-foreground">{value}</p><p className="text-[10px] text-muted-foreground">{current.requests ? formatPercent(value / current.requests) : "—"} of requests</p></div>)}
          </div>
          <div className="mt-3 space-y-1">
            {safetyRequests.map((request) => <Button key={request.requestId} type="button" variant="ghost" onClick={() => setSelectedRequest(request)} className="flex h-auto w-full items-center gap-3 rounded-md px-2 py-2 text-left hover:bg-muted/70"><span className="min-w-0 flex-1 truncate text-xs text-foreground">{request.question}</span><span className="shrink-0 text-[10px] text-muted-foreground">{request.suspiciousInput ? "Suspicious" : request.refused ? "Refused" : "Personal data"}</span></Button>)}
            {!safetyRequests.length ? <p className="py-2 text-center text-xs text-muted-foreground">No safety flags in this window.</p> : null}
          </div>
          <p className="mt-3 text-[10px] text-muted-foreground">Flags are set by regex heuristics in the backend when each request is saved.</p>
        </Panel>
        <Panel title="Recent alerts" description="Latest alerts stored by the backend alert job" action={<span className="rounded-sm border border-border px-2 py-1 text-[10px] text-muted-foreground">min sample</span>}>
          <div className="space-y-1">
            {selectedIncidents.map((incident) => <Button key={incident.id} type="button" variant="ghost" onClick={() => setSelectedIncident(incident)} className="group flex h-auto w-full items-center gap-3 rounded-md px-2 py-2.5 text-left transition-colors hover:bg-muted/70">
              <span className="flex size-8 shrink-0 items-center justify-center rounded-md bg-observe-warning/10 text-observe-warning"><AlertTriangle className="size-4" /></span>
              <span className="min-w-0 flex-1"><span className="flex items-center gap-2"><span className="truncate text-xs font-semibold text-foreground">{incident.ruleName ?? getIncidentName(incident.type)}</span><StatusBadge status={incident.severity} /></span><span className="mt-1 block truncate text-[10px] text-muted-foreground">{incident.metric ?? getIncidentMetric(incident.type)} · {getChatbotName(incident.chatbot)}</span></span>
              <span className="hidden shrink-0 text-[10px] text-muted-foreground sm:inline">{incident.timestamp}</span>
            </Button>)}
            {!selectedIncidents.length ? <div className="py-10 text-center text-xs text-muted-foreground">No alerts have fired yet.</div> : null}
          </div>
          <div className="mt-2 flex items-center gap-2 border-t border-border/70 pt-3 text-[10px] text-muted-foreground"><Check className="size-3.5 text-observe-positive" /> Rules need a minimum sample and have a cooldown (backend/alert_rules.yaml).</div>
        </Panel>
      </div>
      <AlertDetailDrawer incident={selectedIncident} onClose={() => setSelectedIncident(null)} />
      <RequestDetailDrawer request={selectedRequest} onClose={() => setSelectedRequest(null)} />
    </div>
  );
}

function ChartLegend({ entries }: { entries: string[] }) {
  const classes = ["bg-observe-blue", "bg-observe-violet", "bg-observe-teal", "bg-observe-warning"];
  return <div className="hidden flex-wrap justify-end gap-x-3 gap-y-1 sm:flex">{entries.map((entry, index) => <span key={entry} className="inline-flex items-center gap-1.5 text-[10px] text-muted-foreground"><span className={`size-2 rounded-full ${classes[index % classes.length] ?? "bg-observe-blue"}`} />{entry}</span>)}</div>;
}