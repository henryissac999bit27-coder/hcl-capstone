import { useEffect, useMemo, useState } from "react";
import { Activity, ArrowDownWideNarrow, Clock3, Search, Zap } from "lucide-react";

import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { MetricCard, PageHeader, Panel, StatusBadge } from "./components";
import { useDashboard } from "./context";
import { CHATBOTS, getChatbotName, TIME_WINDOWS } from "./data";
import { fetchRequests } from "./api";
import { RequestDetailDrawer } from "./detail-drawer";
import type { RequestRecord, TimeWindow } from "./types";


export function LiveRequestsPage() {
  const { timeWindow, chatbot } = useDashboard();

  const [requests, setRequests] = useState<RequestRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selected, setSelected] = useState<RequestRecord | null>(null);
  const [search, setSearch] = useState("");
  const [routeFilter, setRouteFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");
  const [pageWindow, setPageWindow] = useState<"global" | TimeWindow>("global");

  useEffect(() => {
  let cancelled = false;

  async function loadRequests() {
    try {
      const result = await fetchRequests();

      if (!cancelled) {
        setRequests(result);
        setLoadError(null);
      }
    } catch (error) {
      if (!cancelled) {
        setLoadError(
          error instanceof Error ? error.message : "Could not load requests",
        );
      }
    } finally {
      if (!cancelled) {
        setLoading(false);
      }
    }
  }

  loadRequests();

  const interval = window.setInterval(loadRequests, 5000);

  return () => {
    cancelled = true;
    window.clearInterval(interval);
  };
}, []);

  const selectedWindow = pageWindow === "global" ? timeWindow : pageWindow;
  const maxRows =
    selectedWindow === "1h" ? 12 :
    selectedWindow === "24h" ? 24 :
    selectedWindow === "7d" ? 48 : 100;

  const normalizedQuery = search.trim().toLowerCase();

  const filteredRequests = requests.filter((request) => {
    const matchesBot = chatbot === "all" || request.chatbot === chatbot;
    const matchesRoute = routeFilter === "all" || request.rawRoute === routeFilter;
    const matchesStatus = statusFilter === "all" || request.status === statusFilter;

    const matchesSearch =
      !normalizedQuery ||
      `${request.requestId} ${request.question} ${request.answer} ${request.route} ${getChatbotName(request.chatbot)}`
        .toLowerCase()
        .includes(normalizedQuery);

    return matchesBot && matchesRoute && matchesStatus && matchesSearch;
  });

  const visibleRequests = filteredRequests.slice(0, maxRows);

  const successful = filteredRequests.filter(
    (request) => request.status === "Success",
  ).length;

  const failed = filteredRequests.filter(
    (request) => request.status === "Failed",
  ).length;

  const total = filteredRequests.length;

  const averageLatency =
    total === 0
      ? 0
      : filteredRequests.reduce((sum, request) => sum + request.latency, 0) / total;

  const totalSeconds =
    timeWindow === "1h" ? 3600 :
    timeWindow === "24h" ? 86400 :
    timeWindow === "7d" ? 604800 : 2592000;

  const requestRate = total / totalSeconds;

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader
        eyebrow="Traffic stream"
        title="Live requests"
        description="Inspect chatbot requests recorded by the monitoring backend."
      />

      <section
        aria-label="Request metrics"
        className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5"
      >
        <MetricCard
          label="Incoming requests"
          value={loading ? "..." : total.toLocaleString()}
          comparison="Recorded requests"
          change="Backend"
          direction="flat"
          trend="neutral"
          icon={Activity}
          tone="blue"
        />

        <MetricCard
          label="Successful"
          value={loading ? "..." : successful.toLocaleString()}
          comparison="Recorded requests"
          change={`${((successful / Math.max(total, 1)) * 100).toFixed(1)}%`}
          direction="up"
          trend="positive"
          icon={Zap}
          tone="teal"
        />

        <MetricCard
          label="Failed"
          value={loading ? "..." : failed.toLocaleString()}
          comparison="Recorded requests"
          change={`${((failed / Math.max(total, 1)) * 100).toFixed(2)}%`}
          direction="down"
          trend={failed > 0 ? "negative" : "positive"}
          icon={ArrowDownWideNarrow}
          tone="negative"
        />

        <MetricCard
          label="Current request rate"
          value={loading ? "..." : requestRate.toFixed(4)}
          suffix="req/s"
          comparison="Based on selected window"
          change="Recorded"
          direction="flat"
          trend="neutral"
          icon={Activity}
          tone="violet"
        />

        <MetricCard
          label="Average response time"
          value={loading ? "..." : averageLatency.toFixed(2)}
          suffix="s"
          comparison="Recorded requests"
          change="Average"
          direction="flat"
          icon={Clock3}
          tone="warning"
        />
      </section>

      <Panel
        title="Request activity"
        description={`${visibleRequests.length.toLocaleString()} visible · Records fetched from the backend`}
      >
        <div className="mb-4 flex flex-col gap-2 border-b border-border/70 pb-4 lg:flex-row lg:items-center">
          <div className="relative min-w-48 flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search question, request ID…"
              aria-label="Search requests"
              className="h-9 rounded-md pl-9 text-xs"
            />
          </div>

          <Select value={routeFilter} onValueChange={setRouteFilter}>
            <SelectTrigger aria-label="Route filter" className="h-9 w-full rounded-md text-xs sm:w-40">
              <SelectValue placeholder="All routes" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All routes</SelectItem>
              <SelectItem value="small_talk">small_talk</SelectItem>
              <SelectItem value="retrieve">retrieve</SelectItem>
              <SelectItem value="direct_answer">direct_answer</SelectItem>
            </SelectContent>
          </Select>

          <Select value={statusFilter} onValueChange={setStatusFilter}>
            <SelectTrigger aria-label="Request status filter" className="h-9 w-full rounded-md text-xs sm:w-36">
              <SelectValue placeholder="All statuses" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All statuses</SelectItem>
              <SelectItem value="Success">Success</SelectItem>
              <SelectItem value="Failed">Failed</SelectItem>
            </SelectContent>
          </Select>

          <Select value={pageWindow} onValueChange={(value) => setPageWindow(value as "global" | TimeWindow)}>
            <SelectTrigger aria-label="Request table time range" className="h-9 w-full rounded-md text-xs sm:w-40">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="global">Global range</SelectItem>
              {TIME_WINDOWS.map((item) => (
                <SelectItem key={item.id} value={item.id}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {loadError && (
          <p className="mb-3 text-xs text-observe-warning">
            Could not load requests: {loadError}
          </p>
        )}

        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>Timestamp</TableHead>
                <TableHead>Request ID</TableHead>
                <TableHead>Chatbot</TableHead>
                <TableHead className="min-w-56">User question</TableHead>
                <TableHead>Route</TableHead>
                <TableHead>Latency</TableHead>
                <TableHead className="hidden xl:table-cell">Input / output</TableHead>
                <TableHead>Status</TableHead>
              </TableRow>
            </TableHeader>

            <TableBody>
              {visibleRequests.map((request) => (
                <TableRow
                  key={request.requestId}
                  role="button"
                  tabIndex={0}
                  aria-label={`Open ${request.requestId}`}
                  onClick={() => setSelected(request)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      setSelected(request);
                    }
                  }}
                  className="table-row-interactive"
                >
                  <TableCell className="whitespace-nowrap text-[11px] tabular-nums text-muted-foreground">
                    {request.timeLabel}
                  </TableCell>
                  <TableCell className="whitespace-nowrap font-mono text-[10px] text-primary">
                    {request.requestId}
                  </TableCell>
                  <TableCell className="whitespace-nowrap text-xs">
                    {CHATBOTS.find((item) => item.id === request.chatbot)?.shortName}
                  </TableCell>
                  <TableCell>
                    <p className="max-w-72 truncate text-xs text-foreground">
                      {request.question}
                    </p>
                  </TableCell>
                  <TableCell>
                    <span className="rounded-sm bg-muted px-1.5 py-1 font-mono text-[10px] text-muted-foreground">
                      {request.rawRoute ?? "n/a"}
                    </span>
                  </TableCell>
                  <TableCell className="whitespace-nowrap text-xs tabular-nums">
                    {request.latency.toFixed(2)}s
                  </TableCell>
                  <TableCell className="hidden whitespace-nowrap text-[10px] tabular-nums text-muted-foreground xl:table-cell">
                    {request.inputTokens} / {request.outputTokens}
                  </TableCell>
                  <TableCell>
                    <StatusBadge status={request.status} />
                  </TableCell>
                </TableRow>
              ))}

              {!loading && !visibleRequests.length && (
                <TableRow>
                  <TableCell colSpan={8} className="h-28 text-center text-xs text-muted-foreground">
                    {loadError ? "Requests could not be loaded." : "No requests match the selected filters."}
                  </TableCell>
                </TableRow>
              )}

              {loading && (
                <TableRow>
                  <TableCell colSpan={8} className="h-28 text-center text-xs text-muted-foreground">
                    Loading requests...
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-border/70 pt-3 text-[10px] text-muted-foreground">
          <span>Click a row to inspect the full request and retrieved context.</span>
          <span>{getChatbotName(chatbot)} · {visibleRequests.length} of {requests.length} recent records</span>
        </div>
      </Panel>

      <RequestDetailDrawer
        request={selected}
        onClose={() => setSelected(null)}
      />
    </div>
  );
}

