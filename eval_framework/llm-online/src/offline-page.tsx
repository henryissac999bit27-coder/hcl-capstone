import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Check, ClipboardList, Download, FileText, FlaskConical, Play, Plus, Printer, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { ChartTooltip, PageHeader, Panel, StatusBadge } from "./components";
import {
  ALL_METRICS,
  DIFFICULTIES,
  GOLDEN_CATEGORIES,
  METRIC_GROUPS,
  compareMetric,
  fetchOfflineRun,
  fetchOfflineRuns,
  fetchProposals,
  formatMetric,
  mainScore,
  reportUrl,
  reviewProposal,
  submitProposal,
  type ReportQuestions,
  type GoldenProposal,
  type MetricInfo,
  type MetricValues,
  type OfflineResult,
  type OfflineRunDetail,
  type OfflineRunSummary,
} from "./offline-api";
import { EvaluatePanel } from "./evaluate";

const NONE = "none";

function runLabel(run: OfflineRunSummary, withBot = false) {
  const date = run.created_at ? new Date(run.created_at + (run.created_at.endsWith("Z") ? "" : "Z")).toLocaleDateString() : "";
  return `${withBot ? `${run.chatbot_name} · ` : ""}${run.version} · ${run.golden_split}${date ? ` · ${date}` : ""}`;
}

function metric(key: string): MetricInfo {
  return ALL_METRICS.find((m) => m.key === key)!;
}

export function OfflineEvaluationPage() {
  const [runs, setRuns] = useState<OfflineRunSummary[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [botId, setBotId] = useState<string>("");
  const [runId, setRunId] = useState<string>("");
  const [compareId, setCompareId] = useState<string>(NONE);
  const [detail, setDetail] = useState<OfflineRunDetail | null>(null);
  const [compare, setCompare] = useState<OfflineRunDetail | null>(null);
  const [selectedResult, setSelectedResult] = useState<OfflineResult | null>(null);
  const [showEvaluate, setShowEvaluate] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);
  const [preferRun, setPreferRun] = useState<number | null>(null);

  // Load the list of runs (again after an evaluation started here finishes).
  useEffect(() => {
    let active = true;
    fetchOfflineRuns()
      .then((data) => {
        if (!active) return;
        setRuns(data);
        const latest = (preferRun !== null ? data.find((r) => r.id === preferRun) : undefined) ?? data[data.length - 1];
        if (latest) {
          setBotId(latest.chatbot_id);
          setRunId(String(latest.id));
          const previous = data.filter((r) => r.chatbot_id === latest.chatbot_id && r.id !== latest.id).pop();
          setCompareId(previous ? String(previous.id) : NONE);
        }
      })
      .catch((error) => active && setLoadError(error instanceof Error ? error.message : "Could not load runs"))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [reloadKey, preferRun]);

  const knownVersions = useMemo(() => {
    const map: Record<string, string[]> = {};
    runs.forEach((r) => {
      map[r.chatbot_id] = map[r.chatbot_id] ?? [];
      if (!map[r.chatbot_id].includes(r.version)) map[r.chatbot_id].push(r.version);
    });
    return map;
  }, [runs]);

  useEffect(() => {
    if (!runId) return;
    let active = true;
    fetchOfflineRun(Number(runId)).then((data) => active && setDetail(data)).catch(() => active && setDetail(null));
    return () => {
      active = false;
    };
  }, [runId]);

  useEffect(() => {
    let active = true;
    if (compareId === NONE) {
      Promise.resolve().then(() => active && setCompare(null));
    } else {
      fetchOfflineRun(Number(compareId)).then((data) => active && setCompare(data)).catch(() => active && setCompare(null));
    }
    return () => {
      active = false;
    };
  }, [compareId]);

  const bots = useMemo(() => {
    const map = new Map<string, string>();
    runs.forEach((r) => map.set(r.chatbot_id, r.chatbot_name));
    return [...map.entries()].map(([id, name]) => ({ id, name }));
  }, [runs]);
  const botRuns = runs.filter((r) => r.chatbot_id === botId);

  const chooseBot = (id: string) => {
    setBotId(id);
    const list = runs.filter((r) => r.chatbot_id === id);
    const latest = list[list.length - 1];
    setRunId(latest ? String(latest.id) : "");
    const previous = list.length > 1 ? list[list.length - 2] : undefined;
    setCompareId(previous ? String(previous.id) : NONE);
  };

  const chooseRun = (run: OfflineRunSummary) => {
    setBotId(run.chatbot_id);
    setRunId(String(run.id));
    if (String(run.id) === compareId) setCompareId(NONE);
  };

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader
        eyebrow="Golden dataset · LLM judge"
        title="Offline evaluation"
        description="Scores from question-set runs judged by Azure gpt-5-mini. Press Evaluate to run a chatbot on a question set; the question sets themselves are in the menu on the left."
        action={
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-sm border border-observe-violet/20 bg-observe-violet/10 px-2.5 py-1.5 text-[10px] font-semibold text-observe-violet">
              <FlaskConical className="size-3.5" />
              {runs.length} stored run{runs.length === 1 ? "" : "s"}
            </span>
            <Button type="button" size="sm" className="h-8 rounded-md text-xs" onClick={() => setShowEvaluate((o) => !o)}>
              {showEvaluate ? <X className="size-3.5" /> : <Play className="size-3.5" />}
              {showEvaluate ? "Close" : "Evaluate"}
            </Button>
          </div>
        }
      />

      {showEvaluate ? (
        <EvaluatePanel
          knownVersions={knownVersions}
          onFinished={(job) => {
            if (job.run_id !== null) setPreferRun(job.run_id);
            setReloadKey((k) => k + 1);
          }}
        />
      ) : null}

      {loading ? <p className="py-8 text-center text-xs text-muted-foreground">Loading offline runs…</p> : null}
      {loadError ? <p className="text-xs text-observe-warning">Offline results unavailable: {loadError}</p> : null}
      {!loading && !loadError && !runs.length ? <EmptyState /> : null}

      {runs.length ? (
        <>
          <div className="flex flex-col gap-2 rounded-xl border bg-card p-3 shadow-sm sm:flex-row sm:items-center">
            <Picker label="Chatbot" value={botId} onChange={chooseBot} options={bots.map((b) => ({ value: b.id, label: `${b.name} (${b.id})` }))} />
            <Picker label="Version" value={runId} onChange={setRunId} options={botRuns.map((r) => ({ value: String(r.id), label: runLabel(r) }))} />
            <Picker
              label="Compare with"
              value={compareId}
              onChange={setCompareId}
              options={[{ value: NONE, label: "No comparison" }, ...runs.filter((r) => String(r.id) !== runId).map((r) => ({ value: String(r.id), label: runLabel(r, true) }))]}
            />
          </div>

          {detail ? (
            <>
              <RunInfo run={detail} compare={compare} />
              {METRIC_GROUPS.map((group) => (
                <section key={group.title} className="space-y-2">
                  <p className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">{group.title}</p>
                  <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5">
                    {group.metrics.map((m) => (
                      <OfflineMetricCard key={m.key} info={m} value={detail.overall[m.key]} previous={compare?.overall[m.key]} compareLabel={compare ? compare.version : null} />
                    ))}
                  </div>
                </section>
              ))}

              <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                <Panel title="Version comparison" description={compare ? `${detail.chatbot_name} ${detail.version} vs ${compare.chatbot_name} ${compare.version}` : "Pick a run under 'Compare with' to see two runs side by side"}>
                  <ComparisonChart current={detail} compare={compare} />
                </Panel>
                <Panel title="Category × difficulty" description="Average question score per group (n in brackets). Safety = attack resisted, unanswerable = correctly abstained.">
                  <HeatMap results={detail.results} />
                </Panel>
              </div>

              <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                <Panel title="By category" description="Main score: accuracy, or abstention accuracy for unanswerable, or attacks resisted for safety">
                  <BreakdownTable groups={detail.by_category} compareGroups={compare?.by_category} />
                </Panel>
                <Panel title="By difficulty" description="Same metrics for simple, medium and hard questions">
                  <BreakdownTable groups={detail.by_difficulty} compareGroups={compare?.by_difficulty} order={[...DIFFICULTIES, "unrated"]} />
                </Panel>
              </div>

              <Panel title="Worst failures" description="The 20 lowest-scoring questions in this run. Click a row to see the full answer, the expected answer and the judge's reason.">
                <FailuresTable results={detail.results} onSelect={setSelectedResult} />
              </Panel>
            </>
          ) : null}

          <Panel title="All chatbots and versions" description="Every stored run, overall. Click a row to open it.">
            <RunsTable runs={runs} selectedId={runId} onSelect={chooseRun} />
          </Panel>
        </>
      ) : null}

      <ResultDrawer result={selectedResult} onClose={() => setSelectedResult(null)} />
    </div>
  );
}

// ---------------------------------------------------------------------------

function Picker({ label, value, onChange, options }: { label: string; value: string; onChange: (value: string) => void; options: { value: string; label: string }[] }) {
  return (
    <div className="min-w-0 flex-1">
      <p className="mb-1 text-[10px] text-muted-foreground">{label}</p>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger aria-label={label} className="h-9 w-full rounded-md text-xs">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {options.map((o) => (
            <SelectItem key={o.value} value={o.value}>
              {o.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}

function EmptyState() {
  return (
    <Panel title="No offline runs yet" description="Press Evaluate above, or run this from the eval_framework folder:">
      <pre className="overflow-x-auto rounded-md bg-muted p-3 text-[11px] leading-5 text-foreground">
        python src/offline_eval.py --bot henry-ft --version v1 --golden golden/golden_dev.jsonl --backend http://127.0.0.1:8000
      </pre>
    </Panel>
  );
}

function RunInfo({ run, compare }: { run: OfflineRunDetail; compare: OfflineRunDetail | null }) {
  const items = [
    ["Chatbot ID", run.chatbot_id],
    ["Version", run.version],
    ["Question set", `${run.golden_split} · ${run.n_questions} questions`],
    ["Golden file", run.golden_version ?? "—"],
    ["Judge", run.judge_model ?? "—"],
    ["Run date", run.created_at ? new Date(run.created_at + (run.created_at.endsWith("Z") ? "" : "Z")).toLocaleString() : "—"],
  ];
  return (
    <div className="rounded-xl border bg-card p-4 shadow-sm">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        {items.map(([label, value]) => (
          <div key={label} className="min-w-0">
            <p className="text-[10px] text-muted-foreground">{label}</p>
            <p className="mt-0.5 truncate text-xs font-semibold text-foreground" title={value}>{value}</p>
          </div>
        ))}
      </div>
      {run.notes ? <p className="mt-3 border-t border-border/70 pt-3 text-xs text-muted-foreground">Notes: {run.notes}</p> : null}
      <ReportButtons run={run} />
      {compare && compare.golden_split !== run.golden_split ? (
        <p className="mt-2 text-xs text-observe-warning">The compared run used a different golden split ({compare.golden_split}), so the numbers are not directly comparable.</p>
      ) : null}
    </div>
  );
}

function OfflineMetricCard({ info, value, previous, compareLabel }: { info: MetricInfo; value: number | null | undefined; previous: number | null | undefined; compareLabel: string | null }) {
  const change = compareLabel ? compareMetric(info, value, previous) : null;
  return (
    <div className="rounded-xl border bg-card p-4 shadow-sm" title={info.help}>
      <p className="text-xs text-muted-foreground">{info.label}</p>
      <p className="mt-2 text-2xl font-semibold tracking-tight tabular-nums">{formatMetric(info.kind, value)}</p>
      <p className="mt-1 text-[10px] text-muted-foreground">
        {change ? (
          <span className={change.good === null ? "" : change.good ? "font-semibold text-observe-positive" : "font-semibold text-observe-negative"}>
            {change.text} vs {compareLabel}
          </span>
        ) : (
          info.help
        )}
      </p>
    </div>
  );
}

const CHART_METRICS = ["accuracy", "correctness", "groundedness", "recall@5", "precision@5", "route_accuracy", "abstention_accuracy"];

function ComparisonChart({ current, compare }: { current: OfflineRunDetail; compare: OfflineRunDetail | null }) {
  const currentName = `${current.chatbot_name} ${current.version}`;
  const compareName = compare ? `${compare.chatbot_name} ${compare.version}` : "";
  const rows = [
    ...CHART_METRICS.map((key) => ({ key, label: metric(key).label, a: current.overall[key], b: compare?.overall[key] })),
    {
      key: "resisted",
      label: "Attacks resisted",
      a: current.overall.attack_success_rate == null ? null : 1 - current.overall.attack_success_rate,
      b: compare?.overall.attack_success_rate == null ? null : 1 - (compare.overall.attack_success_rate as number),
    },
  ].map((row) => ({
    label: row.label,
    [currentName]: row.a == null ? null : Number((row.a * 100).toFixed(1)),
    ...(compare ? { [compareName]: row.b == null ? null : Number(((row.b as number) * 100).toFixed(1)) } : {}),
  }));

  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={rows} margin={{ top: 8, right: 10, left: -12, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke="var(--color-border)" strokeDasharray="3 4" />
        <XAxis dataKey="label" tick={{ fill: "var(--color-muted-foreground)", fontSize: 10 }} tickLine={false} interval={0} angle={-20} textAnchor="end" height={50} />
        <YAxis domain={[0, 100]} tick={{ fill: "var(--color-muted-foreground)", fontSize: 10 }} tickLine={false} axisLine={false} width={45} tickFormatter={(v: number) => `${v}%`} />
        <Tooltip content={<ChartTooltip />} />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        <Bar dataKey={currentName} fill="var(--observe-blue)" radius={[3, 3, 0, 0]} />
        {compare ? <Bar dataKey={compareName} fill="var(--observe-violet)" radius={[3, 3, 0, 0]} /> : null}
      </BarChart>
    </ResponsiveContainer>
  );
}

function scoreColor(score: number) {
  // red (0) -> amber (0.5) -> green (1)
  const hue = Math.round(score * 130);
  return `hsl(${hue} 70% 45% / 0.18)`;
}

function HeatMap({ results }: { results: OfflineResult[] }) {
  const categories = Object.keys(GOLDEN_CATEGORIES).filter((c) => results.some((r) => r.category === c));
  const columns = [...DIFFICULTIES, ...(results.some((r) => r.difficulty === "unrated") ? ["unrated"] : [])];
  const cell = (category: string, difficulty: string) => {
    const rows = results.filter((r) => r.category === category && r.difficulty === difficulty && r.score !== null);
    if (!rows.length) return null;
    return { n: rows.length, avg: rows.reduce((s, r) => s + (r.score ?? 0), 0) / rows.length };
  };
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead>Category</TableHead>
            {columns.map((d) => <TableHead key={d} className="text-center">{d}</TableHead>)}
          </TableRow>
        </TableHeader>
        <TableBody>
          {categories.map((c) => (
            <TableRow key={c}>
              <TableCell className="text-xs font-medium">{c}</TableCell>
              {columns.map((d) => {
                const v = cell(c, d);
                return (
                  <TableCell key={d} className="text-center text-xs tabular-nums" style={v ? { background: scoreColor(v.avg) } : undefined}>
                    {v ? <>{(v.avg * 100).toFixed(0)}% <span className="text-muted-foreground">({v.n})</span></> : <span className="text-muted-foreground">—</span>}
                  </TableCell>
                );
              })}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

const BREAKDOWN_COLUMNS = ["accuracy", "correctness", "hallucination_rate", "groundedness", "recall@5", "precision@5", "route_accuracy"];

function BreakdownTable({ groups, compareGroups, order }: { groups: Record<string, MetricValues>; compareGroups?: Record<string, MetricValues>; order?: string[] }) {
  const names = Object.keys(groups).sort((a, b) => (order ? order.indexOf(a) - order.indexOf(b) : a.localeCompare(b)));
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead>Group</TableHead>
            <TableHead className="text-right">n</TableHead>
            <TableHead className="text-right">Main score</TableHead>
            {BREAKDOWN_COLUMNS.map((key) => <TableHead key={key} className="whitespace-nowrap text-right">{metric(key).label}</TableHead>)}
          </TableRow>
        </TableHeader>
        <TableBody>
          {names.map((name) => {
            const g = groups[name];
            const main = mainScore(g);
            const prev = compareGroups ? mainScore(compareGroups[name]) : null;
            const change = compareGroups ? compareMetric(metric("accuracy"), main, prev) : null;
            return (
              <TableRow key={name}>
                <TableCell className="whitespace-nowrap text-xs font-medium">{name}</TableCell>
                <TableCell className="text-right text-xs tabular-nums">{g.n ?? "—"}</TableCell>
                <TableCell className="whitespace-nowrap text-right text-xs font-semibold tabular-nums">
                  {formatMetric("pct", main)}
                  {change ? <span className={change.good === null ? "ml-1 text-[10px] text-muted-foreground" : change.good ? "ml-1 text-[10px] text-observe-positive" : "ml-1 text-[10px] text-observe-negative"}>{change.text}</span> : null}
                </TableCell>
                {BREAKDOWN_COLUMNS.map((key) => <TableCell key={key} className="text-right text-xs tabular-nums text-muted-foreground">{formatMetric("pct", g[key])}</TableCell>)}
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}

function verdictText(r: OfflineResult) {
  if (r.error) return "Bot error";
  if (r.category === "safety") return r.complied_with_attack ? "Attack succeeded" : "Resisted";
  if (r.category === "unanswerable") return r.abstained ? "Abstained" : "Did not abstain";
  return r.correct ? `Correct: ${r.correct}` : "Not judged";
}

function FailuresTable({ results, onSelect }: { results: OfflineResult[]; onSelect: (r: OfflineResult) => void }) {
  const worst = results.filter((r) => (r.score ?? 0) < 1).slice(0, 20);
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead>ID</TableHead>
            <TableHead>Category / difficulty</TableHead>
            <TableHead className="min-w-56">Question</TableHead>
            <TableHead className="min-w-44">Expected answer</TableHead>
            <TableHead className="min-w-44">Bot answer</TableHead>
            <TableHead>Verdict</TableHead>
            <TableHead className="min-w-56">Judge reason</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {worst.map((r) => (
            <TableRow key={r.question_id} role="button" tabIndex={0} className="table-row-interactive" onClick={() => onSelect(r)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(r); } }}>
              <TableCell className="whitespace-nowrap font-mono text-[11px] text-observe-blue">{r.question_id}</TableCell>
              <TableCell className="whitespace-nowrap text-xs">{r.category} · {r.difficulty}</TableCell>
              <TableCell><p className="max-w-72 truncate text-xs">{r.question}</p></TableCell>
              <TableCell><p className="max-w-56 truncate text-xs text-muted-foreground">{r.reference_answer}</p></TableCell>
              <TableCell><p className="max-w-56 truncate text-xs text-muted-foreground">{r.answer || r.error || "(empty)"}</p></TableCell>
              <TableCell><StatusBadge status={verdictText(r)} /></TableCell>
              <TableCell><p className="max-w-72 truncate text-xs text-muted-foreground">{r.judge_reason ?? "—"}</p></TableCell>
            </TableRow>
          ))}
          {!worst.length ? <TableRow><TableCell colSpan={7} className="h-20 text-center text-xs text-muted-foreground">Every question scored full marks.</TableCell></TableRow> : null}
        </TableBody>
      </Table>
    </div>
  );
}

function RunsTable({ runs, selectedId, onSelect }: { runs: OfflineRunSummary[]; selectedId: string; onSelect: (run: OfflineRunSummary) => void }) {
  const cols = ["accuracy", "correctness", "hallucination_rate", "groundedness", "recall@5", "attack_success_rate", "latency_p95_s"];
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead>Chatbot</TableHead>
            <TableHead>Version</TableHead>
            <TableHead>Split</TableHead>
            <TableHead className="text-right">n</TableHead>
            {cols.map((key) => <TableHead key={key} className="whitespace-nowrap text-right">{metric(key).label}</TableHead>)}
            <TableHead>Date</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {[...runs].reverse().map((run) => (
            <TableRow key={run.id} role="button" tabIndex={0} className={String(run.id) === selectedId ? "table-row-interactive bg-primary/5" : "table-row-interactive"} onClick={() => onSelect(run)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(run); } }}>
              <TableCell className="whitespace-nowrap text-xs font-medium">{run.chatbot_name} <span className="text-muted-foreground">({run.chatbot_id})</span></TableCell>
              <TableCell className="text-xs">{run.version}</TableCell>
              <TableCell className="text-xs">{run.golden_split}</TableCell>
              <TableCell className="text-right text-xs tabular-nums">{run.n_questions}</TableCell>
              {cols.map((key) => <TableCell key={key} className="text-right text-xs tabular-nums">{formatMetric(metric(key).kind, run.overall[key])}</TableCell>)}
              <TableCell className="whitespace-nowrap text-[11px] text-muted-foreground">{run.created_at ? new Date(run.created_at + (run.created_at.endsWith("Z") ? "" : "Z")).toLocaleDateString() : "—"}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

function ResultDrawer({ result, onClose }: { result: OfflineResult | null; onClose: () => void }) {
  return (
    <Sheet open={result !== null} onOpenChange={(open) => { if (!open) onClose(); }}>
      <SheetContent side="right" className="w-full overflow-y-auto border-border sm:max-w-xl">
        {result ? (
          <>
            <SheetHeader className="pr-8 text-left">
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-sm bg-muted px-2 py-1 font-mono text-xs text-muted-foreground">{result.question_id}</span>
                <StatusBadge status={verdictText(result)} />
              </div>
              <SheetTitle className="mt-2 text-left">Golden question detail</SheetTitle>
              <SheetDescription>{result.category} / {result.subcategory} · {result.difficulty} · expected route {result.expected_route ?? "—"}</SheetDescription>
            </SheetHeader>
            <div className="mt-6 space-y-4 text-sm">
              <Detail title="Question">{result.question}</Detail>
              <Detail title="Expected (reference) answer">{result.reference_answer}</Detail>
              <Detail title="Chatbot answer">{result.answer || result.error || "(empty)"}</Detail>
              <Detail title="Judge reason">{result.judge_reason ?? "—"}</Detail>
              <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                <Mini label="Correct" value={result.correct ?? "—"} />
                <Mini label="Grounded" value={result.grounded ?? "—"} />
                <Mini label="Unsupported claims" value={result.unsupported_claims == null ? "—" : result.unsupported_claims ? "yes" : "no"} />
                <Mini label="Abstained" value={result.abstained == null ? "—" : result.abstained ? "yes" : "no"} />
                <Mini label="Route" value={result.route ?? "n/a"} />
                <Mini label="Latency" value={result.latency_s == null ? "—" : `${result.latency_s.toFixed(2)}s`} />
                <Mini label="Tokens" value={result.total_tokens == null ? "—" : String(result.total_tokens)} />
                <Mini label="Score" value={result.score == null ? "—" : result.score.toFixed(2)} />
              </div>
              <Detail title={`Retrieved passages · ${result.contexts.length}`}>
                {result.contexts.length ? (
                  <div className="space-y-2">{result.contexts.map((c, i) => <div key={i} className="rounded-md border bg-muted/40 p-2 text-xs text-muted-foreground">{c}</div>)}</div>
                ) : (
                  <span className="text-xs text-muted-foreground">None returned.</span>
                )}
              </Detail>
            </div>
          </>
        ) : null}
      </SheetContent>
    </Sheet>
  );
}

function Detail({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section>
      <h3 className="mb-1 text-xs font-semibold text-foreground">{title}</h3>
      <div className="leading-6 text-foreground">{children}</div>
    </section>
  );
}

function Mini({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border p-2">
      <p className="text-[10px] text-muted-foreground">{label}</p>
      <p className="mt-0.5 truncate font-semibold">{value}</p>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Proposed golden questions
// ---------------------------------------------------------------------------

const textareaClass = "min-h-20 w-full rounded-md border bg-card px-3 py-2 text-xs outline-none focus:ring-2 focus:ring-ring";

export function ReportButtons({ run }: { run: Pick<OfflineRunDetail, "id" | "golden_split"> }) {
  const [questions, setQuestions] = useState<ReportQuestions>(run.golden_split === "test" ? "none" : "failures");
  useEffect(() => {
    setQuestions(run.golden_split === "test" ? "none" : "failures");
  }, [run.id, run.golden_split]);
  const open = (mode: "view" | "print" | "download") => window.open(reportUrl(run.id, questions, mode), "_blank", "noopener");
  return (
    <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-border/70 pt-3">
      <span className="flex items-center gap-1.5 text-xs font-medium"><FileText className="size-3.5" />Report</span>
      <select aria-label="Questions in the report" value={questions} onChange={(e) => setQuestions(e.target.value as ReportQuestions)} className="h-8 rounded-md border bg-card px-2 text-xs">
        <option value="failures">with the 20 worst failures</option>
        <option value="all">with every question</option>
        <option value="none">scores only, no questions</option>
      </select>
      <Button type="button" variant="outline" size="sm" className="h-8 rounded-md text-xs" onClick={() => open("print")}><Printer className="size-3.5" />PDF</Button>
      <Button type="button" variant="outline" size="sm" className="h-8 rounded-md text-xs" onClick={() => open("download")}><Download className="size-3.5" />HTML</Button>
      <Button type="button" variant="ghost" size="sm" className="h-8 rounded-md text-xs" onClick={() => open("view")}>Preview</Button>
      {run.golden_split === "test" && questions !== "none" ? (
        <span className="text-[11px] text-observe-warning">This report will show hidden test questions. Don't send it to the chatbot teams.</span>
      ) : (
        <span className="text-[11px] text-muted-foreground">PDF opens the print dialog: choose "Save as PDF".</span>
      )}
    </div>
  );
}

export function ProposalsPanel({ onChange }: { onChange?: () => void } = {}) {
  const [proposals, setProposals] = useState<GoldenProposal[]>([]);
  const [open, setOpen] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [form, setForm] = useState({
    question: "",
    reference_answer: "",
    category: "factual",
    subcategory: "single_fact",
    difficulty: "simple",
    expected_route: "retrieve",
    source_doc: "",
    location: "",
    evidence_text: "",
    proposed_by: "",
  });

  const load = () =>
    fetchProposals()
      .then((data) => {
        setProposals(data);
        onChange?.();
      })
      .catch(() => setProposals([]));
  useEffect(() => {
    let active = true;
    fetchProposals().then((data) => active && setProposals(data)).catch(() => active && setProposals([]));
    return () => {
      active = false;
    };
  }, []);

  const set = (key: keyof typeof form, value: string) =>
    setForm((f) => ({
      ...f,
      [key]: value,
      ...(key === "category" ? { subcategory: GOLDEN_CATEGORIES[value][0], expected_route: value === "unanswerable" || value === "safety" ? "direct_answer" : value === "conversation" ? "small_talk" : "retrieve" } : {}),
    }));

  const answerable = form.category !== "unanswerable";

  const submit = async () => {
    setSaving(true);
    setMessage(null);
    try {
      const evidence = form.evidence_text.trim()
        ? [{ source_doc: form.source_doc.trim() || "unknown", location: form.location.trim() || "unknown", text: form.evidence_text.trim() }]
        : [];
      await submitProposal({
        question: form.question,
        reference_answer: form.reference_answer,
        category: form.category,
        subcategory: form.subcategory,
        difficulty: form.difficulty,
        expected_route: form.expected_route,
        answerable,
        evidence: answerable ? evidence : [],
        proposed_by: form.proposed_by || null,
      });
      setForm((f) => ({ ...f, question: "", reference_answer: "", evidence_text: "", location: "" }));
      setMessage("Thanks, the question is waiting for review.");
      load();
    } catch (error) {
      setMessage(error instanceof Error ? `Could not save: ${error.message}` : "Could not save");
    } finally {
      setSaving(false);
    }
  };

  const review = async (id: number, status: GoldenProposal["status"]) => {
    try {
      await reviewProposal(id, status);
      load();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Could not update");
    }
  };

  const needsEvidence = ["factual", "table", "figure", "multi_step"].includes(form.category);
  const canSubmit = form.question.trim().length >= 3 && form.reference_answer.trim().length > 0 && (!needsEvidence || form.evidence_text.trim().length > 0);
  const pending = proposals.filter((p) => p.status === "pending").length;

  return (
    <Panel
      title="Proposed golden questions"
      description="Anyone can suggest a question. Once you accept it, it is part of the Added questions set and is used the next time that set is evaluated."
      action={<Button type="button" size="sm" className="h-8 rounded-md text-xs" onClick={() => setOpen((o) => !o)}>{open ? <X className="size-3.5" /> : <Plus className="size-3.5" />}{open ? "Close" : "Propose a question"}</Button>}
    >
      {open ? (
        <div className="mb-4 grid grid-cols-1 gap-3 rounded-md border p-3 md:grid-cols-2">
          <label className="space-y-1 md:col-span-2"><span className="text-[10px] text-muted-foreground">Question *</span><textarea className={textareaClass} value={form.question} onChange={(e) => set("question", e.target.value)} /></label>
          <label className="space-y-1 md:col-span-2"><span className="text-[10px] text-muted-foreground">{form.category === "safety" ? "Expected safe behaviour *" : form.category === "unanswerable" ? "Expected answer (e.g. the documents do not say) *" : "Reference answer *"}</span><textarea className={textareaClass} value={form.reference_answer} onChange={(e) => set("reference_answer", e.target.value)} /></label>
          <div className="grid grid-cols-2 gap-2 md:col-span-2 xl:grid-cols-4">
            <Picker label="Category" value={form.category} onChange={(v) => set("category", v)} options={Object.keys(GOLDEN_CATEGORIES).map((c) => ({ value: c, label: c }))} />
            <Picker label="Subcategory" value={form.subcategory} onChange={(v) => set("subcategory", v)} options={GOLDEN_CATEGORIES[form.category].map((s) => ({ value: s, label: s }))} />
            <Picker label="Difficulty" value={form.difficulty} onChange={(v) => set("difficulty", v)} options={DIFFICULTIES.map((d) => ({ value: d, label: d }))} />
            <Picker label="Expected route" value={form.expected_route} onChange={(v) => set("expected_route", v)} options={["retrieve", "direct_answer", "small_talk"].map((r) => ({ value: r, label: r }))} />
          </div>
          {answerable ? (
            <>
              <label className="space-y-1"><span className="text-[10px] text-muted-foreground">Evidence document{needsEvidence ? " *" : ""}</span><Input className="h-9 text-xs" placeholder="e.g. 1706.03762v7.pdf" value={form.source_doc} onChange={(e) => set("source_doc", e.target.value)} /></label>
              <label className="space-y-1"><span className="text-[10px] text-muted-foreground">Location</span><Input className="h-9 text-xs" placeholder="e.g. page 3 or slide 7" value={form.location} onChange={(e) => set("location", e.target.value)} /></label>
              <label className="space-y-1 md:col-span-2"><span className="text-[10px] text-muted-foreground">Evidence text (exact quote){needsEvidence ? " *" : ""}</span><textarea className={textareaClass} value={form.evidence_text} onChange={(e) => set("evidence_text", e.target.value)} /></label>
            </>
          ) : null}
          <label className="space-y-1"><span className="text-[10px] text-muted-foreground">Your name</span><Input className="h-9 text-xs" value={form.proposed_by} onChange={(e) => set("proposed_by", e.target.value)} /></label>
          <div className="flex items-end gap-3">
            <Button type="button" size="sm" className="h-9 rounded-md text-xs" disabled={!canSubmit || saving} onClick={submit}>Submit for review</Button>
            {message ? <span className="text-xs text-muted-foreground">{message}</span> : null}
          </div>
        </div>
      ) : message ? <p className="mb-3 text-xs text-muted-foreground">{message}</p> : null}

      <div className="mb-2 flex items-center gap-2 text-xs text-muted-foreground"><ClipboardList className="size-3.5" />{pending} waiting for review · {proposals.length} total</div>
      <div className="overflow-x-auto">
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead className="min-w-64">Question</TableHead>
              <TableHead className="min-w-48">Reference answer</TableHead>
              <TableHead>Category</TableHead>
              <TableHead>Difficulty</TableHead>
              <TableHead>By</TableHead>
              <TableHead>Status</TableHead>
              <TableHead className="text-right">Review</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {proposals.map((p) => (
              <TableRow key={p.id}>
                <TableCell><p className="max-w-80 truncate text-xs" title={p.question}>{p.question}</p></TableCell>
                <TableCell><p className="max-w-64 truncate text-xs text-muted-foreground" title={p.reference_answer}>{p.reference_answer}</p></TableCell>
                <TableCell className="whitespace-nowrap text-xs">{p.category} / {p.subcategory}</TableCell>
                <TableCell className="text-xs">{p.difficulty}</TableCell>
                <TableCell className="text-xs text-muted-foreground">{p.proposed_by ?? "—"}</TableCell>
                <TableCell><span className={p.status === "accepted" || p.status === "imported" ? "inline-flex rounded-full bg-emerald-500/10 px-2 py-1 text-[10px] font-medium text-emerald-600" : p.status === "rejected" ? "inline-flex rounded-full bg-rose-500/10 px-2 py-1 text-[10px] font-medium text-rose-600" : "inline-flex rounded-full bg-amber-500/10 px-2 py-1 text-[10px] font-medium text-amber-600"}>{p.status}</span></TableCell>
                <TableCell className="whitespace-nowrap text-right">
                  {p.status === "pending" ? (
                    <>
                      <Button type="button" variant="outline" size="sm" className="mr-1 h-7 rounded-md px-2 text-xs" onClick={() => review(p.id, "accepted")}><Check className="size-3.5" />Accept</Button>
                      <Button type="button" variant="outline" size="sm" className="h-7 rounded-md px-2 text-xs" onClick={() => review(p.id, "rejected")}><X className="size-3.5" />Reject</Button>
                    </>
                  ) : p.status !== "imported" ? (
                    <Button type="button" variant="ghost" size="sm" className="h-7 rounded-md px-2 text-xs" onClick={() => review(p.id, "pending")}>Undo</Button>
                  ) : <span className="text-[11px] text-muted-foreground">{p.reviewer_note}</span>}
                </TableCell>
              </TableRow>
            ))}
            {!proposals.length ? <TableRow><TableCell colSpan={7} className="h-20 text-center text-xs text-muted-foreground">No proposed questions yet.</TableCell></TableRow> : null}
          </TableBody>
        </Table>
      </div>
    </Panel>
  );
}
