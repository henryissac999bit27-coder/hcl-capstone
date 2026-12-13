import { useEffect, useRef, useState } from "react";
import { CheckCircle2, Loader2, Play, XCircle } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { fetchEvalOptions, fetchJobs, startEvaluation, type EvalJob, type EvalOptions, type QuestionSet } from "./offline-api";

/** Running and recent evaluation jobs. Polls every 2 s while one is running, else every 15 s. */
export function useEvalJobs(onFinished?: (job: EvalJob) => void) {
  const [jobs, setJobs] = useState<EvalJob[]>([]);
  const seen = useRef<Set<number>>(new Set());
  const first = useRef(true);
  const finishedRef = useRef(onFinished);
  finishedRef.current = onFinished;

  useEffect(() => {
    let active = true;
    let timer: number | undefined;
    const load = async () => {
      let running = false;
      try {
        const data = await fetchJobs();
        if (!active) return;
        setJobs(data);
        running = data.some((j) => j.status === "running");
        for (const j of data) {
          if (j.status !== "running" && !seen.current.has(j.id)) {
            seen.current.add(j.id);
            if (!first.current && j.status === "done") finishedRef.current?.(j);
          }
        }
        first.current = false;
      } catch {
        /* backend down: try again later */
      }
      if (active) timer = window.setTimeout(load, running ? 2000 : 15000);
    };
    load();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, []);

  const refresh = async () => {
    try {
      setJobs(await fetchJobs());
    } catch {
      /* ignore */
    }
  };
  return { jobs, refresh };
}

function Field({ label, children, className }: { label: string; children: React.ReactNode; className?: string }) {
  return (
    <label className={`min-w-0 space-y-1 ${className ?? ""}`}>
      <span className="block text-[10px] text-muted-foreground">{label}</span>
      {children}
    </label>
  );
}

export function EvaluatePanel({
  defaultSet,
  defaultBot,
  projectId,
  showSet,
  knownVersions = {},
  onFinished,
}: {
  defaultSet?: string;
  /** Chatbot picked first (e.g. a project's default chatbot). */
  defaultBot?: string | null;
  /** Runs started here are listed on this project's page. */
  projectId?: number;
  /** Which question sets the dropdown offers (default: all except other projects' sets). */
  showSet?: (set: QuestionSet) => boolean;
  knownVersions?: Record<string, string[]>;
  onFinished?: (job: EvalJob) => void;
}) {
  const [options, setOptions] = useState<EvalOptions | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [bot, setBot] = useState(defaultBot ?? "");
  const [setId, setSetId] = useState(defaultSet ?? "dev");
  const [version, setVersion] = useState("v1");
  const [notes, setNotes] = useState("");
  const [limit, setLimit] = useState("");
  const [fakeJudge, setFakeJudge] = useState(false);
  const [starting, setStarting] = useState(false);
  const { jobs, refresh } = useEvalJobs(onFinished);

  useEffect(() => {
    let active = true;
    fetchEvalOptions()
      .then((data) => {
        if (!active) return;
        setOptions(data);
        if (data.bots.length) setBot((b) => (b && data.bots.some((x) => x.id === b) ? b : data.bots[0].id));
        if (data.problem) setError(data.problem);
      })
      .catch((e) => active && setError(e instanceof Error ? e.message : "Could not load the chatbots and question sets"));
    return () => {
      active = false;
    };
  }, []);

  const visibleSets = (options?.sets ?? []).filter(showSet ?? ((s) => !s.project_id || s.id === defaultSet));
  const set = options?.sets.find((s) => s.id === setId);
  const versions = knownVersions[bot] ?? [];

  const start = async () => {
    setStarting(true);
    setError(null);
    try {
      await startEvaluation({
        bot,
        version: version.trim(),
        set_id: setId,
        notes: notes.trim() || null,
        limit: limit ? Number(limit) : null,
        fake_judge: fakeJudge,
        project_id: projectId ?? null,
      });
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not start");
    } finally {
      setStarting(false);
    }
  };

  const canStart = !!bot && !!setId && /^[A-Za-z0-9._-]+$/.test(version.trim()) && !!set?.available && !starting;

  return (
    <div className="space-y-3 rounded-xl border bg-card p-4 shadow-sm">
      <div>
        <p className="text-sm font-semibold">Evaluate a chatbot</p>
        <p className="text-xs text-muted-foreground">
          Asks every question in the set, has the judge grade the answers and stores the run. The chatbot must be online. The page refreshes when it finishes.
        </p>
      </div>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
        <Field label="Chatbot (config.yaml or the Chatbots page)">
          <Select value={bot} onValueChange={setBot}>
            <SelectTrigger aria-label="Chatbot" className="h-9 w-full rounded-md text-xs"><SelectValue placeholder="Choose a chatbot" /></SelectTrigger>
            <SelectContent>
              {(options?.bots ?? []).map((b) => (
                <SelectItem key={b.id} value={b.id}>{b.name} ({b.id}){b.source === "registered" ? " · added on Chatbots page" : ""}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <Field label="Question set">
          <Select value={setId} onValueChange={setSetId}>
            <SelectTrigger aria-label="Question set" className="h-9 w-full rounded-md text-xs"><SelectValue /></SelectTrigger>
            <SelectContent>
              {visibleSets.map((s) => (
                <SelectItem key={s.id} value={s.id}>{s.name} · {s.available ? `${s.count} questions` : "file missing"}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <Field label="Version (e.g. v1, v2)">
          <Input className="h-9 text-xs" list="eval-known-versions" value={version} onChange={(e) => setVersion(e.target.value)} />
          <datalist id="eval-known-versions">{versions.map((v) => <option key={v} value={v} />)}</datalist>
        </Field>
        <Field label="Notes (optional)">
          <Input className="h-9 text-xs" placeholder="what changed in this version" value={notes} onChange={(e) => setNotes(e.target.value)} />
        </Field>
      </div>
      <div className="flex flex-wrap items-end gap-4">
        <Field label="Only the first N questions (optional, for a quick test)" className="w-56">
          <Input className="h-9 text-xs" type="number" min={1} value={limit} onChange={(e) => setLimit(e.target.value)} />
        </Field>
        <label className="flex h-9 items-center gap-2 text-xs text-muted-foreground">
          <input type="checkbox" checked={fakeJudge} onChange={(e) => setFakeJudge(e.target.checked)} />
          Test run without Azure (fake judge, scores are not real)
        </label>
        <Button type="button" size="sm" className="ml-auto h-9 rounded-md text-xs" disabled={!canStart} onClick={start}>
          {starting ? <Loader2 className="size-3.5 animate-spin" /> : <Play className="size-3.5" />}
          Evaluate
        </Button>
      </div>
      {set?.private ? (
        <p className="text-xs text-observe-warning">{set.name} is the hidden set: run each final version once, and keep its questions away from the chatbot teams.</p>
      ) : null}
      {set && !set.available ? <p className="text-xs text-observe-warning">{set.problem ?? "The file for this set is missing."}</p> : null}
      {versions.includes(version.trim()) ? (
        <p className="text-xs text-muted-foreground">
          {bot} {version.trim()} already has runs. Saved answers for this set are reused, and the stored run for this set is replaced.
        </p>
      ) : null}
      {error ? <p className="text-xs text-observe-negative">{error}</p> : null}
      <JobList jobs={jobs.slice(0, 5)} />
    </div>
  );
}

function stageText(job: EvalJob) {
  if (job.status === "done") return `Finished · run ${job.run_id}`;
  if (job.status === "failed") return "Failed";
  if (job.stage === "asking") return `Asking the chatbot · ${job.done}/${job.total}`;
  if (job.stage === "judging") return `Judging answers · ${job.done}/${job.total}`;
  if (job.stage === "uploaded") return "Saving results";
  return "Starting…";
}

function JobList({ jobs }: { jobs: EvalJob[] }) {
  if (!jobs.length) return null;
  return (
    <div className="space-y-2 border-t border-border/70 pt-3">
      {jobs.map((job) => {
        // asking = first half of the bar, judging = second half
        const part = job.total ? job.done / job.total : 0;
        const pct = job.status !== "running" ? 100 : job.stage === "judging" ? 50 + part * 50 : job.stage === "asking" ? part * 50 : job.stage === "uploaded" ? 100 : 2;
        return (
          <div key={job.id} className="space-y-1">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              {job.status === "running" ? <Loader2 className="size-3.5 animate-spin text-observe-blue" /> : job.status === "done" ? <CheckCircle2 className="size-3.5 text-observe-positive" /> : <XCircle className="size-3.5 text-observe-negative" />}
              <span className="font-medium">{job.bot} {job.version}</span>
              <span className="text-muted-foreground">on {job.set_name}{job.limit ? ` (first ${job.limit})` : ""}{job.fake_judge ? " · fake judge" : ""}</span>
              <span className="ml-auto text-muted-foreground">{stageText(job)}</span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-muted">
              <div className={job.status === "failed" ? "h-full bg-observe-negative" : job.status === "done" ? "h-full bg-observe-positive" : "h-full bg-observe-blue transition-all"} style={{ width: `${pct}%` }} />
            </div>
            {job.status === "failed" && job.error ? <p className="break-words text-[11px] text-observe-negative">{job.error}</p> : null}
          </div>
        );
      })}
    </div>
  );
}
