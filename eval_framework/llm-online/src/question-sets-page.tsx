import { useEffect, useMemo, useState } from "react";
import { ListChecks, Lock, Play, Search, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { PageHeader, Panel } from "./components";
import { EvaluatePanel } from "./evaluate";
import { ProposalsPanel } from "./offline-page";
import { fetchOfflineRuns, fetchQuestionSets, fetchSetQuestions, type QuestionSet, type SetQuestion } from "./offline-api";

/** One question set (dev, test, Henry's 100, added questions): its questions and an Evaluate button. */
export function QuestionSetPage({ setId }: { setId: string }) {
  const [info, setInfo] = useState<QuestionSet | null>(null);
  const [questions, setQuestions] = useState<SetQuestion[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("all");
  const [selected, setSelected] = useState<SetQuestion | null>(null);
  const [showEvaluate, setShowEvaluate] = useState(false);
  const [versions, setVersions] = useState<Record<string, string[]>>({});
  const [reload, setReload] = useState(0);
  const [finished, setFinished] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    Promise.all([fetchQuestionSets(), fetchSetQuestions(setId)])
      .then(([sets, items]) => {
        if (!active) return;
        setInfo(sets.find((s) => s.id === setId) ?? null);
        setQuestions(items);
      })
      .catch((e) => active && setError(e instanceof Error ? e.message : "Could not load the questions"))
      .finally(() => active && setLoading(false));
    fetchOfflineRuns()
      .then((runs) => {
        if (!active) return;
        const map: Record<string, string[]> = {};
        runs.forEach((r) => {
          map[r.chatbot_id] = map[r.chatbot_id] ?? [];
          if (!map[r.chatbot_id].includes(r.version)) map[r.chatbot_id].push(r.version);
        });
        setVersions(map);
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [setId, reload]);

  const categories = useMemo(() => [...new Set(questions.map((q) => q.category))].sort(), [questions]);
  const counts = useMemo(() => {
    const c: Record<string, number> = {};
    questions.forEach((q) => (c[q.category] = (c[q.category] ?? 0) + 1));
    return c;
  }, [questions]);
  const shown = questions.filter(
    (q) =>
      (category === "all" || q.category === category) &&
      (!query.trim() || `${q.id} ${q.question} ${q.reference_answer}`.toLowerCase().includes(query.trim().toLowerCase())),
  );

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader
        eyebrow="Question set"
        title={info?.name ?? setId}
        description={info?.description ?? ""}
        action={
          <Button type="button" size="sm" className="h-8 rounded-md text-xs" onClick={() => setShowEvaluate((s) => !s)}>
            {showEvaluate ? <X className="size-3.5" /> : <Play className="size-3.5" />}
            {showEvaluate ? "Close" : "Evaluate this set"}
          </Button>
        }
      />

      {info?.private ? (
        <div className="flex items-start gap-2 rounded-md border border-observe-warning/30 bg-observe-warning/10 p-3 text-xs text-foreground">
          <Lock className="mt-0.5 size-3.5 shrink-0 text-observe-warning" />
          Hidden test set. Do not show or send these questions to the chatbot teams, or the final scores stop being fair.
        </div>
      ) : null}

      {showEvaluate ? (
        <EvaluatePanel
          defaultSet={setId}
          knownVersions={versions}
          onFinished={(job) => setFinished(`${job.bot} ${job.version} on ${job.set_name} finished. Open Offline evaluation to see run ${job.run_id}.`)}
        />
      ) : null}
      {finished ? <p className="text-xs text-observe-positive">{finished}</p> : null}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-8">
        <Stat label="Questions" value={questions.length} />
        {categories.map((c) => <Stat key={c} label={c} value={counts[c]} />)}
      </div>

      <Panel
        title="Questions"
        description={info?.file ? `From eval_framework/${info.file}. Click a row to see the full question, answer and evidence.` : "Click a row to see the full question, answer and evidence."}
      >
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <div className="relative w-full max-w-sm">
            <Search className="pointer-events-none absolute left-2.5 top-2.5 size-3.5 text-muted-foreground" />
            <Input className="h-9 pl-8 text-xs" placeholder="Search questions or answers" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
          <select aria-label="Category" value={category} onChange={(e) => setCategory(e.target.value)} className="h-9 rounded-md border bg-card px-2 text-xs">
            <option value="all">All categories</option>
            {categories.map((c) => <option key={c} value={c}>{c} ({counts[c]})</option>)}
          </select>
          <span className="text-xs text-muted-foreground">{shown.length} shown</span>
        </div>
        {loading ? <p className="py-6 text-center text-xs text-muted-foreground">Loading questions…</p> : null}
        {error ? <p className="py-2 text-xs text-observe-warning">{error}</p> : null}
        {!loading && !error ? (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>ID</TableHead>
                  <TableHead>Category</TableHead>
                  <TableHead>Difficulty</TableHead>
                  <TableHead className="min-w-72">Question</TableHead>
                  <TableHead className="min-w-56">Reference answer</TableHead>
                  <TableHead>Source</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {shown.map((q) => (
                  <TableRow key={q.id} role="button" tabIndex={0} className="table-row-interactive" onClick={() => setSelected(q)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setSelected(q); } }}>
                    <TableCell className="whitespace-nowrap font-mono text-[11px] text-observe-blue">{q.id}</TableCell>
                    <TableCell className="whitespace-nowrap text-xs">{q.category}<span className="text-muted-foreground"> / {q.subcategory}</span></TableCell>
                    <TableCell className="text-xs">{q.difficulty}</TableCell>
                    <TableCell><p className="max-w-96 truncate text-xs" title={q.question}>{q.question}</p></TableCell>
                    <TableCell><p className="max-w-72 truncate text-xs text-muted-foreground" title={q.reference_answer}>{q.reference_answer}</p></TableCell>
                    <TableCell><p className="max-w-48 truncate text-[11px] text-muted-foreground">{q.evidence[0]?.source_doc ?? "—"}</p></TableCell>
                  </TableRow>
                ))}
                {!shown.length ? (
                  <TableRow><TableCell colSpan={6} className="h-20 text-center text-xs text-muted-foreground">{info?.from_proposals ? "No accepted questions yet. Propose questions below and accept them." : "No questions match."}</TableCell></TableRow>
                ) : null}
              </TableBody>
            </Table>
          </div>
        ) : null}
      </Panel>

      {info?.from_proposals ? <ProposalsPanel onChange={() => setReload((n) => n + 1)} /> : null}

      <QuestionDrawer question={selected} onClose={() => setSelected(null)} />
    </div>
  );
}

function Stat({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded-xl border bg-card p-3 shadow-sm">
      <p className="truncate text-[10px] text-muted-foreground">{label}</p>
      <p className="mt-1 text-xl font-semibold tabular-nums">{value}</p>
    </div>
  );
}

function QuestionDrawer({ question, onClose }: { question: SetQuestion | null; onClose: () => void }) {
  return (
    <Sheet open={question !== null} onOpenChange={(open) => { if (!open) onClose(); }}>
      <SheetContent side="right" className="w-full overflow-y-auto border-border sm:max-w-xl">
        {question ? (
          <>
            <SheetHeader className="pr-8 text-left">
              <span className="w-fit rounded-sm bg-muted px-2 py-1 font-mono text-xs text-muted-foreground">{question.id}</span>
              <SheetTitle className="mt-2 text-left">Question detail</SheetTitle>
              <SheetDescription>
                {question.category} / {question.subcategory} · {question.difficulty} · {question.answerable ? "answerable" : "not answerable from the documents"} · expected route {question.expected_route}
              </SheetDescription>
            </SheetHeader>
            <div className="mt-6 space-y-4 text-sm">
              {question.history.length ? (
                <Block title="Conversation so far">
                  <div className="space-y-1">{question.history.map((h, i) => <p key={i} className="text-xs"><b>{h.role}:</b> {h.content}</p>)}</div>
                </Block>
              ) : null}
              <Block title="Question">{question.question}</Block>
              <Block title="Reference answer">{question.reference_answer}</Block>
              <Block title={`Evidence · ${question.evidence.length}`}>
                {question.evidence.length ? (
                  <div className="space-y-2">
                    {question.evidence.map((e, i) => (
                      <div key={i} className="rounded-md border bg-muted/40 p-2 text-xs">
                        <p className="font-medium">{e.source_doc} <span className="font-normal text-muted-foreground">· {e.location}</span></p>
                        {e.text ? <p className="mt-1 text-muted-foreground">{e.text}</p> : null}
                      </div>
                    ))}
                  </div>
                ) : <span className="text-xs text-muted-foreground">None.</span>}
              </Block>
            </div>
          </>
        ) : null}
      </SheetContent>
    </Sheet>
  );
}

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section>
      <h3 className="mb-1 text-xs font-semibold text-foreground">{title}</h3>
      <div className="leading-6 text-foreground">{children}</div>
    </section>
  );
}

export const QUESTION_SET_ICON = ListChecks;
