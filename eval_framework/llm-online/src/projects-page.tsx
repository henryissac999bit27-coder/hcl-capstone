import { Fragment, useEffect, useRef, useState } from "react";
import { ArrowLeft, Download, FileUp, FolderOpen, Loader2, Play, Plus, Trash2, Upload, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { PageHeader, Panel } from "./components";
import { EvaluatePanel } from "./evaluate";
import { ReportButtons } from "./offline-page";
import {
  addProjectQuestion,
  createProject,
  deleteProject,
  deleteProjectFile,
  deleteProjectQuestion,
  fetchEvalOptions,
  fetchProject,
  fetchProjectFiles,
  fetchProjectQuestions,
  fetchProjectRuns,
  fetchProjects,
  formatMetric,
  GOLDEN_CATEGORIES,
  importProjectQuestions,
  projectFileUrl,
  updateProject,
  uploadProjectFile,
  type OfflineRunSummary,
  type Project,
  type ProjectFile,
  type ProjectQuestion,
} from "./offline-api";

const ACCEPT = ".pdf,.docx,.doc,.pptx,.ppt,.txt,.md,.csv,.xlsx,.html";
const textareaClass = "min-h-16 w-full rounded-md border bg-card px-3 py-2 text-xs outline-none focus:ring-2 focus:ring-ring";
const msg = (e: unknown, fallback: string) => (e instanceof Error ? e.message : fallback);

function Field({ label, children, className }: { label: string; children: React.ReactNode; className?: string }) {
  return (
    <label className={`min-w-0 space-y-1 ${className ?? ""}`}>
      <span className="block text-[10px] text-muted-foreground">{label}</span>
      {children}
    </label>
  );
}

function useBots() {
  const [bots, setBots] = useState<{ id: string; name: string }[]>([]);
  useEffect(() => {
    fetchEvalOptions().then((o) => setBots(o.bots)).catch(() => undefined);
  }, []);
  return bots;
}

function size(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

// ---------------------------------------------------------------------------
// List of projects
// ---------------------------------------------------------------------------

export function ProjectsPage({ onOpen }: { onOpen: (id: number) => void }) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [form, setForm] = useState({ name: "", description: "", chatbot_id: "" });
  const [saving, setSaving] = useState(false);
  const bots = useBots();

  useEffect(() => {
    fetchProjects()
      .then(setProjects)
      .catch((e) => setError(msg(e, "Could not load the projects")))
      .finally(() => setLoading(false));
  }, []);

  const create = async () => {
    setSaving(true);
    setError(null);
    try {
      const p = await createProject({ name: form.name.trim(), description: form.description.trim() || null, chatbot_id: form.chatbot_id || null });
      onOpen(p.id);
    } catch (e) {
      setError(msg(e, "Could not create the project"));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader
        eyebrow="Evaluate"
        title="Projects"
        description="A project holds the documents a chatbot answers from, the questions to test it with, and its evaluation runs."
        action={
          creating ? null : (
            <Button type="button" size="sm" className="h-8 rounded-md text-xs" onClick={() => setCreating(true)}>
              <Plus className="size-3.5" />New project
            </Button>
          )
        }
      />

      {creating ? (
        <div className="space-y-3 rounded-xl border bg-card p-4 shadow-sm">
          <div className="flex items-start justify-between">
            <p className="text-sm font-semibold">New project</p>
            <Button type="button" variant="ghost" size="sm" className="h-7 rounded-md text-xs" onClick={() => setCreating(false)}><X className="size-3.5" /></Button>
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <Field label="Name">
              <Input className="h-9 text-xs" placeholder="e.g. HR policies" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
            </Field>
            <Field label="Chatbot to evaluate (you can change it later)">
              <select value={form.chatbot_id} onChange={(e) => setForm({ ...form, chatbot_id: e.target.value })} className="h-9 w-full rounded-md border bg-card px-2 text-xs">
                <option value="">Choose later</option>
                {bots.map((b) => <option key={b.id} value={b.id}>{b.name} ({b.id})</option>)}
              </select>
            </Field>
            <Field label="Description (optional)">
              <Input className="h-9 text-xs" value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} />
            </Field>
          </div>
          <p className="text-[11px] text-muted-foreground">Chatbot not in the list? Add its endpoint on the Chatbots page first.</p>
          <div className="flex justify-end">
            <Button type="button" size="sm" className="h-9 rounded-md text-xs" disabled={!form.name.trim() || saving} onClick={create}>
              {saving ? <Loader2 className="size-3.5 animate-spin" /> : null}Create project
            </Button>
          </div>
        </div>
      ) : null}

      {error ? <p className="text-xs text-observe-negative">{error}</p> : null}

      <Panel title="Projects" description="Click a project to upload documents, add questions and evaluate.">
        {loading ? <p className="py-6 text-center text-xs text-muted-foreground">Loading…</p> : null}
        {!loading ? (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Name</TableHead>
                  <TableHead>Chatbot</TableHead>
                  <TableHead className="text-right">Documents</TableHead>
                  <TableHead className="text-right">Questions</TableHead>
                  <TableHead className="text-right">Runs</TableHead>
                  <TableHead>Created</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {projects.map((p) => (
                  <TableRow key={p.id} role="button" tabIndex={0} className="table-row-interactive" onClick={() => onOpen(p.id)} onKeyDown={(e) => { if (e.key === "Enter") onOpen(p.id); }}>
                    <TableCell className="text-xs font-medium">{p.name}{p.description ? <span className="block font-normal text-muted-foreground">{p.description}</span> : null}</TableCell>
                    <TableCell className="font-mono text-[11px] text-muted-foreground">{p.chatbot_id ?? "—"}</TableCell>
                    <TableCell className="text-right text-xs tabular-nums">{p.files}</TableCell>
                    <TableCell className="text-right text-xs tabular-nums">{p.questions}</TableCell>
                    <TableCell className="text-right text-xs tabular-nums">{p.runs}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">{p.created_at ? new Date(p.created_at + "Z").toLocaleDateString() : "—"}</TableCell>
                  </TableRow>
                ))}
                {!projects.length ? (
                  <TableRow><TableCell colSpan={6} className="h-16 text-center text-xs text-muted-foreground">No projects yet. Press "New project".</TableCell></TableRow>
                ) : null}
              </TableBody>
            </Table>
          </div>
        ) : null}
      </Panel>
    </div>
  );
}

// ---------------------------------------------------------------------------
// One project
// ---------------------------------------------------------------------------

export function ProjectPage({ projectId, onBack }: { projectId: number; onBack: () => void }) {
  const [project, setProject] = useState<Project | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [runsKey, setRunsKey] = useState(0);
  const [questionsKey, setQuestionsKey] = useState(0);
  const [showEvaluate, setShowEvaluate] = useState(false);
  const bots = useBots();

  const reload = () => fetchProject(projectId).then(setProject).catch((e) => setError(msg(e, "Could not load the project")));
  useEffect(() => {
    reload();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  const changeBot = async (chatbot_id: string) => {
    if (!project) return;
    try {
      setProject(await updateProject(project.id, { name: project.name, description: project.description, chatbot_id: chatbot_id || null }));
    } catch (e) {
      setError(msg(e, "Could not save"));
    }
  };

  const remove = async () => {
    if (!project || !window.confirm(`Delete project "${project.name}" with its documents and questions? Its runs stay on the Offline evaluation page.`)) return;
    try {
      await deleteProject(project.id);
      onBack();
    } catch (e) {
      setError(msg(e, "Could not delete"));
    }
  };

  if (!project) {
    return <div className="mx-auto max-w-[1600px] space-y-3"><BackLink onBack={onBack} />{error ? <p className="text-xs text-observe-negative">{error}</p> : <p className="text-xs text-muted-foreground">Loading…</p>}</div>;
  }

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <BackLink onBack={onBack} />
      <PageHeader
        eyebrow="Project"
        title={project.name}
        description={project.description ?? undefined}
        action={
          <div className="flex flex-wrap items-center gap-2">
            <Button type="button" size="sm" className="h-8 rounded-md text-xs" onClick={() => setShowEvaluate((s) => !s)}>
              {showEvaluate ? <X className="size-3.5" /> : <Play className="size-3.5" />}{showEvaluate ? "Close" : "Evaluate"}
            </Button>
            <Button type="button" variant="ghost" size="sm" className="h-8 rounded-md text-xs text-observe-negative" onClick={remove}><Trash2 className="size-3.5" />Delete</Button>
          </div>
        }
      />
      {error ? <p className="text-xs text-observe-negative">{error}</p> : null}

      <div className="flex flex-wrap items-end gap-3 rounded-xl border bg-card p-3 shadow-sm">
        <Field label="Chatbot this project evaluates" className="w-80">
          <select aria-label="Project chatbot" value={project.chatbot_id ?? ""} onChange={(e) => changeBot(e.target.value)} className="h-9 w-full rounded-md border bg-card px-2 text-xs">
            <option value="">Not chosen</option>
            {bots.map((b) => <option key={b.id} value={b.id}>{b.name} ({b.id})</option>)}
            {project.chatbot_id && !bots.some((b) => b.id === project.chatbot_id) ? <option value={project.chatbot_id}>{project.chatbot_id} (removed)</option> : null}
          </select>
        </Field>
        <p className="pb-2 text-[11px] text-muted-foreground">Add or test chatbot endpoints on the Chatbots page.</p>
      </div>

      {showEvaluate ? (
        <EvaluatePanel
          key={`${project.chatbot_id}-${questionsKey}`}
          defaultSet={project.set_id}
          defaultBot={project.chatbot_id}
          projectId={project.id}
          showSet={(s) => !s.project_id || s.project_id === project.id}
          onFinished={() => {
            setRunsKey((n) => n + 1);
            reload();
          }}
        />
      ) : null}

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[2fr_3fr]">
        <FilesPanel projectId={project.id} onChange={reload} />
        <RunsPanel projectId={project.id} reloadKey={runsKey} />
      </div>
      <QuestionsPanel projectId={project.id} onChange={() => { setQuestionsKey((n) => n + 1); reload(); }} />
    </div>
  );
}

function BackLink({ onBack }: { onBack: () => void }) {
  return (
    <button type="button" onClick={onBack} className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground">
      <ArrowLeft className="size-3.5" />All projects
    </button>
  );
}

function FilesPanel({ projectId, onChange }: { projectId: number; onChange: () => void }) {
  const [files, setFiles] = useState<ProjectFile[]>([]);
  const [uploading, setUploading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const load = () => fetchProjectFiles(projectId).then(setFiles).catch((e) => setError(msg(e, "Could not load the files")));
  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  const upload = async (list: FileList | null) => {
    if (!list?.length) return;
    setError(null);
    const problems: string[] = [];
    for (const file of Array.from(list)) {
      setUploading(file.name);
      try {
        await uploadProjectFile(projectId, file);
      } catch (e) {
        problems.push(`${file.name}: ${msg(e, "upload failed")}`);
      }
    }
    setUploading(null);
    if (problems.length) setError(problems.join(" · "));
    if (input.current) input.current.value = "";
    load();
    onChange();
  };

  const remove = async (f: ProjectFile) => {
    if (!window.confirm(`Delete ${f.filename}?`)) return;
    try {
      await deleteProjectFile(projectId, f.id);
      load();
      onChange();
    } catch (e) {
      setError(msg(e, "Could not delete"));
    }
  };

  return (
    <Panel
      title={`Documents · ${files.length}`}
      description="The files the chatbot answers from (PDF, Word, PowerPoint, text, up to 50 MB each). Questions can name them as their source."
      action={
        <>
          <input ref={input} type="file" multiple accept={ACCEPT} className="hidden" onChange={(e) => upload(e.target.files)} />
          <Button type="button" variant="outline" size="sm" className="h-8 rounded-md text-xs" disabled={!!uploading} onClick={() => input.current?.click()}>
            {uploading ? <Loader2 className="size-3.5 animate-spin" /> : <Upload className="size-3.5" />}Upload
          </Button>
        </>
      }
    >
      {uploading ? <p className="mb-2 text-xs text-muted-foreground">Uploading {uploading}…</p> : null}
      {error ? <p className="mb-2 text-xs text-observe-negative">{error}</p> : null}
      {files.length ? (
        <ul className="divide-y divide-border/70">
          {files.map((f) => (
            <li key={f.id} className="flex items-center gap-2 py-2 text-xs">
              <FolderOpen className="size-3.5 shrink-0 text-muted-foreground" />
              <span className="min-w-0 flex-1 truncate" title={f.filename}>{f.filename}</span>
              <span className="text-[11px] text-muted-foreground">{size(f.size_bytes)}</span>
              <a href={projectFileUrl(projectId, f.id)} className="text-muted-foreground hover:text-foreground" title="Download"><Download className="size-3.5" /></a>
              <button type="button" onClick={() => remove(f)} className="text-muted-foreground hover:text-observe-negative" title="Delete"><Trash2 className="size-3.5" /></button>
            </li>
          ))}
        </ul>
      ) : (
        <button type="button" onClick={() => input.current?.click()} className="flex w-full flex-col items-center gap-1 rounded-md border border-dashed py-6 text-xs text-muted-foreground hover:bg-muted/40">
          <FileUp className="size-5" />No documents yet. Click to upload.
        </button>
      )}
    </Panel>
  );
}

function RunsPanel({ projectId, reloadKey }: { projectId: number; reloadKey: number }) {
  const [runs, setRuns] = useState<OfflineRunSummary[]>([]);
  const [open, setOpen] = useState<number | null>(null);
  useEffect(() => {
    fetchProjectRuns(projectId).then(setRuns).catch(() => setRuns([]));
  }, [projectId, reloadKey]);

  return (
    <Panel title={`Runs · ${runs.length}`} description="Evaluations started from this project. Click a run for its report. Full details are on the Offline evaluation page.">
      {runs.length ? (
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>Run</TableHead>
                <TableHead>Chatbot · version</TableHead>
                <TableHead>Question set</TableHead>
                <TableHead className="text-right">Accuracy</TableHead>
                <TableHead className="text-right">Hallucination</TableHead>
                <TableHead>Date</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {runs.map((r) => (
                <Fragment key={r.id}>
                  <TableRow role="button" tabIndex={0} className="table-row-interactive" onClick={() => setOpen(open === r.id ? null : r.id)}>
                    <TableCell className="font-mono text-[11px] text-observe-blue">#{r.id}</TableCell>
                    <TableCell className="text-xs">{r.chatbot_name} · {r.version}{r.judge_model === "fake-judge" ? <span className="text-muted-foreground"> (fake judge)</span> : null}</TableCell>
                    <TableCell className="text-xs">{r.golden_split} <span className="text-muted-foreground">({r.n_questions})</span></TableCell>
                    <TableCell className="text-right text-xs tabular-nums">{formatMetric("pct", r.overall.accuracy)}</TableCell>
                    <TableCell className="text-right text-xs tabular-nums">{formatMetric("pct", r.overall.hallucination_rate)}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">{r.created_at ? new Date(r.created_at + "Z").toLocaleString() : "—"}</TableCell>
                  </TableRow>
                  {open === r.id ? (
                    <TableRow className="hover:bg-transparent">
                      <TableCell colSpan={6} className="pt-0"><ReportButtons run={r} /></TableCell>
                    </TableRow>
                  ) : null}
                </Fragment>
              ))}
            </TableBody>
          </Table>
        </div>
      ) : <p className="py-4 text-center text-xs text-muted-foreground">No runs yet. Press Evaluate at the top.</p>}
    </Panel>
  );
}

const EMPTY_Q = { question: "", reference_answer: "", category: "factual", difficulty: "unrated", source_doc: "", location: "", evidence_text: "" };

function QuestionsPanel({ projectId, onChange }: { projectId: number; onChange: () => void }) {
  const [questions, setQuestions] = useState<ProjectQuestion[]>([]);
  const [files, setFiles] = useState<ProjectFile[]>([]);
  const [mode, setMode] = useState<"none" | "add" | "import">("none");
  const [form, setForm] = useState(EMPTY_Q);
  const [importText, setImportText] = useState("");
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const importFile = useRef<HTMLInputElement>(null);

  const load = () => fetchProjectQuestions(projectId).then(setQuestions).catch((e) => setError(msg(e, "Could not load the questions")));
  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);
  useEffect(() => {
    if (mode === "add") fetchProjectFiles(projectId).then(setFiles).catch(() => undefined);
  }, [mode, projectId]);

  const unanswerable = form.category === "unanswerable";

  const add = async () => {
    setBusy(true);
    setError(null);
    try {
      await addProjectQuestion(projectId, {
        question: form.question.trim(),
        reference_answer: form.reference_answer.trim(),
        category: form.category,
        subcategory: null,
        difficulty: form.difficulty,
        answerable: !unanswerable,
        source_doc: unanswerable ? null : form.source_doc || null,
        location: unanswerable ? null : form.location.trim() || null,
        evidence_text: unanswerable ? null : form.evidence_text.trim() || null,
      });
      setForm({ ...EMPTY_Q, category: form.category, difficulty: form.difficulty, source_doc: form.source_doc });
      setNote("Question added. Add another, or close the form.");
      load();
      onChange();
    } catch (e) {
      setError(msg(e, "Could not add the question"));
    } finally {
      setBusy(false);
    }
  };

  const runImport = async (text: string) => {
    setBusy(true);
    setError(null);
    try {
      const res = await importProjectQuestions(projectId, text);
      setNote(`Added ${res.added} question${res.added === 1 ? "" : "s"}.${res.problems.length ? ` Skipped: ${res.problems.join("; ")}` : ""}`);
      setImportText("");
      load();
      onChange();
    } catch (e) {
      setError(msg(e, "Import failed"));
    } finally {
      setBusy(false);
    }
  };

  const remove = async (q: ProjectQuestion) => {
    try {
      await deleteProjectQuestion(projectId, q.id);
      load();
      onChange();
    } catch (e) {
      setError(msg(e, "Could not delete"));
    }
  };

  return (
    <Panel
      title={`Questions · ${questions.length}`}
      description="This project's own question set. Each needs the question and the correct answer. You can also skip this and evaluate on an existing set (dev, Henry's 100, …)."
      action={
        <div className="flex gap-2">
          <Button type="button" variant={mode === "add" ? "default" : "outline"} size="sm" className="h-8 rounded-md text-xs" onClick={() => { setMode(mode === "add" ? "none" : "add"); setNote(null); }}>
            <Plus className="size-3.5" />Add question
          </Button>
          <Button type="button" variant={mode === "import" ? "default" : "outline"} size="sm" className="h-8 rounded-md text-xs" onClick={() => { setMode(mode === "import" ? "none" : "import"); setNote(null); }}>
            <Upload className="size-3.5" />Import JSONL
          </Button>
        </div>
      }
    >
      {mode === "add" ? (
        <div className="mb-4 space-y-3 rounded-md border bg-muted/30 p-3">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <Field label="Question">
              <textarea className={textareaClass} value={form.question} onChange={(e) => setForm({ ...form, question: e.target.value })} />
            </Field>
            <Field label={unanswerable ? "Correct answer (e.g. the documents do not say)" : "Correct answer"}>
              <textarea className={textareaClass} value={form.reference_answer} onChange={(e) => setForm({ ...form, reference_answer: e.target.value })} />
            </Field>
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
            <Field label="Category">
              <select value={form.category} onChange={(e) => setForm({ ...form, category: e.target.value })} className="h-9 w-full rounded-md border bg-card px-2 text-xs">
                {Object.keys(GOLDEN_CATEGORIES).map((c) => <option key={c} value={c}>{c === "unanswerable" ? "unanswerable (not in the documents)" : c}</option>)}
              </select>
            </Field>
            <Field label="Difficulty">
              <select value={form.difficulty} onChange={(e) => setForm({ ...form, difficulty: e.target.value })} className="h-9 w-full rounded-md border bg-card px-2 text-xs">
                {["unrated", "simple", "medium", "hard"].map((d) => <option key={d} value={d}>{d}</option>)}
              </select>
            </Field>
            {!unanswerable ? (
              <>
                <Field label="Source document (optional)">
                  <select value={form.source_doc} onChange={(e) => setForm({ ...form, source_doc: e.target.value })} className="h-9 w-full rounded-md border bg-card px-2 text-xs">
                    <option value="">—</option>
                    {files.map((f) => <option key={f.id} value={f.filename}>{f.filename}</option>)}
                  </select>
                </Field>
                <Field label="Page or section (optional)">
                  <Input className="h-9 text-xs" placeholder="p. 4" value={form.location} onChange={(e) => setForm({ ...form, location: e.target.value })} />
                </Field>
              </>
            ) : null}
          </div>
          {!unanswerable ? (
            <Field label="Passage that contains the answer (optional, improves the retrieval metrics)">
              <textarea className={textareaClass} value={form.evidence_text} onChange={(e) => setForm({ ...form, evidence_text: e.target.value })} />
            </Field>
          ) : null}
          <div className="flex justify-end">
            <Button type="button" size="sm" className="h-9 rounded-md text-xs" disabled={busy || form.question.trim().length < 3 || !form.reference_answer.trim()} onClick={add}>
              {busy ? <Loader2 className="size-3.5 animate-spin" /> : <Plus className="size-3.5" />}Add
            </Button>
          </div>
        </div>
      ) : null}

      {mode === "import" ? (
        <div className="mb-4 space-y-2 rounded-md border bg-muted/30 p-3">
          <p className="text-xs text-muted-foreground">
            One JSON object per line with at least "question" and "reference_answer". Our golden format and Henry's format (with "style") both work.
          </p>
          <textarea className={`${textareaClass} font-mono`} rows={5} placeholder='{"question": "How many leave days?", "reference_answer": "20 days"}' value={importText} onChange={(e) => setImportText(e.target.value)} />
          <div className="flex flex-wrap justify-end gap-2">
            <input ref={importFile} type="file" accept=".jsonl,.json,.txt" className="hidden" onChange={async (e) => { const f = e.target.files?.[0]; if (f) await runImport(await f.text()); e.target.value = ""; }} />
            <Button type="button" variant="outline" size="sm" className="h-9 rounded-md text-xs" disabled={busy} onClick={() => importFile.current?.click()}><FileUp className="size-3.5" />Choose a .jsonl file</Button>
            <Button type="button" size="sm" className="h-9 rounded-md text-xs" disabled={busy || !importText.trim()} onClick={() => runImport(importText)}>
              {busy ? <Loader2 className="size-3.5 animate-spin" /> : null}Import pasted lines
            </Button>
          </div>
        </div>
      ) : null}

      {note ? <p className="mb-2 text-xs text-observe-positive">{note}</p> : null}
      {error ? <p className="mb-2 text-xs text-observe-negative">{error}</p> : null}

      <div className="overflow-x-auto">
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>#</TableHead>
              <TableHead>Category</TableHead>
              <TableHead className="min-w-72">Question</TableHead>
              <TableHead className="min-w-56">Correct answer</TableHead>
              <TableHead>Source</TableHead>
              <TableHead />
            </TableRow>
          </TableHeader>
          <TableBody>
            {questions.map((q, i) => (
              <TableRow key={q.id}>
                <TableCell className="font-mono text-[11px] text-muted-foreground">{i + 1}</TableCell>
                <TableCell className="whitespace-nowrap text-xs">{q.category}<span className="text-muted-foreground"> · {q.difficulty}</span></TableCell>
                <TableCell><p className="max-w-96 truncate text-xs" title={q.question}>{q.question}</p></TableCell>
                <TableCell><p className="max-w-72 truncate text-xs text-muted-foreground" title={q.reference_answer}>{q.reference_answer}</p></TableCell>
                <TableCell><p className="max-w-48 truncate text-[11px] text-muted-foreground">{q.source_doc ?? "—"}{q.location ? ` · ${q.location}` : ""}</p></TableCell>
                <TableCell className="text-right">
                  <button type="button" onClick={() => remove(q)} className="text-muted-foreground hover:text-observe-negative" title="Delete"><Trash2 className="size-3.5" /></button>
                </TableCell>
              </TableRow>
            ))}
            {!questions.length ? (
              <TableRow><TableCell colSpan={6} className="h-16 text-center text-xs text-muted-foreground">No questions yet. Add or import some, or evaluate on an existing set.</TableCell></TableRow>
            ) : null}
          </TableBody>
        </Table>
      </div>
    </Panel>
  );
}
