import { Fragment, useEffect, useState } from "react";
import { CheckCircle2, Loader2, Pencil, Plug, Plus, Trash2, X, XCircle } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { PageHeader, Panel } from "./components";
import {
  createChatbot,
  deleteChatbot,
  fetchChatbots,
  fetchEvalOptions,
  testChatbot,
  testSavedChatbot,
  updateChatbot,
  type ChatbotInput,
  type ConnectionTest,
  type RegisteredChatbot,
} from "./offline-api";

const textareaClass = "min-h-20 w-full rounded-md border bg-card px-3 py-2 font-mono text-[11px] outline-none focus:ring-2 focus:ring-ring";
const DEFAULT_REQUEST = '{\n  "question": "{question}",\n  "history": "{history}"\n}';
const DEFAULT_RESPONSE = '{\n  "answer": "answer",\n  "contexts": "contexts",\n  "route": "route",\n  "tokens": "tokens"\n}';

interface FormState {
  name: string;
  bot_id: string;
  url: string;
  method: string;
  headerName: string;
  headerValue: string;
  advanced: boolean;
  request: string;
  response: string;
  contextsKey: string;
  timeout: string;
}

const EMPTY: FormState = {
  name: "",
  bot_id: "",
  url: "",
  method: "POST",
  headerName: "",
  headerValue: "",
  advanced: false,
  request: DEFAULT_REQUEST,
  response: DEFAULT_RESPONSE,
  contextsKey: "",
  timeout: "120",
};

function fromBot(b: RegisteredChatbot): FormState {
  const [headerName, headerValue] = Object.entries(b.headers)[0] ?? ["", ""];
  const custom = b.request_template !== null || b.response_map !== null || !!b.contexts_text_key;
  return {
    name: b.name,
    bot_id: b.bot_id,
    url: b.url,
    method: b.method,
    headerName,
    headerValue,
    advanced: custom,
    request: b.request_template ? JSON.stringify(b.request_template, null, 2) : DEFAULT_REQUEST,
    response: b.response_map ? JSON.stringify(b.response_map, null, 2) : DEFAULT_RESPONSE,
    contextsKey: b.contexts_text_key ?? "",
    timeout: String(b.timeout),
  };
}

/** Turns the form into the request body; throws a readable error if the JSON fields are wrong. */
function toInput(f: FormState): ChatbotInput {
  let request_template: unknown = null;
  let response_map: Record<string, string> | null = null;
  if (f.advanced) {
    try {
      request_template = JSON.parse(f.request);
    } catch {
      throw new Error("Request body is not valid JSON");
    }
    try {
      response_map = JSON.parse(f.response);
    } catch {
      throw new Error("Response mapping is not valid JSON");
    }
    if (!response_map || typeof response_map !== "object" || Array.isArray(response_map)) throw new Error("Response mapping must be a JSON object");
  }
  return {
    name: f.name.trim(),
    bot_id: f.bot_id.trim() || null,
    url: f.url.trim(),
    method: f.method,
    headers: f.headerName.trim() ? { [f.headerName.trim()]: f.headerValue } : {},
    request_template,
    response_map,
    contexts_text_key: f.advanced ? f.contextsKey.trim() || null : null,
    timeout: Number(f.timeout) || 120,
  };
}

export function ChatbotsPage() {
  const [bots, setBots] = useState<RegisteredChatbot[]>([]);
  const [configBots, setConfigBots] = useState<{ id: string; name: string }[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<RegisteredChatbot | "new" | null>(null);
  const [rowTest, setRowTest] = useState<{ id: number; result: ConnectionTest | null } | null>(null);

  const load = () => {
    fetchChatbots().then(setBots).catch((e) => setError(e instanceof Error ? e.message : "Could not load the chatbots"));
    fetchEvalOptions()
      .then((o) => setConfigBots(o.bots.filter((b) => b.source !== "registered")))
      .catch(() => undefined);
  };
  useEffect(load, []);

  const remove = async (b: RegisteredChatbot) => {
    if (!window.confirm(`Remove ${b.name}? Its past runs stay on the Offline evaluation page.`)) return;
    try {
      await deleteChatbot(b.id);
      load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not remove it");
    }
  };

  const test = async (b: RegisteredChatbot) => {
    setRowTest({ id: b.id, result: null });
    try {
      setRowTest({ id: b.id, result: await testSavedChatbot(b.id, "What is this document about?") });
    } catch (e) {
      setRowTest({ id: b.id, result: { ok: false, error: e instanceof Error ? e.message : "Test failed" } });
    }
  };

  return (
    <div className="mx-auto max-w-[1600px] space-y-5">
      <PageHeader
        eyebrow="Evaluate"
        title="Chatbots"
        description="Add the endpoint of the chatbot you want to evaluate. Once added, it appears in every Evaluate dropdown and can be a project's default chatbot."
        action={
          editing ? null : (
            <Button type="button" size="sm" className="h-8 rounded-md text-xs" onClick={() => setEditing("new")}>
              <Plus className="size-3.5" />Add chatbot
            </Button>
          )
        }
      />

      {editing ? (
        <ChatbotForm
          key={editing === "new" ? "new" : editing.id}
          bot={editing === "new" ? null : editing}
          onCancel={() => setEditing(null)}
          onSaved={() => {
            setEditing(null);
            load();
          }}
        />
      ) : null}

      {error ? <p className="text-xs text-observe-negative">{error}</p> : null}

      <Panel title="Added from the dashboard" description="Stored in the backend database. API keys are never shown again in full.">
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>Name</TableHead>
                <TableHead>Chatbot ID</TableHead>
                <TableHead className="min-w-64">Endpoint</TableHead>
                <TableHead>Header</TableHead>
                <TableHead className="text-right">Actions</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {bots.map((b) => (
                <Fragment key={b.id}>
                  <TableRow>
                    <TableCell className="text-xs font-medium">{b.name}</TableCell>
                    <TableCell className="font-mono text-[11px] text-observe-blue">{b.bot_id}</TableCell>
                    <TableCell><p className="max-w-96 truncate text-xs text-muted-foreground" title={b.url}>{b.method} {b.url}</p></TableCell>
                    <TableCell className="text-[11px] text-muted-foreground">{b.header_names.join(", ") || "—"}</TableCell>
                    <TableCell className="whitespace-nowrap text-right">
                      <Button type="button" variant="outline" size="sm" className="h-7 rounded-md text-[11px]" onClick={() => test(b)}>
                        <Plug className="size-3" />Test
                      </Button>{" "}
                      <Button type="button" variant="ghost" size="sm" className="h-7 rounded-md text-[11px]" onClick={() => setEditing(b)}>
                        <Pencil className="size-3" />Edit
                      </Button>{" "}
                      <Button type="button" variant="ghost" size="sm" className="h-7 rounded-md text-[11px] text-observe-negative" onClick={() => remove(b)}>
                        <Trash2 className="size-3" />
                      </Button>
                    </TableCell>
                  </TableRow>
                  {rowTest?.id === b.id ? (
                    <TableRow className="hover:bg-transparent">
                      <TableCell colSpan={5}><TestResult result={rowTest.result} /></TableCell>
                    </TableRow>
                  ) : null}
                </Fragment>
              ))}
              {!bots.length ? (
                <TableRow><TableCell colSpan={5} className="h-16 text-center text-xs text-muted-foreground">No chatbots added yet. Press "Add chatbot".</TableCell></TableRow>
              ) : null}
            </TableBody>
          </Table>
        </div>
      </Panel>

      <Panel title="From eval_framework/config.yaml" description="Set up by hand in the config file (Henry's and Siva's bots). Edit them there.">
        {configBots.length ? (
          <div className="flex flex-wrap gap-2">
            {configBots.map((b) => (
              <span key={b.id} className="rounded-md border bg-muted/40 px-2 py-1 text-xs">{b.name} <span className="font-mono text-[11px] text-muted-foreground">({b.id})</span></span>
            ))}
          </div>
        ) : <p className="text-xs text-muted-foreground">None found.</p>}
      </Panel>
    </div>
  );
}

function Field({ label, children, className }: { label: string; children: React.ReactNode; className?: string }) {
  return (
    <label className={`min-w-0 space-y-1 ${className ?? ""}`}>
      <span className="block text-[10px] text-muted-foreground">{label}</span>
      {children}
    </label>
  );
}

function ChatbotForm({ bot, onCancel, onSaved }: { bot: RegisteredChatbot | null; onCancel: () => void; onSaved: () => void }) {
  const [form, setForm] = useState<FormState>(bot ? fromBot(bot) : EMPTY);
  const [question, setQuestion] = useState("What is this document about?");
  const [testing, setTesting] = useState(false);
  const [result, setResult] = useState<ConnectionTest | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = (patch: Partial<FormState>) => setForm((f) => ({ ...f, ...patch }));
  // A saved key is masked; testing unsaved settings would send the mask, so test the saved bot instead.
  const keyIsMasked = !!bot && !!form.headerName && form.headerValue === (bot.headers[form.headerName] ?? null);

  const runTest = async () => {
    setTesting(true);
    setError(null);
    setResult(null);
    try {
      setResult(keyIsMasked && bot ? await testSavedChatbot(bot.id, question) : await testChatbot({ ...toInput(form), question }));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Test failed");
    } finally {
      setTesting(false);
    }
  };

  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      const body = toInput(form);
      if (bot) await updateChatbot(bot.id, body);
      else await createChatbot(body);
      onSaved();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save");
    } finally {
      setSaving(false);
    }
  };

  const canSave = !!form.name.trim() && /^https?:\/\//.test(form.url.trim()) && !saving;

  return (
    <div className="space-y-3 rounded-xl border bg-card p-4 shadow-sm">
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-sm font-semibold">{bot ? `Edit ${bot.name}` : "Add a chatbot"}</p>
          <p className="text-xs text-muted-foreground">
            The chatbot must accept a POST with JSON and reply with JSON. By default it is sent {"{"}"question", "history"{"}"} and the answer is read from "answer".
          </p>
        </div>
        <Button type="button" variant="ghost" size="sm" className="h-7 rounded-md text-xs" onClick={onCancel}><X className="size-3.5" /></Button>
      </div>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
        <Field label="Name">
          <Input className="h-9 text-xs" placeholder="e.g. HR policy assistant" value={form.name} onChange={(e) => set({ name: e.target.value })} />
        </Field>
        <Field label={bot ? "Chatbot ID (fixed)" : "Chatbot ID (optional, made from the name)"}>
          <Input className="h-9 font-mono text-xs" placeholder="hr-assistant" value={form.bot_id} disabled={!!bot} onChange={(e) => set({ bot_id: e.target.value.toLowerCase() })} />
        </Field>
        <Field label="Endpoint URL" className="md:col-span-2">
          <Input className="h-9 text-xs" placeholder="https://my-bot.example.com/ask" value={form.url} onChange={(e) => set({ url: e.target.value })} />
        </Field>
        <Field label="Header name (optional, e.g. Authorization or X-API-Key)">
          <Input className="h-9 text-xs" value={form.headerName} onChange={(e) => set({ headerName: e.target.value })} />
        </Field>
        <Field label="Header value (e.g. Bearer sk-...)">
          <Input className="h-9 text-xs" type="password" autoComplete="off" value={form.headerValue} onChange={(e) => set({ headerValue: e.target.value })} />
        </Field>
        <Field label="Timeout per question (seconds)">
          <Input className="h-9 text-xs" type="number" min={5} max={900} value={form.timeout} onChange={(e) => set({ timeout: e.target.value })} />
        </Field>
        <Field label="Method">
          <select value={form.method} onChange={(e) => set({ method: e.target.value })} className="h-9 w-full rounded-md border bg-card px-2 text-xs">
            <option value="POST">POST</option>
            <option value="GET">GET</option>
          </select>
        </Field>
      </div>

      <label className="flex items-center gap-2 text-xs text-muted-foreground">
        <input type="checkbox" checked={form.advanced} onChange={(e) => set({ advanced: e.target.checked })} />
        My API uses different field names (set the request body and where to find the answer)
      </label>
      {form.advanced ? (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <Field label='Request body. "{question}" and "{history}" are filled in.'>
            <textarea className={textareaClass} rows={6} value={form.request} onChange={(e) => set({ request: e.target.value })} />
          </Field>
          <Field label="Where each field is in the reply (dotted path, e.g. result.text). Only answer is required.">
            <textarea className={textareaClass} rows={6} value={form.response} onChange={(e) => set({ response: e.target.value })} />
          </Field>
          <Field label="If contexts are objects, the key that holds their text (e.g. text)">
            <Input className="h-9 text-xs" value={form.contextsKey} onChange={(e) => set({ contextsKey: e.target.value })} />
          </Field>
        </div>
      ) : null}

      <div className="flex flex-wrap items-end gap-2 border-t border-border/70 pt-3">
        <Field label="Test question" className="w-full max-w-md">
          <Input className="h-9 text-xs" value={question} onChange={(e) => setQuestion(e.target.value)} />
        </Field>
        <Button type="button" variant="outline" size="sm" className="h-9 rounded-md text-xs" disabled={testing || !/^https?:\/\//.test(form.url.trim())} onClick={runTest}>
          {testing ? <Loader2 className="size-3.5 animate-spin" /> : <Plug className="size-3.5" />}Test connection
        </Button>
        <Button type="button" size="sm" className="ml-auto h-9 rounded-md text-xs" disabled={!canSave} onClick={save}>
          {saving ? <Loader2 className="size-3.5 animate-spin" /> : null}{bot ? "Save changes" : "Add chatbot"}
        </Button>
      </div>
      {keyIsMasked ? <p className="text-[11px] text-muted-foreground">Test uses the saved settings and key. Save first to test changes.</p> : null}
      {error ? <p className="text-xs text-observe-negative">{error}</p> : null}
      {result || testing ? <TestResult result={result} /> : null}
    </div>
  );
}

function TestResult({ result }: { result: ConnectionTest | null }) {
  if (!result) return <p className="flex items-center gap-2 text-xs text-muted-foreground"><Loader2 className="size-3.5 animate-spin" />Asking the chatbot…</p>;
  const answer = result.mapped?.answer;
  const contexts = result.mapped?.contexts;
  return (
    <div className="space-y-2 rounded-md border bg-muted/40 p-3 text-xs">
      <p className="flex flex-wrap items-center gap-2 font-medium">
        {result.ok ? <CheckCircle2 className="size-3.5 text-observe-positive" /> : <XCircle className="size-3.5 text-observe-negative" />}
        {result.ok ? "Connected. The chatbot answered." : result.error ?? "Failed"}
        {result.status !== undefined ? <span className="font-normal text-muted-foreground">HTTP {result.status}</span> : null}
        {result.latency_s !== undefined ? <span className="font-normal text-muted-foreground">· {result.latency_s} s</span> : null}
      </p>
      {typeof answer === "string" && answer ? <p><b>Answer:</b> {answer}</p> : null}
      {Array.isArray(contexts) ? <p className="text-muted-foreground">Passages returned: {contexts.length}{contexts.length ? "" : " (retrieval metrics will show n/a)"}</p> : null}
      {result.raw ? (
        <details>
          <summary className="cursor-pointer text-muted-foreground">Raw reply</summary>
          <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap break-all font-mono text-[11px]">{result.raw}</pre>
        </details>
      ) : null}
    </div>
  );
}
