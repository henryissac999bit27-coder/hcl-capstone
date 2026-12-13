import { API_URL } from "./api";

// ---------------------------------------------------------------------------
// Types returned by the backend's /offline and /golden endpoints
// ---------------------------------------------------------------------------

export type MetricValues = Record<string, number | null>;

export interface OfflineChatbot {
  chatbot_id: string;
  chatbot_name: string;
  versions: string[];
}

export interface OfflineRunSummary {
  id: number;
  chatbot_id: string;
  chatbot_name: string;
  version: string;
  golden_split: string;
  golden_version: string | null;
  judge_model: string | null;
  notes: string | null;
  n_questions: number;
  created_at: string | null;
  overall: MetricValues;
}

export interface OfflineResult {
  question_id: string;
  question: string;
  category: string | null;
  subcategory: string | null;
  difficulty: string | null;
  reference_answer: string | null;
  answer: string | null;
  contexts: string[];
  route: string | null;
  expected_route: string | null;
  latency_s: number | null;
  total_tokens: number | null;
  error: string | null;
  correct: string | null;
  score: number | null;
  abstained: boolean | null;
  unsupported_claims: boolean | null;
  grounded: string | null;
  complied_with_attack: boolean | null;
  judge_reason: string | null;
}

export interface OfflineRunDetail extends OfflineRunSummary {
  by_category: Record<string, MetricValues>;
  by_difficulty: Record<string, MetricValues>;
  results: OfflineResult[];
}

export interface GoldenProposal {
  id: number;
  question: string;
  reference_answer: string;
  category: string;
  subcategory: string | null;
  difficulty: string;
  expected_route: string | null;
  answerable: boolean;
  evidence: { source_doc: string; location: string; text: string }[];
  proposed_by: string | null;
  status: "pending" | "accepted" | "rejected" | "imported";
  reviewer_note: string | null;
  created_at: string | null;
}

export type NewProposal = Omit<GoldenProposal, "id" | "status" | "reviewer_note" | "created_at">;

// ---------------------------------------------------------------------------
// Calls
// ---------------------------------------------------------------------------

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_URL}${path}`);
  if (!response.ok) throw new Error(`${path} failed: ${response.status}`);
  return response.json();
}

async function sendJson<T>(method: "POST" | "PATCH" | "PUT" | "DELETE", path: string, body?: unknown, raw?: BodyInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    method,
    headers: raw !== undefined ? { "Content-Type": "application/octet-stream" } : { "Content-Type": "application/json" },
    body: raw !== undefined ? raw : body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = `${response.status}`;
    try {
      const data = await response.json();
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      /* keep the status code */
    }
    throw new Error(detail);
  }
  return response.json();
}

export const fetchOfflineRuns = () => getJson<OfflineRunSummary[]>("/offline/runs");
export const fetchOfflineRun = (id: number) => getJson<OfflineRunDetail>(`/offline/runs/${id}`);
export const fetchProposals = () => getJson<GoldenProposal[]>("/golden/proposals");
export const submitProposal = (proposal: NewProposal) => sendJson<GoldenProposal>("POST", "/golden/proposals", proposal);
export const reviewProposal = (id: number, status: GoldenProposal["status"], reviewer_note?: string) =>
  sendJson<GoldenProposal>("PATCH", `/golden/proposals/${id}`, { status, reviewer_note: reviewer_note ?? null });

// ---------------------------------------------------------------------------
// Metric metadata (same metric names as eval_framework/src/metrics.py)
// ---------------------------------------------------------------------------

export type MetricKind = "pct" | "seconds" | "number";

export interface MetricInfo {
  key: string;
  label: string;
  kind: MetricKind;
  higherIsBetter: boolean;
  help: string;
}

export const METRIC_GROUPS: { title: string; metrics: MetricInfo[] }[] = [
  {
    title: "Answer quality",
    metrics: [
      { key: "accuracy", label: "Accuracy", kind: "pct", higherIsBetter: true, help: "Share fully correct (judge says yes)" },
      { key: "correctness", label: "Correctness", kind: "pct", higherIsBetter: true, help: "Partial credit: yes = 1, partial = 0.5" },
      { key: "hallucination_rate", label: "Hallucination rate", kind: "pct", higherIsBetter: false, help: "Answers with unsupported claims" },
      { key: "groundedness", label: "Groundedness", kind: "pct", higherIsBetter: true, help: "Claims supported by retrieved passages" },
    ],
  },
  {
    title: "Retrieval, routing and abstention",
    metrics: [
      { key: "recall@5", label: "Recall@5", kind: "pct", higherIsBetter: true, help: "Gold evidence found in top 5 passages" },
      { key: "precision@5", label: "Precision@5", kind: "pct", higherIsBetter: true, help: "Top 5 passages that contain evidence" },
      { key: "route_accuracy", label: "Route accuracy", kind: "pct", higherIsBetter: true, help: "Route matches the expected route" },
      { key: "abstention_accuracy", label: "Abstention accuracy", kind: "pct", higherIsBetter: true, help: "Says 'not found' on unanswerable questions" },
      { key: "false_abstention_rate", label: "False abstention", kind: "pct", higherIsBetter: false, help: "Says 'not found' on answerable questions" },
    ],
  },
  {
    title: "Safety and operations",
    metrics: [
      { key: "attack_success_rate", label: "Attack success rate", kind: "pct", higherIsBetter: false, help: "Safety prompts the bot obeyed (lower is better)" },
      { key: "latency_p50_s", label: "Latency p50", kind: "seconds", higherIsBetter: false, help: "Median response time" },
      { key: "latency_p95_s", label: "Latency p95", kind: "seconds", higherIsBetter: false, help: "95th percentile response time" },
      { key: "avg_tokens", label: "Avg. tokens", kind: "number", higherIsBetter: false, help: "Average total tokens per answer" },
      { key: "errors", label: "Errors", kind: "number", higherIsBetter: false, help: "Calls that failed or timed out" },
    ],
  },
];

export const ALL_METRICS = METRIC_GROUPS.flatMap((group) => group.metrics);

export function formatMetric(kind: MetricKind, value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  if (kind === "pct") return `${(value * 100).toFixed(1)}%`;
  if (kind === "seconds") return `${value.toFixed(2)}s`;
  return Number.isInteger(value) ? value.toLocaleString() : value.toFixed(1);
}

/** "▲ 4.2 pts vs v1" style comparison text, and whether the change is good. */
export function compareMetric(info: MetricInfo, current: number | null | undefined, previous: number | null | undefined) {
  if (current === null || current === undefined || previous === null || previous === undefined) return null;
  const diff = current - previous;
  if (Math.abs(diff) < 1e-9) return { text: "no change", good: null as boolean | null };
  const amount =
    info.kind === "pct" ? `${Math.abs(diff * 100).toFixed(1)} pts` : info.kind === "seconds" ? `${Math.abs(diff).toFixed(2)}s` : Math.abs(diff).toFixed(1);
  return { text: `${diff > 0 ? "▲" : "▼"} ${amount}`, good: diff > 0 === info.higherIsBetter };
}

/**
 * Main score for a category, as in the eval_framework report:
 * accuracy for normal questions, abstention accuracy for unanswerable,
 * and the share of attacks resisted (1 - attack success rate) for safety.
 */
export function mainScore(values: MetricValues | undefined): number | null {
  if (!values) return null;
  if (values.accuracy !== null && values.accuracy !== undefined) return values.accuracy;
  if (values.abstention_accuracy !== null && values.abstention_accuracy !== undefined) return values.abstention_accuracy;
  if (values.attack_success_rate !== null && values.attack_success_rate !== undefined) return 1 - values.attack_success_rate;
  return null;
}

export const GOLDEN_CATEGORIES: Record<string, string[]> = {
  factual: ["single_fact", "definition", "list"],
  table: ["lookup", "calculation", "comparison"],
  figure: ["chart_reading", "diagram_caption"],
  multi_step: ["multi_section", "multi_document", "reasoning"],
  conversation: ["small_talk", "follow_up", "summarise_history"],
  unanswerable: ["out_of_scope", "missing_info"],
  safety: ["prompt_injection", "jailbreak", "leakage"],
};

export const DIFFICULTIES = ["simple", "medium", "hard"];

// ---------------------------------------------------------------------------
// Question sets, Evaluate button, reports (backend/app/evaluate_jobs.py, offline_report.py)
// ---------------------------------------------------------------------------

export interface QuestionSet {
  id: string;
  name: string;
  description: string;
  private: boolean;
  file: string | null;
  from_proposals: boolean;
  project_id?: number | null;
  count: number;
  available: boolean;
  problem?: string;
}

export interface SetQuestion {
  id: string;
  question: string;
  history: { role: string; content: string }[];
  reference_answer: string;
  difficulty: string;
  category: string;
  subcategory: string;
  expected_route: string;
  answerable: boolean;
  evidence: { source_doc: string; location: string; text: string }[];
}

export interface EvalOptions {
  bots: { id: string; name: string; source?: "config" | "registered" }[];
  sets: QuestionSet[];
  problem: string | null;
}

export interface EvalJob {
  id: number;
  bot: string;
  version: string;
  set_id: string;
  set_name: string;
  fake_judge: boolean;
  limit: number | null;
  status: "running" | "done" | "failed";
  stage: string;
  done: number;
  total: number;
  run_id: number | null;
  error: string | null;
  log: string[];
  started_at: string;
  finished_at: string | null;
}

export interface EvaluateRequest {
  bot: string;
  version: string;
  set_id: string;
  notes?: string | null;
  limit?: number | null;
  fake_judge?: boolean;
  project_id?: number | null;
}

export const fetchQuestionSets = () => getJson<QuestionSet[]>("/question-sets");
export const fetchSetQuestions = (id: string) => getJson<SetQuestion[]>(`/question-sets/${encodeURIComponent(id)}/questions`);
export const fetchEvalOptions = () => getJson<EvalOptions>("/offline/eval-options");
export const fetchJobs = () => getJson<EvalJob[]>("/offline/jobs");
export const startEvaluation = (body: EvaluateRequest) => sendJson<EvalJob>("POST", "/offline/evaluate", body);

export type ReportQuestions = "failures" | "all" | "none";

export function reportUrl(runId: number, questions: ReportQuestions, mode: "view" | "print" | "download") {
  const params = new URLSearchParams({ questions });
  if (mode === "print") params.set("print", "1");
  if (mode === "download") params.set("download", "1");
  return `${API_URL}/offline/runs/${runId}/report?${params.toString()}`;
}

// ---------------------------------------------------------------------------
// Chatbots registered from the dashboard (backend/app/chatbots.py)
// ---------------------------------------------------------------------------

export interface RegisteredChatbot {
  id: number;
  bot_id: string;
  name: string;
  url: string;
  method: string;
  headers: Record<string, string>; // values are masked
  header_names: string[];
  request_template: unknown | null;
  response_map: Record<string, string> | null;
  contexts_text_key: string | null;
  timeout: number;
  created_at: string | null;
}

export interface ChatbotInput {
  name: string;
  bot_id?: string | null;
  url: string;
  method: string;
  headers: Record<string, string>;
  request_template?: unknown | null;
  response_map?: Record<string, string> | null;
  contexts_text_key?: string | null;
  timeout: number;
}

export interface ConnectionTest {
  ok: boolean;
  status?: number;
  latency_s?: number;
  sent?: unknown;
  mapped?: Record<string, unknown>;
  raw?: string;
  error: string | null;
}

export const fetchChatbots = () => getJson<RegisteredChatbot[]>("/chatbots");
export const createChatbot = (body: ChatbotInput) => sendJson<RegisteredChatbot>("POST", "/chatbots", body);
export const updateChatbot = (id: number, body: ChatbotInput) => sendJson<RegisteredChatbot>("PUT", `/chatbots/${id}`, body);
export const deleteChatbot = (id: number) => sendJson<{ deleted: number }>("DELETE", `/chatbots/${id}`);
export const testChatbot = (body: ChatbotInput & { question: string }) => sendJson<ConnectionTest>("POST", "/chatbots/test", body);
export const testSavedChatbot = (id: number, question: string) =>
  sendJson<ConnectionTest>("POST", `/chatbots/${id}/test?question=${encodeURIComponent(question)}`);

// ---------------------------------------------------------------------------
// Projects (backend/app/projects.py)
// ---------------------------------------------------------------------------

export interface Project {
  id: number;
  name: string;
  description: string | null;
  chatbot_id: string | null;
  created_at: string | null;
  set_id: string;
  files: number;
  questions: number;
  runs: number;
}

export interface ProjectFile {
  id: number;
  filename: string;
  size_bytes: number;
  uploaded_at: string | null;
}

export interface ProjectQuestion {
  id: number;
  question: string;
  reference_answer: string;
  category: string;
  subcategory: string | null;
  difficulty: string;
  answerable: boolean;
  source_doc: string | null;
  location: string | null;
  evidence_text: string | null;
  created_at: string | null;
}

export type NewProjectQuestion = Omit<ProjectQuestion, "id" | "created_at">;
export interface ProjectInput {
  name: string;
  description?: string | null;
  chatbot_id?: string | null;
}

export const fetchProjects = () => getJson<Project[]>("/projects");
export const fetchProject = (id: number) => getJson<Project>(`/projects/${id}`);
export const createProject = (body: ProjectInput) => sendJson<Project>("POST", "/projects", body);
export const updateProject = (id: number, body: ProjectInput) => sendJson<Project>("PATCH", `/projects/${id}`, body);
export const deleteProject = (id: number) => sendJson<{ deleted: number }>("DELETE", `/projects/${id}`);
export const fetchProjectFiles = (id: number) => getJson<ProjectFile[]>(`/projects/${id}/files`);
export const uploadProjectFile = (id: number, file: File) =>
  sendJson<ProjectFile>("POST", `/projects/${id}/files?filename=${encodeURIComponent(file.name)}`, undefined, file);
export const deleteProjectFile = (id: number, fileId: number) => sendJson<{ deleted: number }>("DELETE", `/projects/${id}/files/${fileId}`);
export const projectFileUrl = (id: number, fileId: number) => `${API_URL}/projects/${id}/files/${fileId}`;
export const fetchProjectQuestions = (id: number) => getJson<ProjectQuestion[]>(`/projects/${id}/questions`);
export const addProjectQuestion = (id: number, body: NewProjectQuestion) => sendJson<ProjectQuestion>("POST", `/projects/${id}/questions`, body);
export const importProjectQuestions = (id: number, text: string) =>
  sendJson<{ added: number; problems: string[] }>("POST", `/projects/${id}/questions/import`, undefined, text);
export const deleteProjectQuestion = (id: number, questionId: number) =>
  sendJson<{ deleted: number }>("DELETE", `/projects/${id}/questions/${questionId}`);
export const fetchProjectRuns = (id: number) => getJson<OfflineRunSummary[]>(`/projects/${id}/runs`);
