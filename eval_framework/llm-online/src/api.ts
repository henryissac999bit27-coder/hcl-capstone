
import type { ChatbotFilter, TimeWindow } from "./types";
import type { RequestRecord, ReviewStatus } from "./types";
import { getReviewReason } from "./review";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export interface BackendMetrics {
  chatbot_name: string;
  time_range: string;
  total_requests: number;
  average_latency_s: number;
  total_input_tokens: number;
  total_output_tokens: number;
  failed_requests: number;
  refused_requests?: number;
  not_found_requests?: number;
  suspicious_requests?: number;
  personal_data_requests?: number;
  thumbs_up?: number;
  thumbs_down?: number;
}

const BACKEND_CHATBOT_NAMES: Partial<Record<Exclude<ChatbotFilter, "all">, string>> = {
  "fine-tuned-slm": "henry",
  "agentic-rag-embedding": "sivaselvan",
};

/** The backend stores times in UTC without a zone ("2026-12-06T16:30:32"); read them as UTC. */
export function parseServerTime(value: string | null | undefined): Date {
  if (!value) return new Date(NaN);
  const hasZone = /([zZ]|[+-]\d{2}:?\d{2})$/.test(value);
  return new Date(hasZone ? value : `${value.replace(" ", "T")}Z`);
}

export async function fetchMetrics(
  chatbot: ChatbotFilter,
  timeWindow: TimeWindow,
): Promise<BackendMetrics> {
  const params = new URLSearchParams({ time_range: timeWindow });

  if (chatbot !== "all") {
    const backendName = BACKEND_CHATBOT_NAMES[chatbot];

    if (!backendName) {
      throw new Error("This chatbot has not been connected yet.");
    }

    params.set("chatbot_name", backendName);
  }

  const response = await fetch(
    `${API_BASE_URL}/metrics?${params.toString()}`,
  );

  if (!response.ok) {
    throw new Error(`Metrics API failed: ${response.status}`);
  }

  return response.json();
}
export interface BackendRequest {
  id: number;
  chatbot_name: string;
  question: string;
  answer: string | null;
  contexts: string | null;
  route: string | null;
  latency_s: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  status: string;
  error_message: string | null;
  created_at: string;
  feedback_rating: string | null;
  feedback_comment: string | null;
  groundedness: number | null;
  relevance: number | null;
  context_relevance: number | null;
  hallucination_risk: number | null;

  // Safety and retrieval tracking
  suspicious_input?: boolean;
  refused?: boolean;
  empty_retrieval?: boolean;
  not_found?: boolean;
  personal_data_detected?: boolean;

  // Human review
  review_status?: string | null;
  review_note?: string | null;
}

export const API_URL = API_BASE_URL;

const REVIEW_STATUSES: ReviewStatus[] = ["Needs review", "In review", "Resolved"];

function parseContexts(value: string | null): string[] {
  if (!value) return [];

  try {
    const parsed = JSON.parse(value);
    return Array.isArray(parsed) ? parsed.map(String) : [String(parsed)];
  } catch {
    return [value];
  }
}

export function mapChatbotName(name: string): "fine-tuned-slm" | "agentic-rag-embedding" | null {
  const normalized = name.toLowerCase();

  // Siva's agentic RAG (logged by the /siva proxy and his adapter)
  if (normalized === "sivaselvan" || normalized === "siva") {
    return "agentic-rag-embedding";
  }

  if (
    normalized === "henry" ||
    normalized === "henry's fine-tuned slm"
  ) {
    return "fine-tuned-slm";
  }

  // Don't incorrectly assign unknown bots to another chatbot.
  return null;
}

export async function fetchRequests(): Promise<RequestRecord[]> {
  const response = await fetch(`${API_BASE_URL}/requests`);

  if (!response.ok) {
    throw new Error(`Requests API failed: ${response.status}`);
  }

  const records: BackendRequest[] = await response.json();

  return records.flatMap((record) => {
    const chatbot = mapChatbotName(record.chatbot_name);

    if (!chatbot) return [];

    const timestamp = parseServerTime(record.created_at);

    const mapped: RequestRecord = {
      requestId: `REQ-${record.id}`,
      timestamp: Number.isNaN(timestamp.getTime()) ? record.created_at : timestamp.toISOString(),

      timeLabel: Number.isNaN(timestamp.getTime())
        ? record.created_at
        : timestamp.toLocaleString(),

      chatbot,
      question: record.question,
      answer: record.answer ?? "",
      contexts: parseContexts(record.contexts),

      route:
        record.route === "small_talk" ||
        record.route === "retrieve" ||
        record.route === "direct_answer"
          ? record.route
          : "direct_answer",
      // Older Henry rows were saved without a route; his fine-tuned SLM always
      // answers directly, so successful rows default to direct_answer.
      rawRoute:
        record.route ??
        (chatbot === "fine-tuned-slm" && record.status.toLowerCase() === "success"
          ? "direct_answer"
          : null),

      latency: record.latency_s ?? 0,
      inputTokens: record.input_tokens ?? 0,
      outputTokens: record.output_tokens ?? 0,

      status:
        record.status.toLowerCase() === "success"
          ? "Success"
          : "Failed",

      error: record.error_message,
      version: "Current",

      feedback:
        record.feedback_rating === "up" ||
        record.feedback_rating === "down"
          ? record.feedback_rating
          : null,

      feedbackComment: record.feedback_comment,
      groundedness: record.groundedness,
      relevance: record.relevance,
      contextRelevance: record.context_relevance,
      hallucinationRisk: record.hallucination_risk,

      // Flags computed by the backend when the request was saved
      emptyRetrieval: record.empty_retrieval ?? false,
      suspiciousInput: record.suspicious_input ?? false,
      refused: record.refused ?? false,
      notFound: record.not_found ?? false,
      personalDataDetected: record.personal_data_detected ?? false,

      reviewReason: null,
      reviewStatus: REVIEW_STATUSES.includes(record.review_status as ReviewStatus)
        ? (record.review_status as ReviewStatus)
        : "Needs review",
      reviewNote: record.review_note ?? null,
    };

    mapped.reviewReason = getReviewReason(mapped);

    return [mapped];
  });
}

function backendId(requestId: string): number {
  return Number(requestId.replace(/^REQ-/, ""));
}

export async function updateReviewStatus(
  requestId: string,
  status: ReviewStatus,
  note?: string | null,
): Promise<void> {
  const response = await fetch(
    `${API_BASE_URL}/requests/${backendId(requestId)}/review`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status, note: note ?? null }),
    },
  );

  if (!response.ok) {
    throw new Error(`Review update failed: ${response.status}`);
  }
}

export async function submitFeedback(
  requestId: string,
  rating: "up" | "down",
  comment?: string | null,
): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      request_id: backendId(requestId),
      rating,
      comment: comment ?? null,
    }),
  });

  if (!response.ok) {
    throw new Error(`Feedback failed: ${response.status}`);
  }
}

export async function checkBackend(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE_URL}/`);
    return response.ok;
  } catch {
    return false;
  }
}
