export type TimeWindow = "1h" | "24h" | "7d" | "1m";

export type ChatbotId =
  | "base-slm"
  | "fine-tuned-slm"
  | "agentic-rag-embedding"
  | "agentic-rag-vectorless"
  | "fine-tuned-slm-rag";

export type ChatbotFilter = ChatbotId | "all";
export type RouteName = "small_talk" | "retrieve" | "direct_answer";
export type RequestStatus = "Success" | "Failed";
export type FeedbackRating = "up" | "down" | null;
export type IncidentType = "latency" | "feedback" | "groundedness" | "tokens" | "errors" | "safety";
export type ReviewStatus = "Needs review" | "In review" | "Resolved";
export type Severity = "Critical" | "Warning" | "Information";

export interface MetricPoint {
  label: string;
  requests: number;
  successful: number;
  failed: number;
  p50Latency: number;
  p95Latency: number;
  inputTokens: number;
  outputTokens: number;
  estimatedCost: number;
  thumbsUp: number;
  thumbsDown: number;
  thumbsDownRate: number;
  smallTalk: number;
  retrieve: number;
  directAnswer: number;
  groundedness: number;
  relevance: number;
  contextRelevance: number;
  notFoundRate: number;
  refusalRate?: number;
  suspicious: number;
  personalData: number;
  sampled: number;
}

export interface IncidentEvent {
  id: string;
  type: IncidentType;
  timestamp: string;
  chatbot: ChatbotFilter;
  severity: Severity;
  source: "baseline" | "manual" | "live";
  status?: "Active" | "Resolved";
  ruleId?: string;
  ruleName?: string;
  metric?: string;
}

export interface RequestRecord {
  requestId: string;
  timestamp: string;
  timeLabel: string;
  chatbot: ChatbotId;
  question: string;
  answer: string;
  contexts: string[];
  route: RouteName;
  /** Route exactly as the chatbot returned it (null when it returns none). */
  rawRoute: string | null;
  latency: number;
  inputTokens: number;
  outputTokens: number;
  status: RequestStatus;
  error: string | null;
  version: string;
  feedback: FeedbackRating;
  feedbackComment: string | null;
  groundedness: number | null;
  relevance: number | null;
  contextRelevance: number | null;
  hallucinationRisk: number | null;
  emptyRetrieval: boolean;
  suspiciousInput: boolean;
  refused?: boolean;
  notFound?: boolean;
  personalDataDetected: boolean;
  reviewReason: string | null;
  reviewStatus: ReviewStatus;
  reviewNote?: string | null;
}