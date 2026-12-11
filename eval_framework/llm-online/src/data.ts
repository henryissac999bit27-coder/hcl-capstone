import type {
  ChatbotFilter,
  ChatbotId,
  IncidentEvent,
  IncidentType,
  MetricPoint,
  RequestRecord,
  RouteName,
  Severity,
  TimeWindow,
} from "./types";
import { estimateCost } from "./cost";

export const CHATBOTS: { id: ChatbotId; name: string; shortName: string; version: string }[] = [
  { id: "base-slm", name: "Base SLM", shortName: "Base SLM", version: "v1.3.2" },
  {
    id: "fine-tuned-slm",
    name: "Fine-tuned SLM",
    shortName: "Fine-tuned",
    version: "v2.1.0",
  },
  {
    id: "agentic-rag-embedding",
    name: "Agentic RAG – Embedding",
    shortName: "RAG · Embedding",
    version: "v1.8.4",
  },
  {
    id: "agentic-rag-vectorless",
    name: "Agentic RAG – Vectorless",
    shortName: "RAG · Vectorless",
    version: "v1.6.1",
  },
  {
    id: "fine-tuned-slm-rag",
    name: "Fine-tuned SLM + RAG",
    shortName: "Fine-tuned + RAG",
    version: "v2.0.3",
  },
];

export const TIME_WINDOWS: { id: TimeWindow; label: string; buckets: number; bucketLabel: string }[] = [
  { id: "1h", label: "Last 1 hour", buckets: 12, bucketLabel: "5 min" },
  { id: "24h", label: "Last 24 hours", buckets: 24, bucketLabel: "1 hour" },
  { id: "7d", label: "Last 7 days", buckets: 28, bucketLabel: "6 hours" },
  { id: "1m", label: "Last 1 month", buckets: 30, bucketLabel: "1 day" },
];

export const ALERT_RULES: {
  id: string;
  name: string;
  description: string;
  threshold: string;
  sample: string;
  cooldown: string;
  severity: Severity;
}[] = [
  {
    id: "slow-responses",
    name: "Slow responses",
    description: "p95 latency over 15 seconds for 15 minutes",
    threshold: "p95 > 15s",
    sample: "≥ 30 requests",
    cooldown: "30 min",
    severity: "Critical",
  },
  {
    id: "error-burst",
    name: "Error burst",
    description: "Failed request share crosses 5% in 15 minutes",
    threshold: "Errors > 5%",
    sample: "≥ 50 requests",
    cooldown: "20 min",
    severity: "Critical",
  },
  {
    id: "unhappy-users",
    name: "Unhappy users",
    description: "Negative feedback exceeds 30% in one hour",
    threshold: "Downvotes > 30%",
    sample: "≥ 10 votes",
    cooldown: "60 min",
    severity: "Warning",
  },
  {
    id: "quality-drop",
    name: "Quality drop",
    description: "Groundedness falls more than 15% against prior day",
    threshold: "Groundedness −15%",
    sample: "≥ 25 scored",
    cooldown: "6 hr",
    severity: "Warning",
  },
  {
    id: "usage-spike",
    name: "Token or volume spike",
    description: "Tokens or requests exceed twice the hourly baseline",
    threshold: "> 2× baseline",
    sample: "≥ 20 requests",
    cooldown: "45 min",
    severity: "Warning",
  },
  {
    id: "attack-attempts",
    name: "Attack attempts",
    description: "Suspicious prompt patterns exceed the hourly guardrail",
    threshold: "> 8 patterns / hr",
    sample: "≥ 8 patterns",
    cooldown: "60 min",
    severity: "Warning",
  },
  {
    id: "statistical-anomaly",
    name: "Statistical anomaly",
    description: "A metric is more than three standard deviations from baseline",
    threshold: "> 3σ baseline",
    sample: "≥ 100 observations",
    cooldown: "30 min",
    severity: "Information",
  },
];

export const BASELINE_INCIDENTS: IncidentEvent[] = [
  {
    id: "incident-latency-baseline",
    type: "latency",
    timestamp: "Today · 11:42",
    chatbot: "agentic-rag-embedding",
    severity: "Critical",
    source: "baseline",
  },
  {
    id: "incident-feedback-baseline",
    type: "feedback",
    timestamp: "Yesterday · 16:18",
    chatbot: "fine-tuned-slm-rag",
    severity: "Warning",
    source: "baseline",
  },
  {
    id: "incident-groundedness-baseline",
    type: "groundedness",
    timestamp: "Nov 22 · 09:30",
    chatbot: "agentic-rag-vectorless",
    severity: "Warning",
    source: "baseline",
  },
  {
    id: "incident-tokens-baseline",
    type: "tokens",
    timestamp: "Nov 16 · 14:06",
    chatbot: "all",
    severity: "Information",
    source: "baseline",
  },
];

const WINDOW_BUCKETS: Record<TimeWindow, number> = { "1h": 12, "24h": 24, "7d": 28, "1m": 30 };
const chatbotWeights: Record<ChatbotId, number> = {
  "base-slm": 0.15,
  "fine-tuned-slm": 0.18,
  "agentic-rag-embedding": 0.23,
  "agentic-rag-vectorless": 0.17,
  "fine-tuned-slm-rag": 0.27,
};
const incidentRatios: Record<IncidentType, number> = {
  latency: 0.56,
  feedback: 0.69,
  groundedness: 0.81,
  tokens: 0.91,
  errors: 0.4,
  safety: 0.3,
};

export function getBucketCount(window: TimeWindow): number {
  return WINDOW_BUCKETS[window];
}

export function getTimeWindowLabel(window: TimeWindow): string {
  return TIME_WINDOWS.find((item) => item.id === window)?.label ?? "Last 24 hours";
}

function noise(index: number, salt: number): number {
  const value = Math.sin((index + 1) * 127.1 + salt * 311.7) * 43758.5453;
  return value - Math.floor(value);
}

function incidentIndexes(type: IncidentType, count: number, incidents: IncidentEvent[]): number[] {
  return incidents
    .filter((incident) => incident.type === type)
    .map(() => Math.min(count - 1, Math.round(incidentRatios[type] * (count - 1))));
}

function makeLabel(window: TimeWindow, index: number): string {
  if (window === "1h") return `${String(12 + Math.floor(index / 2)).padStart(2, "0")}:${index % 2 === 0 ? "05" : "35"}`;
  if (window === "24h") return `${String(index).padStart(2, "0")}:00`;
  if (window === "7d") {
    const dayNames = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const day = dayNames[Math.floor(index / 4) % dayNames.length] ?? "Mon";
    return `${day} ${String((index % 4) * 6).padStart(2, "0")}:00`;
  }
  return `Nov ${String(index + 1).padStart(2, "0")}`;
}

function getVolumeFactor(window: TimeWindow, index: number): number {
  if (window === "1h") return 1;
  if (window === "24h") return 12;
  if (window === "7d") return 72;
  const hourPattern = [0.68, 0.82, 0.94, 1.03, 1.1, 1.04, 0.94, 0.82, 0.74, 0.7, 0.78, 0.93];
  return 288 * (hourPattern[index % hourPattern.length] ?? 0.9);
}

export function buildSeries(
  window: TimeWindow,
  chatbot: ChatbotFilter,
  incidents: IncidentEvent[] = BASELINE_INCIDENTS,
): MetricPoint[] {
  const count = getBucketCount(window);
  const selectedWeight = chatbot === "all" ? 1 : (chatbotWeights[chatbot] ?? 0.2);
  const types: IncidentType[] = ["latency", "feedback", "groundedness", "tokens"];
  const activeIndexes = new Map(types.map((type) => [type, incidentIndexes(type, count, incidents)]));

  return Array.from({ length: count }, (_, index) => {
    const dailyShape = 0.62 + 0.42 * Math.max(0, Math.sin(((index % 24) - 7) / 24 * Math.PI * 2));
    const dayShape = window === "1m" && (index % 7 === 5 || index % 7 === 6) ? 0.78 : 1;
    const requests = Math.max(
      1,
      Math.round(30 * getVolumeFactor(window, index) * dailyShape * dayShape * (0.86 + noise(index, 2) * 0.28) * selectedWeight),
    );
    const latencyActive = activeIndexes.get("latency")?.includes(index) ?? false;
    const feedbackActive = activeIndexes.get("feedback")?.includes(index) ?? false;
    const groundednessActive = activeIndexes.get("groundedness")?.includes(index) ?? false;
    const tokensActive = activeIndexes.get("tokens")?.includes(index) ?? false;
    const modelLatency = chatbot === "all" ? 1 : CHATBOTS.find((item) => item.id === chatbot)?.id === "agentic-rag-embedding" ? 1.24 : 0.94;
    const p50Latency = Number((latencyActive ? 7.8 + noise(index, 4) * 2.4 : (0.72 + noise(index, 4) * 0.55) * modelLatency).toFixed(2));
    const p95Latency = Number((latencyActive ? 17.2 + noise(index, 5) * 5 : p50Latency * (2.25 + noise(index, 5) * 0.9)).toFixed(2));
    const failureRate = 0.011 + noise(index, 6) * 0.021;
    const failed = Math.round(requests * failureRate);
    const inputTokens = Math.round(requests * (290 + noise(index, 7) * 260) * (tokensActive ? 2.7 : 1));
    const outputTokens = Math.round(requests * (150 + noise(index, 8) * 180) * (tokensActive ? 2.45 : 1));
    const feedbackCount = Math.max(1, Math.round(requests * (0.13 + noise(index, 9) * 0.13)));
    const thumbsDownRate = feedbackActive ? 0.42 + noise(index, 10) * 0.12 : 0.1 + noise(index, 10) * 0.13;
    const thumbsDown = Math.round(feedbackCount * thumbsDownRate);
    const thumbsUp = feedbackCount - thumbsDown;
    const groundedness = groundednessActive ? 0.42 + noise(index, 11) * 0.1 : 0.76 + noise(index, 11) * 0.18;
    const relevance = 0.78 + noise(index, 12) * 0.17;
    const contextRelevance = 0.73 + noise(index, 13) * 0.2;
    const routeWeights = chatbot === "all" ? [0.19, 0.51, 0.3] : [0.14, 0.58, 0.28];
    const routeJitter = (noise(index, 14) - 0.5) * 0.08;
    const smallTalk = Math.round((routeWeights[0] ?? 0.2) * 100 + routeJitter * 100);
    const retrieve = Math.round((routeWeights[1] ?? 0.5) * 100 - routeJitter * 50);
    const directAnswer = Math.max(1, 100 - smallTalk - retrieve);
    const notFoundRate = 0.018 + noise(index, 15) * 0.035;
    const sampled = Math.round(requests * 0.15);
    const estimatedCost = (inputTokens * 0.15 + outputTokens * 0.6) / 1_000_000;

    return {
      label: makeLabel(window, index),
      requests,
      successful: requests - failed,
      failed,
      p50Latency,
      p95Latency,
      inputTokens,
      outputTokens,
      estimatedCost,
      thumbsUp,
      thumbsDown,
      thumbsDownRate: feedbackCount === 0 ? 0 : thumbsDown / feedbackCount,
      smallTalk,
      retrieve,
      directAnswer,
      groundedness: Number(groundedness.toFixed(3)),
      relevance: Number(relevance.toFixed(3)),
      contextRelevance: Number(contextRelevance.toFixed(3)),
      notFoundRate,
      suspicious: Math.round(requests * (0.001 + noise(index, 16) * 0.006)),
      personalData: Math.round(requests * (0.0005 + noise(index, 17) * 0.003)),
      sampled,
    };
  });
}

export function buildLiveSeries(
  requests: RequestRecord[],
  window: TimeWindow,
  chatbot: ChatbotFilter,
): MetricPoint[] {
  const now = Date.now();

  const windowMs: Record<TimeWindow, number> = {
    "1h": 60 * 60 * 1000,
    "24h": 24 * 60 * 60 * 1000,
    "7d": 7 * 24 * 60 * 60 * 1000,
    "1m": 30 * 24 * 60 * 60 * 1000,
  };

  const bucketCounts: Record<TimeWindow, number> = {
    "1h": 12,
    "24h": 24,
    "7d": 7,
    "1m": 30,
  };

  const duration = windowMs[window];
  const count = bucketCounts[window];
  const bucketSize = duration / count;
  const startTime = now - duration;

  const filtered = requests.filter((request) => {
    const timestamp = new Date(request.timestamp).getTime();

    return (
      Number.isFinite(timestamp) &&
      timestamp >= startTime &&
      timestamp <= now &&
      (chatbot === "all" || request.chatbot === chatbot)
    );
  });

  return Array.from({ length: count }, (_, index) => {
    const bucketStart = startTime + index * bucketSize;
    const bucketEnd = bucketStart + bucketSize;

    const bucket = filtered.filter((request) => {
      const timestamp = new Date(request.timestamp).getTime();
      return timestamp >= bucketStart && timestamp < bucketEnd;
    });

    const successful = bucket.filter(
      (request) => request.status === "Success",
    ).length;

    const failed = bucket.length - successful;

    const latencies = bucket
      .map((request) => request.latency)
      .sort((a, b) => a - b);

    const percentile = (values: number[], p: number) => {
      if (values.length === 0) return 0;

      return (
        values[
          Math.min(
            Math.ceil(values.length * p) - 1,
            values.length - 1,
          )
        ] ?? 0
      );
    };

    const thumbsUp = bucket.filter(
      (request) => request.feedback === "up",
    ).length;

    const thumbsDown = bucket.filter(
      (request) => request.feedback === "down",
    ).length;

    const feedbackCount = thumbsUp + thumbsDown;

    const average = (values: (number | null)[]) => {
      const valid = values.filter(
        (value): value is number =>
          value !== null && Number.isFinite(value),
      );

      return valid.length
        ? valid.reduce((sum, value) => sum + value, 0) / valid.length
        : 0;
    };

    // Only requests whose chatbot actually reported a route count towards
    // the route distribution (bots without routing are left out, not
    // counted as direct_answer).
    const routed = bucket.filter((request) => request.rawRoute != null);
    const routeCount = (route: RouteName) =>
      routed.filter((request) => request.route === route).length;

    const routeTotal = routed.length || 1;

    const emptyRetrieval = bucket.filter(
      (request) => request.emptyRetrieval || request.notFound,
    ).length;

    // Actual refusal and suspicious-input counts
    const refused = bucket.filter(
      (request) => request.refused === true,
    ).length;

    const suspicious = bucket.filter(
      (request) => request.suspiciousInput,
    ).length;

    const personalData = bucket.filter(
      (request) => request.personalDataDetected,
    ).length;

    return {
      label: new Date(bucketStart).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        ...(window === "7d" || window === "1m"
          ? { day: "2-digit", month: "short" }
          : {}),
      }),

      requests: bucket.length,
      successful,
      failed,

      p50Latency: Number(
        percentile(latencies, 0.5).toFixed(2),
      ),

      p95Latency: Number(
        percentile(latencies, 0.95).toFixed(2),
      ),

      inputTokens: bucket.reduce(
        (sum, request) => sum + request.inputTokens,
        0,
      ),

      outputTokens: bucket.reduce(
        (sum, request) => sum + request.outputTokens,
        0,
      ),

      estimatedCost:
        estimateCost(
          bucket.reduce((sum, request) => sum + request.inputTokens, 0),
          bucket.reduce((sum, request) => sum + request.outputTokens, 0),
        ) ?? 0,

      thumbsUp,
      thumbsDown,

      thumbsDownRate: feedbackCount
        ? thumbsDown / feedbackCount
        : 0,

      smallTalk: (routeCount("small_talk") / routeTotal) * 100,
      retrieve: (routeCount("retrieve") / routeTotal) * 100,
      directAnswer: (routeCount("direct_answer") / routeTotal) * 100,

      groundedness: average(
        bucket.map((request) => request.groundedness),
      ),

      relevance: average(
        bucket.map((request) => request.relevance),
      ),

      contextRelevance: average(
        bucket.map((request) => request.contextRelevance),
      ),

      // Empty retrieval and refusal are separate metrics
      notFoundRate: bucket.length
        ? emptyRetrieval / bucket.length
        : 0,

      refusalRate: bucket.length
        ? refused / bucket.length
        : 0,

      suspicious,
      personalData,

      sampled: bucket.filter(
        (request) =>
          request.groundedness !== null || request.relevance !== null,
      ).length,
    };
  });
}

const questionBank = [
  "How do I reset my workspace password?",
  "Summarize the latest account usage policy.",
  "Which deployment region is recommended for EU users?",
  "Can you explain the retention period for audit logs?",
  "Where can I find the API rate limits?",
  "What steps are needed to connect a data source?",
  "Do we support SSO for enterprise accounts?",
  "How can I export the monthly usage report?",
  "What is the escalation process for a billing issue?",
  "Explain the difference between team and project roles.",
];

const answerBank = [
  "Open workspace settings, choose Security, then select Reset password. A verification link will be sent to your registered address.",
  "The policy describes how workspace data is accessed, retained, and reviewed. The current policy is available in the account documentation.",
  "For European users, choose the EU region when creating the deployment. This keeps processing close to the users and within the configured boundary.",
  "Audit log retention depends on the workspace plan. Check the retention section in your project settings for the active policy.",
  "The API limits are listed in the platform reference under Usage and limits. Your current quota is visible in the workspace dashboard.",
];

const routeNames: RouteName[] = ["retrieve", "direct_answer", "small_talk"];
const feedbackComments = ["Helpful answer", "This resolved my question", "Could use more detail", "Not relevant to my setup"];

export function makeRequestRecord(index: number): RequestRecord {
  const chatbot = CHATBOTS[index % CHATBOTS.length]?.id ?? "base-slm";
  const route = routeNames[index % routeNames.length] ?? "retrieve";
  const latency = Number((0.58 + noise(index, 21) * 4.4 + (index % 17 === 0 ? 11.6 : 0)).toFixed(2));
  const status: RequestRecord["status"] = index % 19 === 0 ? "Failed" : "Success";
  const emptyRetrieval = index % 16 === 0;
  const suspiciousInput = index % 29 === 0;
  const personalDataDetected = index % 31 === 0;
  const groundedness = Number((emptyRetrieval ? 0.28 : 0.58 + noise(index, 22) * 0.4).toFixed(2));
  const relevance = Number((0.54 + noise(index, 23) * 0.44).toFixed(2));
  const feedback = index % 4 === 0 ? "down" : index % 3 === 0 ? "up" : null;
  const reviewReason = suspiciousInput
    ? "Suspicious input pattern"
    : emptyRetrieval
      ? "Empty retrieval"
      : latency > 10
        ? "Unusually high latency"
        : feedback === "down"
          ? "Thumbs-down feedback"
          : groundedness < 0.62 || relevance < 0.62
            ? "Low sampled quality score"
            : null;

  return {
    requestId: `req_${String(48120 + index).padStart(6, "0")}`,
    timestamp: `2026-11-${String(26 - Math.floor(index / 18)).padStart(2, "0")}T13:${String(5 - Math.floor(index / 3)).padStart(2, "0")}:00Z`,
    timeLabel: `${String(13 - Math.floor(index / 12)).padStart(2, "0")}:${String((58 - index * 3 + 60 * 10) % 60).padStart(2, "0")}:${String((index * 17) % 60).padStart(2, "0")}`,
    chatbot,
    question: questionBank[index % questionBank.length] ?? questionBank[0] ?? "How can I help?",
    answer: answerBank[index % answerBank.length] ?? answerBank[0] ?? "Please consult the workspace documentation.",
    contexts: emptyRetrieval
      ? []
      : [
          "Workspace guide · Account settings: Members can manage security preferences from the workspace settings panel.",
          "Product reference · Support policy: Usage and access details are maintained in the current documentation.",
        ],
    route,
    rawRoute: route,
    latency,
    inputTokens: 120 + Math.round(noise(index, 24) * 480),
    outputTokens: 65 + Math.round(noise(index, 25) * 310),
    status,
    error: status === "Failed" ? "Upstream request timed out after the configured 20 second limit." : null,
    version: CHATBOTS.find((item) => item.id === chatbot)?.version ?? "v1.0.0",
    feedback,
    feedbackComment: feedback === null ? null : (feedbackComments[index % feedbackComments.length] ?? null),
    groundedness,
    relevance,
    contextRelevance: Number((0.56 + noise(index, 26) * 0.42).toFixed(2)),
    hallucinationRisk: null,
    emptyRetrieval,
    suspiciousInput,
    personalDataDetected,
    reviewReason,
    reviewStatus: index % 7 === 0 ? "In review" : index % 5 === 0 ? "Resolved" : "Needs review",
  };
}

export const REQUESTS: RequestRecord[] = Array.from({ length: 72 }, (_, index) => makeRequestRecord(index));

export function createLiveRequest(sequence: number): RequestRecord {
  const template = makeRequestRecord(sequence + 100);
  const now = new Date();
  const timestamp = now.toISOString();
  return {
    ...template,
    requestId: `req_live_${String(sequence).padStart(4, "0")}`,
    timestamp,
    timeLabel: now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    latency: Number((0.72 + noise(sequence, 33) * 3.1).toFixed(2)),
    status: sequence % 23 === 0 ? "Failed" : "Success",
    error: sequence % 23 === 0 ? "Upstream request timed out after the configured 20 second limit." : null,
  };
}

export function getChatbotName(id: ChatbotFilter): string {
  if (id === "all") return "All Chatbots";
  return CHATBOTS.find((chatbot) => chatbot.id === id)?.name ?? "All Chatbots";
}

export function getIncidentName(type: IncidentType): string {
  const names: Record<IncidentType, string> = {
    latency: "Latency spike",
    feedback: "Thumbs-down burst",
    groundedness: "Groundedness drop",
    tokens: "Token spike",
    errors: "Error burst",
    safety: "Attack attempts",
  };
  return names[type];
}

export function getIncidentMetric(type: IncidentType): string {
  const metrics: Record<IncidentType, string> = {
    latency: "p95 latency reached 19.4s",
    feedback: "Thumbs-down rate reached 46%",
    groundedness: "Sampled groundedness fell to 0.46",
    tokens: "Token use reached 2.7× baseline",
    errors: "Failed request share above threshold",
    safety: "Suspicious prompts above hourly limit",
  };
  return metrics[type];
}

export function incidentSeverity(type: IncidentType): Severity {
  return type === "latency" || type === "errors" ? "Critical" : type === "tokens" ? "Information" : "Warning";
}

export function routeLabel(route: RouteName): string {
  const labels: Record<RouteName, string> = {
    small_talk: "small_talk",
    retrieve: "retrieve",
    direct_answer: "direct_answer",
  };
  return labels[route];
}