import type { RequestRecord } from "./types";

/** Scores below this are treated as low quality. */
export const LOW_SCORE_THRESHOLD = 0.65;
/** Latency (seconds) above this is treated as unusually slow. */
export const HIGH_LATENCY_S = 8;

export const REVIEW_REASONS = [
  "Failed request",
  "Suspicious input pattern",
  "Personal data in answer",
  "Refused response",
  "Thumbs-down feedback",
  "Low judge score",
  "Empty retrieval / not found",
  "Unusually high latency",
] as const;

export type ReviewReason = (typeof REVIEW_REASONS)[number];

function isLow(score: number | null): boolean {
  return score !== null && score < LOW_SCORE_THRESHOLD;
}

/**
 * Single source of truth for why a live request needs human review.
 * Returns the highest-priority reason, or null when it looks fine.
 */
export function getReviewReason(request: RequestRecord): ReviewReason | null {
  if (request.status === "Failed") return "Failed request";
  if (request.suspiciousInput) return "Suspicious input pattern";
  if (request.personalDataDetected) return "Personal data in answer";
  if (request.refused) return "Refused response";
  if (request.feedback === "down") return "Thumbs-down feedback";
  if (isLow(request.relevance) || isLow(request.groundedness)) return "Low judge score";
  if (request.emptyRetrieval || request.notFound) return "Empty retrieval / not found";
  if (request.latency > HIGH_LATENCY_S) return "Unusually high latency";
  return null;
}
