// ---------------------------------------------------------------------------
// Cost: set VITE_COST_INPUT_PER_1M and VITE_COST_OUTPUT_PER_1M (USD per
// million tokens) in .env to enable. Self-hosted SLMs can leave them unset.
// ---------------------------------------------------------------------------

const inputRate = Number(import.meta.env.VITE_COST_INPUT_PER_1M);
const outputRate = Number(import.meta.env.VITE_COST_OUTPUT_PER_1M);

export const COST_CONFIGURED =
  import.meta.env.VITE_COST_INPUT_PER_1M !== undefined &&
  import.meta.env.VITE_COST_OUTPUT_PER_1M !== undefined &&
  Number.isFinite(inputRate) &&
  Number.isFinite(outputRate);

export function estimateCost(inputTokens: number, outputTokens: number): number | null {
  if (!COST_CONFIGURED) return null;
  return (inputTokens * inputRate + outputTokens * outputRate) / 1_000_000;
}
