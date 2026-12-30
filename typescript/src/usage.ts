import type { Usage } from "./context.js";

export function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

export function num(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function usageOf(fields: Usage): Usage | undefined {
  const out: Usage = {};
  for (const [k, v] of Object.entries(fields) as Array<[keyof Usage, unknown]>) {
    const n = num(v);
    if (n !== undefined) out[k] = n;
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

/**
 * AI SDK 6 and 7 report `{ inputTokens, inputTokenDetails, outputTokens, outputTokenDetails }`,
 * AI SDK 5 `{ inputTokens, outputTokens, cachedInputTokens, reasoningTokens }`, AI SDK 4
 * `{ promptTokens, completionTokens }`, and providers `{ inputTokens: { total, cacheRead }, ... }`.
 */
export function aiSdkUsage(usage: unknown) {
  if (!isRecord(usage)) return undefined;
  const inputDetails = isRecord(usage.inputTokenDetails) ? usage.inputTokenDetails : {};
  const outputDetails = isRecord(usage.outputTokenDetails) ? usage.outputTokenDetails : {};
  const input = isRecord(usage.inputTokens) ? usage.inputTokens : {};
  const output = isRecord(usage.outputTokens) ? usage.outputTokens : {};
  return usageOf({
    input_tokens: num(usage.inputTokens) ?? num(input.total) ?? num(usage.promptTokens),
    output_tokens: num(usage.outputTokens) ?? num(output.total) ?? num(usage.completionTokens),
    cached_input_tokens: num(inputDetails.cacheReadTokens) ?? num(input.cacheRead) ?? num(usage.cachedInputTokens),
    reasoning_tokens: num(outputDetails.reasoningTokens) ?? num(output.reasoning) ?? num(usage.reasoningTokens),
  });
}
