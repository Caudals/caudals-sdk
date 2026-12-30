/**
 * Caudals SDK for TypeScript: traces AI agents, logs production feedback and
 * runs evaluations in code and CI. See https://docs.caudals.com.
 */
import { agentConfig } from "./agent-config.js";
import { CaudalsClient } from "./client.js";
import { CaudalsAPIError, CaudalsError, ThresholdError } from "./errors.js";
import { evaluate, metric, normalizeOutput } from "./evaluate.js";
import { feedback } from "./feedback.js";
import { autoInstrument, instrument, type AutoInstrumentOptions, type InstrumentModules } from "./integrations/index.js";
import { safeLog } from "./logger.js";
import { playground } from "./playground.js";
import { configure, flush, shutdown, stats, type CoreOptions } from "./state.js";
import { getCurrentSpan, getCurrentTraceId, session, span, startSpan, trace } from "./tracing.js";
import { VERSION } from "./version.js";

export interface InitOptions extends CoreOptions {
  /**
   * Instrument installed libraries (openai, @anthropic-ai/sdk, @openai/agents,
   * the AI SDK 7). Default true; pass false, or an object to pick.
   */
  autoInstrument?: boolean | AutoInstrumentOptions;
  /** Library modules to patch directly, for bundled apps where auto-detection cannot find them. */
  instrumentModules?: InstrumentModules;
}

let readyPromise: Promise<void> = Promise.resolve();

/**
 * Configures the SDK. Call it once at startup, before the clients you want
 * traced are created. Never throws.
 */
export function init(options: InitOptions = {}): void {
  try {
    configure(options);
    if (options.instrumentModules) instrument(options.instrumentModules);
    if (options.autoInstrument !== false) {
      const picks = typeof options.autoInstrument === "object" ? options.autoInstrument : {};
      readyPromise = autoInstrument(picks).catch((err) => safeLog("debug", "auto-instrumentation failed", err));
    }
  } catch (err) {
    safeLog("error", "init failed; tracing is off", err);
  }
}

/** Resolves once auto-instrumentation of ES module libraries has finished. Never rejects. */
export function ready(): Promise<void> {
  return readyPromise;
}

export {
  agentConfig,
  CaudalsAPIError,
  CaudalsClient,
  CaudalsError,
  evaluate,
  feedback,
  flush,
  getCurrentSpan,
  getCurrentTraceId,
  instrument,
  metric,
  normalizeOutput,
  playground,
  session,
  shutdown,
  span,
  startSpan,
  stats,
  ThresholdError,
  trace,
  VERSION,
};

export { setLogger, type Logger } from "./logger.js";
export { SpanHandle, type SpanOptions, type TraceOptions, type SessionOptions } from "./tracing.js";
export type { SpanKind, ModelInfo, Usage, ToolInfo, RetrievalInfo, RetrievalDocument, AgentInfo } from "./context.js";
export type { PlaygroundCall, PlaygroundOptions, PlaygroundParameters, PlaygroundValues } from "./playground.js";
export type { FeedbackOptions } from "./feedback.js";
export type { AgentConfigOptions } from "./agent-config.js";
export type {
  AgentAnswer,
  AgentFunction,
  AgentOutput,
  CaseResult,
  EvaluateOptions,
  EvaluationReport,
  MetricFunction,
  MetricVerdict,
  SimulateUserContext,
  SimulateUserFunction,
  SkippedCase,
} from "./evaluate.js";
export type { Agent, Dataset, Evaluation, EvaluationResult, Message, TestCase, ToolCall, TraceSummary } from "./client.js";
export type { Stats, CoreOptions, MaskFn } from "./state.js";
export type { InstrumentModules, AutoInstrumentOptions } from "./integrations/index.js";
export { agentConfigFingerprint, canonicalJson } from "./fingerprint.js";

// Integrations
export { instrumentOpenAI, wrapOpenAI } from "./integrations/openai.js";
export { instrumentAnthropic, wrapAnthropic } from "./integrations/anthropic.js";
export { CaudalsTracingProcessor, instrumentOpenAIAgents } from "./integrations/openai-agents.js";
export { CaudalsCallbackHandler, caudalsCallbacks, type CaudalsCallbackHandlerOptions } from "./integrations/langchain.js";
export {
  CaudalsTelemetryIntegration,
  CaudalsTracer,
  caudalsTelemetry,
  caudalsTracer,
  registerVercelAITelemetry,
} from "./integrations/vercel-ai.js";
export { CaudalsSpanExporter, type CaudalsSpanExporterOptions, type ReadableSpanLike } from "./integrations/otel-exporter.js";

const caudals = {
  init,
  ready,
  trace,
  span,
  startSpan,
  session,
  feedback,
  agentConfig,
  getCurrentTraceId,
  getCurrentSpan,
  flush,
  shutdown,
  stats,
  evaluate,
  metric,
  playground,
  instrument,
  VERSION,
};

export default caudals;
