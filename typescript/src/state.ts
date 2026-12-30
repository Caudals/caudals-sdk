import { parseFlag, resolveCredentials } from "./config.js";
import type { ErrorInfo, SessionInfo, SpanRecord, TraceRecord, Usage } from "./context.js";
import { Exporter, type CtpEvent, type ExporterStats } from "./exporter.js";
import type { RetryOptions, Transport } from "./http.js";
import { createConsoleLogger, isTruthy, safeLog, setLogger, warnOnce, type Logger } from "./logger.js";
import { compact, toJsonValue, type JsonValue } from "./serialize.js";

export type MaskFn = (value: JsonValue) => unknown;

export interface ResolvedConfig {
  apiKey?: string;
  baseUrl: string;
  agent?: string;
  environment: string;
  enabled: boolean;
  sampleRate: number;
  mask?: MaskFn;
  release?: string;
  debug: boolean;
}

export interface CoreOptions {
  /** Defaults to `CAUDALS_API_KEY`, then the key saved by `caudals login`. */
  apiKey?: string;
  /** Defaults to `CAUDALS_BASE_URL`, then `https://api.caudals.com`. */
  baseUrl?: string;
  /** The agent's slug or id. Defaults to `CAUDALS_AGENT`. */
  agent?: string;
  /** `production` (default), `staging` or `development`. Defaults to `CAUDALS_ENVIRONMENT`. */
  environment?: string;
  /** `false` stops all sending. Defaults to `CAUDALS_ENABLED`. */
  enabled?: boolean;
  /** Share of traces sent, from 0 to 1, decided once per trace. Default 1. */
  sampleRate?: number;
  /** Runs on every input, output, attribute and metadata value before it leaves the process. */
  mask?: MaskFn;
  /** Your own version label, such as a git sha. Defaults to `CAUDALS_RELEASE`. */
  release?: string;
  /** Prints debug lines. Defaults to `CAUDALS_DEBUG`. */
  debug?: boolean;
  /** Replaces the default stderr logger. */
  logger?: Logger;
  flushIntervalMs?: number;
  flushAt?: number;
  maxQueueSize?: number;
  timeoutMs?: number;
  /** For tests: replaces the HTTP transport. */
  transport?: Transport;
  /** For tests: replaces retry delays and sleep. */
  retry?: RetryOptions;
}

interface State {
  configured: boolean;
  config: ResolvedConfig;
  exporter?: Exporter;
  sessionsSent: Set<string>;
  configsSent: Set<string>;
  fingerprints: Map<string, string>;
}

const state: State = {
  configured: false,
  config: { baseUrl: "https://api.caudals.com", environment: "production", enabled: false, sampleRate: 1, debug: false },
  sessionsSent: new Set(),
  configsSent: new Set(),
  fingerprints: new Map(),
};

const EXIT_FLUSH_MS = 5_000;
let exitHookInstalled = false;
const exitHooks = new Set<() => void>();

/** Runs `fn` when the SDK stops or the process ends, before the last events are sent. */
export function onExit(fn: () => void): void {
  exitHooks.add(fn);
}

function runExitHooks(): void {
  for (const hook of exitHooks) hook();
}

export function resolveConfig(options: CoreOptions, env: Record<string, string | undefined> = process.env): ResolvedConfig {
  const creds = resolveCredentials(options, env);
  const envEnabled = parseFlag(env.CAUDALS_ENABLED);
  let sampleRate = options.sampleRate ?? 1;
  if (!Number.isFinite(sampleRate)) sampleRate = 1;
  sampleRate = Math.min(1, Math.max(0, sampleRate));
  return {
    apiKey: creds.apiKey,
    baseUrl: creds.baseUrl,
    agent: options.agent || env.CAUDALS_AGENT || undefined,
    environment: options.environment || env.CAUDALS_ENVIRONMENT || "production",
    // CAUDALS_ENABLED=false wins over everything, so an operator can switch the SDK off without a deploy.
    enabled: envEnabled === false ? false : options.enabled ?? envEnabled ?? true,
    sampleRate,
    mask: options.mask,
    release: options.release || env.CAUDALS_RELEASE || undefined,
    debug: options.debug ?? isTruthy(env.CAUDALS_DEBUG),
  };
}

/** Applies a configuration; replaces the exporter after flushing the old one. */
export function configure(options: CoreOptions = {}): ResolvedConfig {
  const config = resolveConfig(options);
  if (options.logger) setLogger(options.logger);
  else setLogger(createConsoleLogger({ debug: config.debug }));
  const previous = state.exporter;
  state.config = config;
  state.configured = true;
  state.exporter = undefined;
  if (previous) void previous.shutdown();
  if (config.enabled && config.apiKey) {
    state.exporter = new Exporter({
      apiKey: config.apiKey,
      baseUrl: config.baseUrl,
      flushIntervalMs: options.flushIntervalMs,
      flushAt: options.flushAt,
      maxQueueSize: options.maxQueueSize,
      timeoutMs: options.timeoutMs,
      transport: options.transport,
      retry: options.retry,
    });
    installExitHook();
  } else if (config.enabled && !config.apiKey) {
    warnOnce("no-key", "no API key: set CAUDALS_API_KEY or pass apiKey to init(); traces are not sent");
  }
  return config;
}

/** The configuration, resolved from the environment on first use when `init()` was not called. */
export function getConfig(): ResolvedConfig {
  if (!state.configured) configure({});
  return state.config;
}

export function getExporter(): Exporter | undefined {
  getConfig();
  return state.exporter;
}

export function isConfigured(): boolean {
  return state.configured;
}

export function canSend(): boolean {
  const config = getConfig();
  return config.enabled && !!state.exporter && !state.exporter.isClosed;
}

function installExitHook(): void {
  if (exitHookInstalled) return;
  exitHookInstalled = true;
  // `beforeExit` fires when the event loop empties, which is when a script ends
  // on its own. Sending keeps the loop alive until the batch is out.
  // When the API does not answer, the program ends anyway: it tries once, for a few seconds.
  let tried: Exporter | undefined;
  process.on("beforeExit", () => {
    runExitHooks();
    const exporter = state.exporter;
    if (!exporter || exporter.stats().queued === 0 || tried === exporter) return;
    tried = exporter;
    void exporter.flush(EXIT_FLUSH_MS).then(() => {
      const left = exporter.stats().queued;
      if (left > 0) safeLog("warn", `the program ended with ${left} events not sent`);
      else tried = undefined;
    });
  });
}

export function enqueue(event: CtpEvent): void {
  if (!canSend()) return;
  state.exporter?.enqueue(event);
}

export async function flush(): Promise<void> {
  try {
    await state.exporter?.flush();
  } catch (err) {
    safeLog("error", "flush failed", err);
  }
}

export async function shutdown(): Promise<void> {
  try {
    runExitHooks();
    await state.exporter?.shutdown();
  } catch (err) {
    safeLog("error", "shutdown failed", err);
  }
}

export interface Stats extends ExporterStats {
  enabled: boolean;
}

export function stats(): Stats {
  const s = state.exporter?.stats() ?? { queued: 0, dropped: 0, sent: 0, rejected: 0, failed: 0, requests: 0 };
  return { ...s, enabled: canSend() };
}

/** For tests: forgets the configuration, the exporter and the once-per-process memory. */
export function resetState(): void {
  if (state.exporter) void state.exporter.shutdown();
  state.exporter = undefined;
  state.configured = false;
  state.sessionsSent.clear();
  state.configsSent.clear();
  state.fingerprints.clear();
}

// ---------------------------------------------------------------------------
// Masking and event building
// ---------------------------------------------------------------------------

export const MASK_FAILED = "[masking failed]";

/** Converts to JSON and runs the user's mask; a mask that throws replaces the value. */
export function masked(value: unknown): JsonValue | undefined {
  if (value === undefined) return undefined;
  const json = toJsonValue(value);
  if (json === undefined) return undefined;
  const mask = state.config.mask;
  if (!mask) return json;
  try {
    const out = toJsonValue(mask(json));
    return out === undefined ? null : out;
  } catch (err) {
    warnOnce("mask-failed", "the mask function threw; the value was replaced with \"[masking failed]\"", err);
    return MASK_FAILED;
  }
}

function maskedRecord(value: Record<string, unknown> | undefined): JsonValue | undefined {
  if (!value || Object.keys(value).length === 0) return undefined;
  return masked(value);
}

function cleanUsage(usage: Usage | undefined): Record<string, number> | undefined {
  if (!usage) return undefined;
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(usage)) {
    if (typeof v === "number" && Number.isFinite(v)) out[k] = v;
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

function cleanError(error: ErrorInfo | undefined): ErrorInfo | undefined {
  return error ? { type: error.type, message: error.message } : undefined;
}

/** Drops undefined, null, `{}` and `[]` values, like the Python SDK. */
function prune<T extends Record<string, unknown>>(obj: T): T {
  for (const key of Object.keys(obj)) {
    const v = obj[key];
    if (
      v === undefined ||
      v === null ||
      (Array.isArray(v) && v.length === 0) ||
      (typeof v === "object" && !Array.isArray(v) && Object.keys(v as object).length === 0)
    ) {
      delete obj[key];
    }
  }
  return obj;
}

export function buildSpanEvent(span: SpanRecord): CtpEvent {
  const tool = span.tool
    ? compact({
        name: span.tool.name,
        call_id: span.tool.call_id,
        arguments: masked(span.tool.arguments),
        result: masked(span.tool.result),
      })
    : undefined;
  const retrieval = span.retrieval
    ? compact({
        query: masked(span.retrieval.query),
        documents: span.retrieval.documents?.map((d) =>
          compact({
            id: d.id,
            content: masked(d.content),
            score: typeof d.score === "number" && Number.isFinite(d.score) ? d.score : undefined,
            source: d.source,
            metadata: d.metadata ? masked(d.metadata) : undefined,
          }),
        ),
      })
    : undefined;
  const event = prune({
    type: "span",
    id: span.id,
    trace_id: span.trace.id,
    parent_id: span.parent?.id,
    kind: span.kind,
    name: span.name,
    started_at: span.startedAt,
    ended_at: span.endedAt,
    status: span.status,
    error: cleanError(span.error),
    input: masked(span.input),
    output: masked(span.output),
    model: span.model ? (toJsonValue(compact({ ...span.model })) as JsonValue) : undefined,
    usage: cleanUsage(span.usage),
    tool: tool && Object.keys(tool).length > 0 ? tool : undefined,
    retrieval: retrieval && Object.keys(retrieval).length > 0 ? retrieval : undefined,
    agent: span.agent ? compact({ name: span.agent.name, handoff_to: span.agent.handoff_to }) : undefined,
    attributes: maskedRecord(span.attributes),
  });
  // A masked input or output that became null is still worth sending as null: keep the status at least.
  event.status = span.status;
  return event as CtpEvent;
}

export function buildTraceEvent(trace: TraceRecord): CtpEvent {
  const event = prune({
    type: "trace",
    id: trace.id,
    agent: trace.agent,
    environment: trace.environment,
    session_id: trace.sessionId,
    name: trace.name,
    input: masked(trace.input),
    output: masked(trace.output),
    started_at: trace.startedAt,
    ended_at: trace.endedAt,
    status: trace.status,
    error: cleanError(trace.error),
    user_id: trace.userId,
    release: state.config.release,
    agent_fingerprint: trace.agent ? state.fingerprints.get(trace.agent) : undefined,
    metadata: maskedRecord(trace.metadata),
    tags: trace.tags && trace.tags.length > 0 ? trace.tags.map(String) : undefined,
  });
  event.status = trace.status;
  return event as CtpEvent;
}

/** Sends a session once per process for each agent, when it is first entered. */
export function emitSessionOnce(session: SessionInfo, startedAt: string): void {
  try {
    const config = getConfig();
    const agent = session.agent || config.agent;
    if (!agent || !canSend()) return;
    const key = `${agent}\u0000${session.id}`;
    if (state.sessionsSent.has(key)) return;
    if (state.sessionsSent.size >= 10_000) state.sessionsSent.clear();
    state.sessionsSent.add(key);
    enqueue(
      compact({
        type: "session",
        id: session.id,
        agent,
        environment: config.environment,
        user_id: session.userId,
        started_at: startedAt,
        metadata: maskedRecord(session.metadata),
        tags: session.tags && session.tags.length > 0 ? session.tags.map(String) : undefined,
      }) as CtpEvent,
    );
  } catch (err) {
    safeLog("warn", `could not record session ${session.id}`, err);
  }
}

/** Later traces of `agent` carry this fingerprint. */
export function setFingerprint(agent: string, fingerprint: string): void {
  state.fingerprints.set(agent, fingerprint);
}

/** True the first time a fingerprint is seen in this process. */
export function markConfigSent(fingerprint: string): boolean {
  if (state.configsSent.has(fingerprint)) return false;
  if (state.configsSent.size >= 10_000) state.configsSent.clear();
  state.configsSent.add(fingerprint);
  return true;
}
