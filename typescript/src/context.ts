import { AsyncLocalStorage } from "node:async_hooks";
import { newSpanId, newTraceId, nowIso } from "./ids.js";

export type SpanKind =
  | "llm"
  | "tool"
  | "retrieval"
  | "agent"
  | "handoff"
  | "guardrail"
  | "embedding"
  | "rerank"
  | "chain"
  | "function"
  | "event";

export const SPAN_KINDS: readonly SpanKind[] = [
  "llm",
  "tool",
  "retrieval",
  "agent",
  "handoff",
  "guardrail",
  "embedding",
  "rerank",
  "chain",
  "function",
  "event",
];

export interface ModelInfo {
  provider?: string;
  name?: string;
  parameters?: Record<string, unknown>;
}

export interface Usage {
  input_tokens?: number;
  output_tokens?: number;
  cached_input_tokens?: number;
  reasoning_tokens?: number;
  cost_usd?: number;
}

export interface ToolInfo {
  name?: string;
  call_id?: string;
  arguments?: unknown;
  result?: unknown;
}

export interface RetrievalDocument {
  id?: string;
  content?: unknown;
  score?: number;
  source?: string;
  metadata?: Record<string, unknown>;
}

export interface RetrievalInfo {
  query?: unknown;
  documents?: RetrievalDocument[];
}

export interface AgentInfo {
  name?: string;
  handoff_to?: string;
}

export interface ErrorInfo {
  type: string;
  message: string;
}

export interface SessionInfo {
  id: string;
  agent?: string;
  userId?: string;
  metadata?: Record<string, unknown>;
  tags?: string[];
}

let seq = 0;
function nextSeq(): number {
  seq += 1;
  return seq;
}

export class TraceRecord {
  readonly seq = nextSeq();
  readonly startedAt: string;
  endedAt?: string;
  name?: string;
  input?: unknown;
  output?: unknown;
  status: "ok" | "error" = "ok";
  error?: ErrorInfo;
  metadata?: Record<string, unknown>;
  tags?: string[];
  ended = false;
  /** Set when a span opened this trace implicitly; the trace then mirrors it. */
  implicitRoot?: SpanRecord;
  /** Token and cost totals of the trace's LLM spans, read by `evaluate`. */
  readonly usageTotals: Usage = {};

  constructor(
    readonly id: string,
    public agent: string | undefined,
    public environment: string,
    readonly sampled: boolean,
    public sessionId?: string,
    public userId?: string,
    startedAt?: string,
  ) {
    this.startedAt = startedAt ?? nowIso();
  }
}

export class SpanRecord {
  readonly seq = nextSeq();
  /** Integrations that map a framework's span ids set their own stable id here before the span ends. */
  id = newSpanId();
  readonly startedAt: string;
  endedAt?: string;
  status: "ok" | "error" = "ok";
  error?: ErrorInfo;
  input?: unknown;
  output?: unknown;
  model?: ModelInfo;
  usage?: Usage;
  tool?: ToolInfo;
  retrieval?: RetrievalInfo;
  agent?: AgentInfo;
  attributes?: Record<string, unknown>;
  ended = false;
  /** Which integration opened the span, if any. */
  integration?: string;
  /** Set once a provider call has filled this span (see `fillOrOpenLlmSpan`). */
  claimed = false;
  /** Free-form data for integrations (matching keys, stream state). */
  readonly extra: Record<string, unknown> = {};

  constructor(
    readonly trace: TraceRecord,
    readonly parent: SpanRecord | undefined,
    public kind: SpanKind,
    public name: string,
    startedAt?: string,
  ) {
    this.startedAt = startedAt ?? nowIso();
  }
}

export interface ContextState {
  trace?: TraceRecord;
  span?: SpanRecord;
  session?: SessionInfo;
}

const storage = new AsyncLocalStorage<ContextState>();

export function getStore(): ContextState | undefined {
  return storage.getStore();
}

export function runInContext<T>(state: ContextState, fn: () => T): T {
  return storage.run(state, fn);
}

/**
 * Frameworks that keep their own context (the OpenAI Agents SDK, LangChain)
 * register a resolver that maps their current span to ours, so code running
 * inside a framework step nests under it.
 */
export type ContextResolver = () => SpanRecord | TraceRecord | undefined;
const resolvers = new Set<ContextResolver>();

export function registerContextResolver(resolver: ContextResolver): () => void {
  resolvers.add(resolver);
  return () => resolvers.delete(resolver);
}

export interface Parent {
  trace: TraceRecord;
  span?: SpanRecord;
}

/** The innermost open trace or span: from AsyncLocalStorage or a framework resolver, whichever started last. */
export function currentParent(): Parent | undefined {
  const store = storage.getStore();
  let best: Parent | undefined;
  let bestSeq = -1;
  if (store?.span && !store.span.ended) {
    best = { trace: store.span.trace, span: store.span };
    bestSeq = store.span.seq;
  } else if (store?.trace && !store.trace.ended) {
    best = { trace: store.trace };
    bestSeq = store.trace.seq;
  }
  if (resolving) return best;
  resolving = true;
  try {
    for (const resolve of resolvers) {
      let found: SpanRecord | TraceRecord | undefined;
      try {
        found = resolve();
      } catch {
        found = undefined;
      }
      if (found && !found.ended && found.seq > bestSeq) {
        best = found instanceof SpanRecord ? { trace: found.trace, span: found } : { trace: found };
        bestSeq = found.seq;
      }
    }
  } finally {
    resolving = false;
  }
  return best;
}

/** Guards against a resolver that asks for the current parent while resolving. */
let resolving = false;

/** The innermost open trace or span from our own AsyncLocalStorage only, ignoring framework resolvers. */
export function ownParent(): Parent | undefined {
  const store = storage.getStore();
  if (store?.span && !store.span.ended) return { trace: store.span.trace, span: store.span };
  if (store?.trace && !store.trace.ended) return { trace: store.trace };
  return undefined;
}

export function currentSession(): SessionInfo | undefined {
  return storage.getStore()?.session;
}

export function createTraceId(): string {
  return newTraceId();
}

/** True when `span` is `ancestor` or sits below it. */
export function isDescendant(span: SpanRecord, ancestor: Parent | undefined): boolean {
  if (!ancestor) return true;
  if (span.trace !== ancestor.trace) return false;
  if (!ancestor.span) return true;
  for (let s: SpanRecord | undefined = span; s; s = s.parent) {
    if (s === ancestor.span) return true;
  }
  return false;
}
