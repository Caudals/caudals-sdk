import { ownParent, registerContextResolver, SpanRecord, TraceRecord, type SpanKind } from "../context.js";
import { normalizeSpanId, normalizeTraceId, toIso } from "../ids.js";
import { safeLog } from "../logger.js";
import { emitSessionOnce } from "../state.js";
import { endSpanRecord, endTraceRecord, startSpanRecord, startTraceRecord } from "../tracing.js";
import { num, usageOf } from "./llm.js";
import { responsesOutput, responsesUsage } from "./openai.js";

type AnyRecord = Record<string, unknown>;

/** What the OpenAI Agents SDK passes to a tracing processor (the parts we read). */
interface AgentsTrace {
  traceId: string;
  name?: string;
  groupId?: string | null;
  metadata?: AnyRecord;
}

interface AgentsSpan {
  traceId: string;
  spanId: string;
  parentId?: string | null;
  spanData: AnyRecord & { type: string };
  startedAt?: string | null;
  endedAt?: string | null;
  error?: { message?: string; data?: AnyRecord } | null;
}

interface TraceEntry {
  /** Our trace, when the Agents trace is the outermost one. */
  trace?: TraceRecord;
  /** A container span, when the Agents trace runs inside one of ours. */
  container?: SpanRecord;
}

const ALS_KEY = Symbol.for("openai.agents.core.asyncLocalStorage");
const REGISTERED = Symbol.for("caudals.openaiAgents.processor");

function isRecord(value: unknown): value is AnyRecord {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function parseJson(value: unknown): unknown {
  if (typeof value !== "string") return value;
  try {
    return JSON.parse(value);
  } catch {
    return value;
  }
}

function kindOf(type: string): SpanKind {
  switch (type) {
    case "agent":
      return "agent";
    case "function":
      return "tool";
    case "generation":
    case "response":
      return "llm";
    case "handoff":
      return "handoff";
    case "guardrail":
      return "guardrail";
    case "task":
    case "turn":
      return "chain";
    default:
      return "function";
  }
}

function nameOf(data: AnyRecord & { type: string }): string {
  switch (data.type) {
    case "agent":
    case "function":
    case "guardrail":
    case "custom":
    case "task":
      return typeof data.name === "string" && data.name ? data.name : data.type;
    case "generation":
      return typeof data.model === "string" ? `chat ${data.model}` : "generation";
    case "response":
      return "response";
    case "handoff":
      return data.to_agent ? `handoff to ${String(data.to_agent)}` : "handoff";
    case "turn":
      return typeof data.turn === "number" ? `turn ${data.turn}` : "turn";
    case "mcp_tools":
      return data.server ? `mcp tools ${String(data.server)}` : "mcp tools";
    default:
      return data.type;
  }
}

/**
 * A tracing processor for the OpenAI Agents SDK (`@openai/agents`). It turns
 * agents, tool calls, model calls, handoffs and guardrails into Caudals spans.
 * `init()` registers it when the SDK is installed; otherwise:
 *
 *   import { addTraceProcessor } from "@openai/agents";
 *   addTraceProcessor(new CaudalsTracingProcessor());
 */
export class CaudalsTracingProcessor {
  private readonly traces = new Map<string, TraceEntry>();
  private readonly spans = new Map<string, SpanRecord>();
  /** Ids that already ended, so late work in their context does not open them again. */
  private readonly ended = new Set<string>();
  /** Traces that ended recently, for a span that ends after its trace. */
  private readonly finished = new Map<string, TraceEntry>();
  private unregister?: () => void;

  constructor() {
    this.unregister = registerContextResolver(() => this.resolveCurrent());
  }

  start(): void {
    // Nothing to start.
  }

  async onTraceStart(trace: AgentsTrace): Promise<void> {
    try {
      this.ensureTrace(trace);
    } catch (err) {
      safeLog("debug", "OpenAI Agents trace start", err);
    }
  }

  async onTraceEnd(trace: AgentsTrace): Promise<void> {
    try {
      const entry = this.traces.get(trace.traceId);
      this.markEnded(trace.traceId);
      if (!entry) return;
      this.traces.delete(trace.traceId);
      this.finished.set(trace.traceId, entry);
      if (this.finished.size > 1000) this.finished.delete(this.finished.keys().next().value as string);
      if (entry.container) endSpanRecord(entry.container);
      if (entry.trace) endTraceRecord(entry.trace);
    } catch (err) {
      safeLog("debug", "OpenAI Agents trace end", err);
    }
  }

  async onSpanStart(span: AgentsSpan): Promise<void> {
    try {
      this.ensureSpan(span);
    } catch (err) {
      safeLog("debug", "OpenAI Agents span start", err);
    }
  }

  async onSpanEnd(span: AgentsSpan): Promise<void> {
    try {
      const record = this.ensureSpan(span);
      this.spans.delete(span.spanId);
      this.markEnded(span.spanId);
      if (!record) return;
      this.fill(record, span);
      endSpanRecord(record, {
        endedAt: span.endedAt ?? undefined,
        error: span.error ? { type: errorType(span.error), message: span.error.message ?? "error" } : undefined,
      });
    } catch (err) {
      safeLog("debug", "OpenAI Agents span end", err);
    }
  }

  async onFunctionToolCallId(span: AgentsSpan, callId: string): Promise<void> {
    const record = this.spans.get(span.spanId);
    if (record) record.tool = { ...(record.tool ?? {}), call_id: callId };
  }

  async shutdown(): Promise<void> {
    this.unregister?.();
    this.unregister = undefined;
  }

  async forceFlush(): Promise<void> {
    // Caudals sends on its own schedule; `flush()` sends what is queued.
  }

  private markEnded(id: string): void {
    if (this.ended.size >= 10_000) this.ended.clear();
    this.ended.add(id);
  }

  /** Maps the Agents SDK's current span (or trace) to ours, so code inside it nests correctly. */
  private resolveCurrent(): SpanRecord | TraceRecord | undefined {
    const als = (globalThis as Record<symbol, unknown>)[ALS_KEY] as { getStore?: () => unknown } | undefined;
    const store = als?.getStore?.() as { active?: boolean; trace?: AgentsTrace; span?: AgentsSpan } | undefined;
    if (!store || store.active !== true) return undefined;
    // The processor may hear of a span after code inside it has started: open it now.
    if (store.span && typeof store.span.spanId === "string" && !this.ended.has(store.span.spanId)) {
      const record = this.spans.get(store.span.spanId) ?? this.ensureSpan(store.span);
      if (record) return record;
    }
    if (store.trace && typeof store.trace.traceId === "string" && !this.ended.has(store.trace.traceId)) {
      const entry = this.traces.get(store.trace.traceId) ?? this.ensureTrace(store.trace);
      return entry.container ?? entry.trace;
    }
    return undefined;
  }

  private ensureTrace(trace: AgentsTrace): TraceEntry {
    const existing = this.traces.get(trace.traceId);
    if (existing) return existing;
    const parent = ownParent();
    const metadata = isRecord(trace.metadata) && Object.keys(trace.metadata).length > 0 ? trace.metadata : undefined;
    let entry: TraceEntry;
    if (parent) {
      const container = startSpanRecord({ kind: "chain", name: trace.name || "Agent workflow", parent, integration: "openai-agents" });
      container.id = normalizeSpanId(trace.traceId);
      if (metadata) container.attributes = { ...metadata };
      entry = { container };
    } else {
      const record = startTraceRecord({
        name: trace.name || "Agent workflow",
        traceId: normalizeTraceId(trace.traceId),
        sessionId: trace.groupId || undefined,
        metadata,
      });
      if (trace.groupId) emitSessionOnce({ id: trace.groupId }, record.startedAt);
      entry = { trace: record };
    }
    this.traces.set(trace.traceId, entry);
    return entry;
  }

  private ensureSpan(span: AgentsSpan): SpanRecord | undefined {
    const existing = this.spans.get(span.spanId);
    if (existing) return existing;
    if (!span.traceId || !span.spanData) return undefined;
    const entry = this.traces.get(span.traceId) ?? this.finished.get(span.traceId) ?? this.ensureTrace({ traceId: span.traceId });
    const parentSpan = span.parentId ? this.spans.get(span.parentId) : undefined;
    const parent = parentSpan
      ? { trace: parentSpan.trace, span: parentSpan }
      : entry.container
        ? { trace: entry.container.trace, span: entry.container }
        : entry.trace
          ? { trace: entry.trace }
          : null;
    const data = span.spanData;
    const record = startSpanRecord({
      kind: kindOf(data.type),
      name: nameOf(data),
      parent,
      startedAt: toIso(span.startedAt ?? undefined),
      integration: "openai-agents",
    });
    record.id = normalizeSpanId(span.spanId);
    record.extra.agentsTraceId = span.traceId;
    if (data.type === "agent" && typeof data.name === "string") record.agent = { name: data.name };
    if (data.type === "function" && typeof data.name === "string") record.tool = { name: data.name };
    this.spans.set(span.spanId, record);
    return record;
  }

  private fill(record: SpanRecord, span: AgentsSpan): void {
    const data = span.spanData;
    switch (data.type) {
      case "agent": {
        record.agent = { ...(record.agent ?? {}), name: String(data.name ?? record.name) };
        const attributes: AnyRecord = {};
        if (Array.isArray(data.tools) && data.tools.length > 0) attributes.tools = data.tools;
        if (Array.isArray(data.handoffs) && data.handoffs.length > 0) attributes.handoffs = data.handoffs;
        if (data.output_type) attributes.output_type = data.output_type;
        if (Object.keys(attributes).length > 0) record.attributes = { ...(record.attributes ?? {}), ...attributes };
        break;
      }
      case "function":
        record.tool = { ...(record.tool ?? {}), name: String(data.name ?? record.name), arguments: parseJson(data.input), result: parseJson(data.output) };
        if (isRecord(data.mcp_data)) record.attributes = { ...(record.attributes ?? {}), mcp: data.mcp_data };
        break;
      case "generation": {
        record.input = data.input;
        record.output = data.output;
        const usage = isRecord(data.usage) ? data.usage : {};
        const parsed = usageOf({
          input_tokens: num(usage.input_tokens) ?? num(usage.prompt_tokens),
          output_tokens: num(usage.output_tokens) ?? num(usage.completion_tokens),
        });
        if (parsed && !record.usage) record.usage = parsed;
        if (typeof data.model === "string") {
          record.model = {
            provider: record.model?.provider ?? "openai",
            ...(record.model ?? {}),
            name: record.model?.name ?? data.model,
            ...(isRecord(data.model_config) && Object.keys(data.model_config).length > 0 && !record.model?.parameters
              ? { parameters: data.model_config }
              : {}),
          };
          record.name = `chat ${data.model}`;
        }
        this.mirrorOnTrace(record);
        break;
      }
      case "response": {
        const response = isRecord(data._response) ? data._response : undefined;
        if (data._input !== undefined && record.input === undefined) record.input = data._input;
        if (response) {
          if (record.output === undefined) record.output = responsesOutput(response);
          const usage = responsesUsage(response.usage);
          if (usage && !record.usage) record.usage = usage;
          if (typeof response.model === "string") {
            record.model = { provider: "openai", ...(record.model ?? {}), name: record.model?.name ?? response.model };
          }
        }
        if (record.model?.name) record.name = `responses ${record.model.name}`;
        if (data.response_id) record.attributes = { ...(record.attributes ?? {}), response_id: data.response_id };
        this.mirrorOnTrace(record);
        break;
      }
      case "handoff": {
        const from = data.from_agent ? String(data.from_agent) : undefined;
        const to = data.to_agent ? String(data.to_agent) : undefined;
        record.agent = { name: from, handoff_to: to };
        if (to) record.name = `handoff to ${to}`;
        // The agent that hands off records it too.
        for (let p = record.parent; p; p = p.parent) {
          if (p.kind === "agent" && (!from || p.agent?.name === from)) {
            if (to) p.agent = { ...(p.agent ?? {}), handoff_to: to };
            break;
          }
        }
        break;
      }
      case "guardrail":
        record.attributes = { ...(record.attributes ?? {}), triggered: data.triggered === true };
        break;
      case "custom":
        if (isRecord(data.data)) record.attributes = { ...(record.attributes ?? {}), ...data.data };
        break;
      case "mcp_tools":
        record.output = data.result;
        break;
      case "task":
      case "turn": {
        if (data.agent_name) record.attributes = { ...(record.attributes ?? {}), agent_name: data.agent_name };
        break;
      }
      default: {
        const { type, ...rest } = data;
        void type;
        if (Object.keys(rest).length > 0) record.attributes = { ...(record.attributes ?? {}), ...rest };
      }
    }
  }

  /** The trace (or container span) shows the first model input and the last model output. */
  private mirrorOnTrace(record: SpanRecord): void {
    const entry = this.traces.get(String(record.extra.agentsTraceId ?? ""));
    const top: SpanRecord | TraceRecord | undefined = entry?.container ?? entry?.trace;
    if (!top) return;
    if (top.input === undefined && record.input !== undefined) top.input = firstUserMessages(record.input);
    if (record.output !== undefined) top.output = record.output;
  }
}

function firstUserMessages(input: unknown): unknown {
  if (!Array.isArray(input)) return input;
  const users = input.filter((m) => isRecord(m) && (m.role === "user" || m.role === "system"));
  return users.length > 0 ? users : input;
}

function errorType(error: { message?: string; data?: AnyRecord }): string {
  const data = error.data;
  if (data && typeof data.type === "string") return data.type;
  if (data && typeof data.name === "string") return data.name;
  return "AgentsError";
}

let shared: CaudalsTracingProcessor | undefined;

/** Registers the Caudals processor with the OpenAI Agents SDK once per process. Pass the `@openai/agents` (or `@openai/agents-core`) module. */
export function instrumentOpenAIAgents(mod: unknown): boolean {
  try {
    const m = mod as AnyRecord | undefined;
    const add = (m?.addTraceProcessor ?? (isRecord(m?.default) ? (m?.default as AnyRecord).addTraceProcessor : undefined)) as
      | ((processor: unknown) => void)
      | undefined;
    if (typeof add !== "function") return false;
    const g = globalThis as Record<symbol, unknown>;
    if (g[REGISTERED]) return true;
    shared = shared ?? new CaudalsTracingProcessor();
    add(shared);
    Object.defineProperty(g, REGISTERED, { value: shared, configurable: true, writable: true });
    return true;
  } catch (err) {
    safeLog("debug", "could not instrument @openai/agents", err);
    return false;
  }
}
