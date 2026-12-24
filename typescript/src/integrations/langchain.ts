import { currentParent, registerContextResolver, SpanRecord, type Parent, type SpanKind } from "../context.js";
import { isUuid } from "../ids.js";
import { safeLog } from "../logger.js";
import { emitSessionOnce } from "../state.js";
import { endSpanRecord, startSpanRecord } from "../tracing.js";
import { toMessage } from "../evaluate.js";
import { num, trackFrameworkModelSpan, untrackFrameworkModelSpan, usageOf } from "./llm.js";

type AnyRecord = Record<string, unknown>;

const LC_ALS_KEY = Symbol.for("ls:tracing_async_local_storage");
const LC_CHILD_CONFIG = Symbol.for("lc:child_config");
const HIDDEN_TAG = "langsmith:hidden";
const SESSION_KEYS = ["thread_id", "session_id", "conversation_id"];
const MODEL_PARAMETERS = ["temperature", "top_p", "max_tokens", "max_completion_tokens", "max_output_tokens", "top_k", "stop", "seed", "reasoning_effort"];

function isRecord(value: unknown): value is AnyRecord {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function serializedName(serialized: unknown): string | undefined {
  if (!isRecord(serialized)) return undefined;
  if (typeof serialized.name === "string" && serialized.name) return serialized.name;
  const id = serialized.id;
  if (Array.isArray(id) && id.length > 0) return String(id[id.length - 1]);
  return undefined;
}

function messageList(messages: unknown): unknown {
  if (!Array.isArray(messages)) return messages;
  return messages.map((m) => toMessage(m) ?? m);
}

/** A LangChain value (messages, documents, state) as plain data. */
function plain(value: unknown): unknown {
  if (Array.isArray(value)) return value.map((v) => toMessage(v) ?? plainDocument(v) ?? v);
  if (isRecord(value)) {
    const asMessage = toMessage(value);
    if (asMessage) return asMessage;
    if (Array.isArray(value.messages)) return { ...value, messages: messageList(value.messages) };
  }
  return value;
}

function plainDocument(value: unknown): AnyRecord | undefined {
  if (!isRecord(value) || typeof value.pageContent !== "string") return undefined;
  const out: AnyRecord = { content: value.pageContent };
  if (value.id) out.id = value.id;
  if (isRecord(value.metadata)) {
    out.metadata = value.metadata;
    if (typeof value.metadata.score === "number") out.score = value.metadata.score;
    if (typeof value.metadata.source === "string") out.source = value.metadata.source;
  }
  return out;
}

function llmUsage(output: AnyRecord): ReturnType<typeof usageOf> {
  const llmOutput = isRecord(output.llmOutput) ? output.llmOutput : {};
  const tokenUsage = isRecord(llmOutput.tokenUsage) ? llmOutput.tokenUsage : isRecord(llmOutput.usage) ? llmOutput.usage : undefined;
  const generations = Array.isArray(output.generations) ? output.generations : [];
  const first = Array.isArray(generations[0]) ? (generations[0][0] as AnyRecord | undefined) : undefined;
  const message = first && isRecord(first.message) ? first.message : undefined;
  const meta = message && isRecord(message.usage_metadata) ? message.usage_metadata : undefined;
  if (meta) {
    const inDetails = isRecord(meta.input_token_details) ? meta.input_token_details : {};
    const outDetails = isRecord(meta.output_token_details) ? meta.output_token_details : {};
    return usageOf({
      input_tokens: num(meta.input_tokens),
      output_tokens: num(meta.output_tokens),
      cached_input_tokens: num(inDetails.cache_read),
      reasoning_tokens: num(outDetails.reasoning),
    });
  }
  if (tokenUsage) {
    return usageOf({
      input_tokens: num(tokenUsage.promptTokens) ?? num(tokenUsage.input_tokens) ?? num(tokenUsage.prompt_tokens),
      output_tokens: num(tokenUsage.completionTokens) ?? num(tokenUsage.output_tokens) ?? num(tokenUsage.completion_tokens),
    });
  }
  return undefined;
}

function llmOutput(output: AnyRecord): unknown {
  const generations = Array.isArray(output.generations) ? output.generations : [];
  const flat = generations.flatMap((g) => (Array.isArray(g) ? g : []));
  const items = flat.map((g) => {
    if (!isRecord(g)) return g;
    if (g.message) return toMessage(g.message) ?? g.text;
    return g.text;
  });
  return items.length === 1 ? items[0] : items;
}

function responseModel(output: AnyRecord): string | undefined {
  const llmOut = isRecord(output.llmOutput) ? output.llmOutput : {};
  if (typeof llmOut.model_name === "string") return llmOut.model_name;
  if (typeof llmOut.model === "string") return llmOut.model;
  const generations = Array.isArray(output.generations) ? output.generations : [];
  const first = Array.isArray(generations[0]) ? (generations[0][0] as AnyRecord | undefined) : undefined;
  const message = first && isRecord(first.message) ? first.message : undefined;
  const meta = message && isRecord(message.response_metadata) ? message.response_metadata : undefined;
  if (meta && typeof meta.model_name === "string") return meta.model_name;
  if (meta && typeof meta.model === "string") return meta.model;
  return undefined;
}

interface Run {
  span?: SpanRecord;
  /** Hidden runs (LangGraph internals) keep no span; their children attach to this parent. */
  parent?: Parent;
}

export interface CaudalsCallbackHandlerOptions {
  /** Open a span for runs LangChain marks hidden (`langsmith:hidden`). Default false. */
  includeHidden?: boolean;
  /** Metadata key read as the session id. Default `thread_id`, then `session_id`, then `conversation_id`. */
  sessionKey?: string;
}

/**
 * A LangChain.js callback handler that turns chains, LangGraph nodes, chat
 * models, tools and retrievers into Caudals spans. Pass it in `callbacks`:
 *
 *   const handler = new CaudalsCallbackHandler();
 *   await graph.invoke(input, { configurable: { thread_id: "conv-2041" }, callbacks: [handler] });
 *
 * Its methods are own properties, so LangChain uses it as is without
 * `@langchain/core` being a dependency of this package. A LangGraph
 * `thread_id` becomes the trace's session.
 */
export class CaudalsCallbackHandler {
  readonly name = "caudals";
  readonly awaitHandlers = true;
  readonly raiseError = false;
  readonly ignoreLLM = false;
  readonly ignoreChain = false;
  readonly ignoreAgent = false;
  readonly ignoreRetriever = false;
  readonly ignoreCustomEvent = true;
  readonly lc_serializable = false;

  // Methods are assigned as own properties (LangChain copies own properties when it wraps plain handlers).
  readonly copy: () => CaudalsCallbackHandler;
  readonly handleChainStart: (...args: unknown[]) => void;
  readonly handleChainEnd: (outputs: unknown, runId: string) => void;
  readonly handleChainError: (error: unknown, runId: string) => void;
  readonly handleLLMStart: (...args: unknown[]) => void;
  readonly handleChatModelStart: (...args: unknown[]) => void;
  readonly handleLLMEnd: (output: unknown, runId: string) => void;
  readonly handleLLMError: (error: unknown, runId: string) => void;
  readonly handleToolStart: (...args: unknown[]) => void;
  readonly handleToolEnd: (output: unknown, runId: string) => void;
  readonly handleToolError: (error: unknown, runId: string) => void;
  readonly handleRetrieverStart: (...args: unknown[]) => void;
  readonly handleRetrieverEnd: (documents: unknown, runId: string) => void;
  readonly handleRetrieverError: (error: unknown, runId: string) => void;
  readonly toJSON: () => AnyRecord;

  constructor(options: CaudalsCallbackHandlerOptions = {}) {
    ensureResolver();
    const sessionKeys = options.sessionKey ? [options.sessionKey] : SESSION_KEYS;

    const parentFor = (parentRunId: unknown): Parent | undefined => {
      if (typeof parentRunId === "string" && runs.has(parentRunId)) {
        const run = runs.get(parentRunId) as Run;
        if (run.span) return { trace: run.span.trace, span: run.span };
        return run.parent;
      }
      return currentParent();
    };

    const open = (
      runId: unknown,
      parentRunId: unknown,
      tags: unknown,
      metadata: unknown,
      start: { kind: SpanKind; name: string; input?: unknown },
    ): SpanRecord | undefined => {
      if (typeof runId !== "string") return undefined;
      const parent = parentFor(parentRunId);
      if (!options.includeHidden && Array.isArray(tags) && tags.includes(HIDDEN_TAG)) {
        runs.set(runId, { parent });
        return undefined;
      }
      const meta = isRecord(metadata) ? metadata : {};
      let sessionId: string | undefined;
      for (const key of sessionKeys) {
        const v = meta[key];
        if (typeof v === "string" || typeof v === "number") {
          sessionId = String(v);
          break;
        }
      }
      const span = startSpanRecord({
        kind: start.kind,
        name: start.name,
        input: start.input,
        parent: parent ?? null,
        integration: "langchain",
        trace: sessionId ? { sessionId } : undefined,
      });
      if (!parent && sessionId) {
        span.trace.sessionId = sessionId;
        emitSessionOnce({ id: sessionId }, span.startedAt);
      }
      const attributes: AnyRecord = {};
      for (const key of ["langgraph_node", "langgraph_step"]) if (meta[key] !== undefined) attributes[key] = meta[key];
      const visibleTags = Array.isArray(tags) ? tags.filter((t) => typeof t === "string" && !t.startsWith("graph:step") && !t.startsWith("seq:step")) : [];
      if (visibleTags.length > 0) attributes.tags = visibleTags;
      if (Object.keys(attributes).length > 0) span.attributes = attributes;
      span.extra.langchainRunId = runId;
      runs.set(runId, { span });
      return span;
    };

    const close = (runId: unknown, end: { output?: unknown; error?: unknown }, fill?: (span: SpanRecord) => void): void => {
      if (typeof runId !== "string") return;
      const run = runs.get(runId);
      runs.delete(runId);
      if (!run?.span) return;
      if (run.span.kind === "llm") untrackFrameworkModelSpan(run.span);
      if (fill) fill(run.span);
      endSpanRecord(run.span, end);
    };

    const guard =
      <A extends unknown[]>(label: string, fn: (...args: A) => void) =>
      (...args: A): void => {
        try {
          fn(...args);
        } catch (err) {
          safeLog("debug", `LangChain ${label}`, err);
        }
      };

    // LangChain's CallbackManager calls handleChainStart(chain, inputs, runId, parentRunId, tags, metadata,
    // runType, runName, extra), whatever the declared types say. The declared order
    // (chain, inputs, runId, runType, tags, metadata, runName, parentRunId) is accepted too.
    this.handleChainStart = guard("chain start", (...args: unknown[]) => {
      const [chain, inputs, runId, a3, tags, metadata, a6, a7] = args;
      const declared = typeof a7 === "string" && isUuid(a7) && !(typeof a3 === "string" && isUuid(a3));
      const parentRunId = declared ? a7 : a3;
      const runName = declared ? a6 : a7;
      const name = (typeof runName === "string" && runName) || serializedName(chain) || "chain";
      open(runId, parentRunId, tags, metadata, { kind: "chain", name, input: plain(inputs) });
    });
    this.handleChainEnd = guard("chain end", (outputs: unknown, runId: string) => close(runId, { output: plain(outputs) }));
    this.handleChainError = guard("chain error", (error: unknown, runId: string) => close(runId, { error }));

    const startModel = (args: unknown[], input: unknown) => {
      const [llm, , runId, parentRunId, extraParams, tags, metadata, runName] = args;
      const extra = isRecord(extraParams) ? extraParams : {};
      const invocation = isRecord(extra.invocation_params) ? extra.invocation_params : {};
      const meta = isRecord(metadata) ? metadata : {};
      const model =
        (typeof invocation.model === "string" && invocation.model) ||
        (typeof invocation.model_name === "string" && invocation.model_name) ||
        (typeof invocation.modelName === "string" && invocation.modelName) ||
        (typeof meta.ls_model_name === "string" && meta.ls_model_name) ||
        undefined;
      const provider = typeof meta.ls_provider === "string" ? meta.ls_provider : undefined;
      const name = model ? `chat ${model}` : (typeof runName === "string" && runName) || serializedName(llm) || "llm";
      const span = open(runId, parentRunId, tags, metadata, { kind: "llm", name, input });
      if (!span) return;
      const parameters: AnyRecord = {};
      for (const key of MODEL_PARAMETERS) if (invocation[key] !== undefined && invocation[key] !== null) parameters[key] = invocation[key];
      if (meta.ls_temperature !== undefined && parameters.temperature === undefined) parameters.temperature = meta.ls_temperature;
      span.model = {
        ...(provider ? { provider } : {}),
        ...(model ? { name: model } : {}),
        ...(Object.keys(parameters).length > 0 ? { parameters } : {}),
      };
      if (Object.keys(span.model).length === 0) span.model = undefined;
      trackFrameworkModelSpan(span);
    };

    // handleLLMStart(llm, prompts, runId, parentRunId?, extraParams?, tags?, metadata?, runName?)
    this.handleLLMStart = guard("LLM start", (...args: unknown[]) => startModel(args, args[1]));
    // handleChatModelStart(llm, messages[][], runId, parentRunId?, extraParams?, tags?, metadata?, runName?)
    this.handleChatModelStart = guard("chat model start", (...args: unknown[]) => {
      const batches = Array.isArray(args[1]) ? args[1] : [];
      const input = batches.length === 1 ? messageList(batches[0]) : batches.map(messageList);
      startModel(args, input);
    });
    this.handleLLMEnd = guard("LLM end", (output: unknown, runId: string) => {
      const out = isRecord(output) ? output : {};
      close(runId, { output: llmOutput(out) }, (span) => {
        const usage = llmUsage(out);
        if (usage && !span.usage) span.usage = usage;
        const model = responseModel(out);
        if (model && !span.model?.name) span.model = { ...(span.model ?? {}), name: model };
      });
    });
    this.handleLLMError = guard("LLM error", (error: unknown, runId: string) => close(runId, { error }));

    // handleToolStart(tool, input, runId, parentRunId?, tags?, metadata?, runName?, toolCallId?)
    this.handleToolStart = guard("tool start", (...args: unknown[]) => {
      const [tool, input, runId, parentRunId, tags, metadata, runName, toolCallId] = args;
      const name = (typeof runName === "string" && runName) || serializedName(tool) || "tool";
      const span = open(runId, parentRunId, tags, metadata, { kind: "tool", name });
      if (span) {
        span.tool = { name, arguments: parseMaybeJson(input), ...(typeof toolCallId === "string" ? { call_id: toolCallId } : {}) };
      }
    });
    this.handleToolEnd = guard("tool end", (output: unknown, runId: string) => {
      close(runId, {}, (span) => {
        const message = toMessage(output);
        span.tool = { ...(span.tool ?? {}), result: message ? message.content : plain(output) };
        if (isRecord(output) && typeof output.tool_call_id === "string" && !span.tool.call_id) span.tool.call_id = output.tool_call_id;
      });
    });
    this.handleToolError = guard("tool error", (error: unknown, runId: string) => close(runId, { error }));

    // handleRetrieverStart(retriever, query, runId, parentRunId?, tags?, metadata?, name?)
    this.handleRetrieverStart = guard("retriever start", (...args: unknown[]) => {
      const [retriever, query, runId, parentRunId, tags, metadata, name] = args;
      const span = open(runId, parentRunId, tags, metadata, {
        kind: "retrieval",
        name: (typeof name === "string" && name) || serializedName(retriever) || "retriever",
      });
      if (span) span.retrieval = { query };
    });
    this.handleRetrieverEnd = guard("retriever end", (documents: unknown, runId: string) => {
      close(runId, {}, (span) => {
        const docs = Array.isArray(documents) ? documents.map((d) => plainDocument(d) ?? { content: d }) : [];
        span.retrieval = { ...(span.retrieval ?? {}), documents: docs };
      });
    });
    this.handleRetrieverError = guard("retriever error", (error: unknown, runId: string) => close(runId, { error }));

    this.copy = () => this;
    this.toJSON = () => ({ lc: 1, type: "not_implemented", id: ["caudals", "CaudalsCallbackHandler"] });

  }
}

/**
 * Runs of every handler, by LangChain run id (a UUID). One map and one
 * context resolver for the process, so a handler made per request leaks nothing.
 */
const runs = new Map<string, Run>();
let resolverRegistered = false;

/** Code that LangChain runs inside a run (a LangGraph node, a tool, a lambda) nests under that run's span. */
function ensureResolver(): void {
  if (resolverRegistered) return;
  resolverRegistered = true;
  registerContextResolver(() => {
    if (runs.size === 0) return undefined;
    const als = (globalThis as Record<symbol, unknown>)[LC_ALS_KEY] as { getStore?: () => unknown } | undefined;
    const store = als?.getStore?.() as { extra?: Record<symbol, unknown> } | undefined;
    const config = store?.extra?.[LC_CHILD_CONFIG] as { callbacks?: unknown } | undefined;
    const callbacks = config?.callbacks as { getParentRunId?: () => unknown; _parentRunId?: unknown } | undefined;
    const parentRunId = typeof callbacks?.getParentRunId === "function" ? callbacks.getParentRunId() : callbacks?._parentRunId;
    if (typeof parentRunId !== "string") return undefined;
    const run = runs.get(parentRunId);
    return run?.span ?? run?.parent?.span ?? run?.parent?.trace;
  });
}

function parseMaybeJson(value: unknown): unknown {
  if (typeof value !== "string") return value;
  const trimmed = value.trim();
  if (!trimmed.startsWith("{") && !trimmed.startsWith("[")) return value;
  try {
    return JSON.parse(trimmed);
  } catch {
    return value;
  }
}

/** A new Caudals LangChain callback handler. */
export function caudalsCallbacks(options: CaudalsCallbackHandlerOptions = {}): CaudalsCallbackHandler {
  return new CaudalsCallbackHandler(options);
}
