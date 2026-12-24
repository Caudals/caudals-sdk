import { currentParent, getStore, runInContext, SpanRecord, type SpanKind } from "../context.js";
import { safeLog } from "../logger.js";
import { endSpanRecord, startSpanRecord } from "../tracing.js";
import { num, usageOf } from "./llm.js";

type AnyRecord = Record<string, unknown>;

function isRecord(value: unknown): value is AnyRecord {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function parseJson(value: unknown): unknown {
  if (typeof value !== "string") return value;
  const t = value.trim();
  if (!t.startsWith("{") && !t.startsWith("[") && !t.startsWith('"')) return value;
  try {
    return JSON.parse(t);
  } catch {
    return value;
  }
}

function contentOutput(content: unknown, text?: unknown): unknown {
  const parts = Array.isArray(content) ? content : [];
  const texts: string[] = [];
  const toolCalls: unknown[] = [];
  for (const p of parts) {
    if (!isRecord(p)) continue;
    if (p.type === "text" && typeof p.text === "string") texts.push(p.text);
    if (p.type === "tool-call") toolCalls.push({ id: p.toolCallId, name: p.toolName, arguments: p.input ?? p.args });
  }
  if (texts.length === 0 && typeof text === "string") texts.push(text);
  const message: AnyRecord = { role: "assistant", content: texts.length > 0 ? texts.join("") : null };
  if (toolCalls.length > 0) message.tool_calls = toolCalls;
  return message;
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

function eventInput(event: AnyRecord): unknown {
  if (Array.isArray(event.messages)) {
    const messages = [...event.messages];
    const instructions = event.instructions ?? event.system;
    if (typeof instructions === "string" && instructions) messages.unshift({ role: "system", content: instructions });
    return messages;
  }
  return event.prompt;
}

function providerName(provider: unknown): string | undefined {
  // The AI SDK names providers like "openai.chat" or "anthropic.messages".
  return typeof provider === "string" && provider ? provider.split(".")[0] : undefined;
}

interface CallState {
  span: SpanRecord;
  llm?: SpanRecord;
}

/**
 * A telemetry integration for the AI SDK 7 (`ai`). `init()` registers it
 * globally when `ai` 7 or later is installed; you can also pass it per call:
 *
 *   await generateText({ model, prompt, telemetry: { integrations: [caudalsTelemetry()] } });
 *
 * Each call becomes a `chain` span with an `llm` span per model call and a
 * `tool` span per tool execution, nested under the current `trace()`.
 */
export class CaudalsTelemetryIntegration {
  readonly name = "caudals";
  private readonly calls = new Map<string, CallState>();
  private readonly tools = new Map<string, SpanRecord>();
  private readonly embeds = new Map<string, SpanRecord>();

  onStart = (event: AnyRecord): void => {
    this.guard(() => {
      const callId = String(event.callId ?? "");
      if (!callId || this.calls.has(callId)) return;
      const name = (typeof event.functionId === "string" && event.functionId) || (typeof event.operationId === "string" && event.operationId) || "ai";
      const span = startSpanRecord({
        kind: "chain",
        name,
        input: event.recordInputs === false ? undefined : eventInput(event),
        integration: "vercel-ai",
        attributes: isRecord(event.metadata) ? { ...event.metadata } : undefined,
      });
      this.calls.set(callId, { span });
    });
  };

  onLanguageModelCallStart = (event: AnyRecord): void => {
    this.guard(() => {
      const state = this.calls.get(String(event.callId ?? ""));
      const model = typeof event.modelId === "string" ? event.modelId : undefined;
      const parent = state ? { trace: state.span.trace, span: state.span } : undefined;
      const llm = startSpanRecord({
        kind: "llm",
        name: model ? `chat ${model}` : "chat",
        input: event.recordInputs === false ? undefined : eventInput(event),
        model: { provider: providerName(event.provider), name: model },
        integration: "vercel-ai",
        parent: parent ?? undefined,
      });
      if (!llm.model?.provider) delete llm.model?.provider;
      if (state) state.llm = llm;
      else this.calls.set(String(event.callId ?? llm.id), { span: llm, llm });
    });
  };

  executeLanguageModelCall = (options: AnyRecord): unknown => {
    const execute = options.execute as () => unknown;
    const llm = this.calls.get(String(options.callId ?? ""))?.llm;
    if (!llm || llm.ended) return execute();
    return runInContext({ trace: llm.trace, span: llm, session: getStore()?.session }, execute);
  };

  onLanguageModelCallEnd = (event: AnyRecord): void => {
    this.guard(() => {
      const state = this.calls.get(String(event.callId ?? ""));
      const llm = state?.llm;
      if (!llm) return;
      state.llm = undefined;
      const usage = aiSdkUsage(event.usage);
      if (usage) llm.usage = usage;
      if (typeof event.modelId === "string") llm.model = { ...(llm.model ?? {}), name: event.modelId };
      if (event.finishReason) llm.attributes = { ...(llm.attributes ?? {}), finish_reason: finishReason(event.finishReason) };
      endSpanRecord(llm, { output: event.recordOutputs === false ? undefined : contentOutput(event.content, event.text) });
      if (state.span === llm) this.calls.delete(String(event.callId ?? ""));
    });
  };

  onToolExecutionStart = (event: AnyRecord): void => {
    this.guard(() => {
      const call = isRecord(event.toolCall) ? event.toolCall : {};
      const id = String(call.toolCallId ?? "");
      const state = this.calls.get(String(event.callId ?? ""));
      const name = typeof call.toolName === "string" ? call.toolName : "tool";
      const span = startSpanRecord({
        kind: "tool",
        name,
        tool: { name, call_id: id || undefined, arguments: event.recordInputs === false ? undefined : call.input ?? call.args },
        integration: "vercel-ai",
        parent: state ? { trace: state.span.trace, span: state.span } : undefined,
      });
      this.tools.set(id || span.id, span);
    });
  };

  executeTool = (options: AnyRecord): unknown => {
    const execute = options.execute as () => unknown;
    const call = isRecord(options.toolCall) ? options.toolCall : {};
    const span = this.tools.get(String(options.toolCallId ?? call.toolCallId ?? ""));
    if (!span || span.ended) return execute();
    return runInContext({ trace: span.trace, span, session: getStore()?.session }, execute);
  };

  onToolExecutionEnd = (event: AnyRecord): void => {
    this.guard(() => {
      const call = isRecord(event.toolCall) ? event.toolCall : {};
      const id = String(call.toolCallId ?? "");
      const span = this.tools.get(id);
      if (!span) return;
      this.tools.delete(id);
      const out = isRecord(event.toolOutput) ? event.toolOutput : {};
      if (out.type === "tool-error") {
        endSpanRecord(span, { error: out.error ?? new Error("tool error") });
        return;
      }
      span.tool = { ...(span.tool ?? {}), result: event.recordOutputs === false ? undefined : out.output ?? out.result };
      endSpanRecord(span);
    });
  };

  onStepError = (event: AnyRecord): void => {
    this.guard(() => {
      const state = this.calls.get(String(event.callId ?? ""));
      if (state?.llm) {
        endSpanRecord(state.llm, { error: event.error ?? new Error("step failed") });
        state.llm = undefined;
      }
    });
  };

  onEmbedStart = (event: AnyRecord): void => {
    this.guard(() => {
      const model = typeof event.modelId === "string" ? event.modelId : undefined;
      const key = String(event.embedCallId ?? event.callId ?? "");
      const state = this.calls.get(String(event.callId ?? ""));
      const span = startSpanRecord({
        kind: "embedding",
        name: model ? `embeddings ${model}` : "embeddings",
        input: event.recordInputs === false ? undefined : event.values ?? event.value,
        model: { provider: providerName(event.provider), name: model },
        integration: "vercel-ai",
        parent: state ? { trace: state.span.trace, span: state.span } : undefined,
      });
      this.embeds.set(key, span);
    });
  };

  onEmbedEnd = (event: AnyRecord): void => {
    this.guard(() => {
      const key = String(event.embedCallId ?? event.callId ?? "");
      const span = this.embeds.get(key);
      if (!span) return;
      this.embeds.delete(key);
      const usage = isRecord(event.usage) ? usageOf({ input_tokens: num(event.usage.tokens) ?? num(event.usage.inputTokens) }) : undefined;
      if (usage) span.usage = usage;
      const embeddings = Array.isArray(event.embeddings) ? event.embeddings : [];
      endSpanRecord(span, { output: { embeddings: embeddings.length } });
    });
  };

  onEnd = (event: AnyRecord): void => {
    this.guard(() => {
      const callId = String(event.callId ?? "");
      const state = this.calls.get(callId);
      if (!state) return;
      this.calls.delete(callId);
      if (state.llm && !state.llm.ended) endSpanRecord(state.llm);
      const usage = aiSdkUsage(event.totalUsage ?? event.usage);
      if (usage && state.span.kind !== "llm") state.span.attributes = { ...(state.span.attributes ?? {}), total_usage: usage };
      if (event.finishReason) state.span.attributes = { ...(state.span.attributes ?? {}), finish_reason: finishReason(event.finishReason) };
      let output: unknown;
      if (event.recordOutputs !== false) {
        // The final answer: an object, the last step's text, else the last step's content.
        const finalStep = isRecord(event.finalStep) ? event.finalStep : undefined;
        if (event.object !== undefined) output = event.object;
        else if (typeof event.text === "string" && event.text) output = event.text;
        else output = contentOutput(finalStep?.content ?? event.content, event.text);
        if (isRecord(output) && output.role === "assistant" && typeof output.content === "string" && !output.tool_calls) output = output.content;
      }
      endSpanRecord(state.span, { output });
    });
  };

  onAbort = (event: AnyRecord): void => {
    this.fail(event, new Error("aborted"));
  };

  onError = (event: unknown): void => {
    const e = isRecord(event) ? event : {};
    this.fail(e, e.error ?? event);
  };

  private fail(event: AnyRecord, error: unknown): void {
    this.guard(() => {
      const callId = String(event.callId ?? "");
      const state = this.calls.get(callId);
      if (!state) return;
      this.calls.delete(callId);
      if (state.llm && !state.llm.ended) endSpanRecord(state.llm, { error });
      endSpanRecord(state.span, { error });
    });
  }

  private guard(fn: () => void): void {
    try {
      fn();
    } catch (err) {
      safeLog("debug", "AI SDK telemetry", err);
    }
  }
}

function finishReason(value: unknown): unknown {
  return isRecord(value) && "unified" in value ? value.unified : value;
}

/** A new AI SDK 7 telemetry integration. */
export function caudalsTelemetry(): CaudalsTelemetryIntegration {
  return new CaudalsTelemetryIntegration();
}

const REGISTERED = Symbol.for("caudals.vercelAI.integration");

/** Adds the integration to the AI SDK 7 global registry (`registerTelemetry`), once per process. */
export function registerVercelAITelemetry(): boolean {
  const g = globalThis as Record<string | symbol, unknown>;
  if (g[REGISTERED]) return true;
  const integration = new CaudalsTelemetryIntegration();
  const list = Array.isArray(g.AI_SDK_TELEMETRY_INTEGRATIONS) ? (g.AI_SDK_TELEMETRY_INTEGRATIONS as unknown[]) : [];
  list.push(integration);
  g.AI_SDK_TELEMETRY_INTEGRATIONS = list;
  Object.defineProperty(g, REGISTERED, { value: integration, configurable: true, writable: true });
  return true;
}

// ---------------------------------------------------------------------------
// AI SDK 4 to 6: an OpenTelemetry-compatible tracer for `experimental_telemetry`
// ---------------------------------------------------------------------------

type Attributes = Record<string, unknown>;

/** The OpenTelemetry `Span` methods the AI SDK calls. */
export class CaudalsOtelSpan {
  private readonly attributes: Attributes = {};
  private readonly events: Array<{ name: string; attributes?: Attributes }> = [];
  private status: { code: number; message?: string } = { code: 0 };
  private error?: unknown;

  constructor(
    readonly record: SpanRecord,
    private spanName: string,
    attributes?: Attributes,
  ) {
    if (attributes) Object.assign(this.attributes, attributes);
  }

  spanContext(): { traceId: string; spanId: string; traceFlags: number; isRemote?: boolean } {
    return { traceId: this.record.trace.id, spanId: this.record.id, traceFlags: 1 };
  }

  setAttribute(key: string, value: unknown): this {
    if (value !== undefined) this.attributes[key] = value;
    return this;
  }

  setAttributes(attributes: Attributes): this {
    for (const [k, v] of Object.entries(attributes ?? {})) if (v !== undefined) this.attributes[k] = v;
    return this;
  }

  addEvent(name: string, attributesOrTime?: unknown): this {
    this.events.push({ name, attributes: isRecord(attributesOrTime) ? (attributesOrTime as Attributes) : undefined });
    return this;
  }

  addLink(): this {
    return this;
  }

  addLinks(): this {
    return this;
  }

  setStatus(status: { code: number; message?: string }): this {
    this.status = status ?? { code: 0 };
    return this;
  }

  updateName(name: string): this {
    this.spanName = name;
    return this;
  }

  recordException(exception: unknown): void {
    this.error = exception;
  }

  isRecording(): boolean {
    return !this.record.ended;
  }

  end(): void {
    try {
      if (this.record.ended) return;
      applyAiAttributes(this.record, this.spanName, this.attributes);
      let error: unknown;
      if (this.status.code === 2) {
        error = this.error ?? { type: "Error", message: this.status.message ?? "error" };
      }
      endSpanRecord(this.record, { error });
    } catch (err) {
      safeLog("debug", "could not end an AI SDK span", err);
    }
  }
}

function kindForSpanName(name: string): SpanKind {
  if (/\.do(Generate|Stream)$/.test(name)) return "llm";
  if (/\.doEmbed$/.test(name)) return "embedding";
  if (name === "ai.toolCall" || name.endsWith(".toolCall")) return "tool";
  if (name.startsWith("ai.")) return "chain";
  return "function";
}

function str(value: unknown): string | undefined {
  return typeof value === "string" && value ? value : undefined;
}

function applyAiAttributes(record: SpanRecord, name: string, a: Attributes): void {
  record.name = str(a["ai.telemetry.functionId"]) && record.kind === "chain" && !record.parent?.integration ? String(a["ai.telemetry.functionId"]) : record.name;
  const model = str(a["ai.model.id"]) ?? str(a["gen_ai.request.model"]);
  const provider = providerName(a["ai.model.provider"]) ?? str(a["gen_ai.system"]);
  if (record.kind === "llm" || record.kind === "embedding") {
    record.model = { ...(record.model ?? {}), ...(provider ? { provider } : {}), ...(model ? { name: model } : {}) };
    const parameters: AnyRecord = {};
    for (const [k, v] of Object.entries(a)) if (k.startsWith("ai.settings.") && k !== "ai.settings.maxRetries") parameters[k.slice(12)] = v;
    if (Object.keys(parameters).length > 0) record.model.parameters = parameters;
    if (model) record.name = `${record.kind === "llm" ? "chat" : "embeddings"} ${model}`;
    const usage = usageOf({
      input_tokens: num(a["ai.usage.inputTokens"]) ?? num(a["ai.usage.promptTokens"]) ?? num(a["gen_ai.usage.input_tokens"]),
      output_tokens: num(a["ai.usage.outputTokens"]) ?? num(a["ai.usage.completionTokens"]) ?? num(a["gen_ai.usage.output_tokens"]),
      cached_input_tokens: num(a["ai.usage.cachedInputTokens"]),
      reasoning_tokens: num(a["ai.usage.reasoningTokens"]),
    });
    if (usage) record.usage = usage;
    if (record.input === undefined) record.input = parseJson(a["ai.prompt.messages"] ?? a["ai.values"] ?? a["ai.value"]);
    if (record.kind === "llm") {
      const toolCalls = parseJson(a["ai.response.toolCalls"]);
      const text = a["ai.response.text"];
      const message: AnyRecord = { role: "assistant", content: typeof text === "string" ? text : null };
      if (Array.isArray(toolCalls) && toolCalls.length > 0) message.tool_calls = toolCalls;
      if (a["ai.response.text"] !== undefined || message.tool_calls) record.output = message;
      else if (a["ai.response.object"] !== undefined) record.output = parseJson(a["ai.response.object"]);
    }
  } else if (record.kind === "tool") {
    const toolName = str(a["ai.toolCall.name"]);
    record.tool = {
      name: toolName,
      call_id: str(a["ai.toolCall.id"]),
      arguments: parseJson(a["ai.toolCall.args"] ?? a["ai.toolCall.input"]),
      result: parseJson(a["ai.toolCall.result"] ?? a["ai.toolCall.output"]),
    };
    if (toolName) record.name = toolName;
  } else {
    if (record.input === undefined && a["ai.prompt"] !== undefined) record.input = parseJson(a["ai.prompt"]);
    if (a["ai.response.text"] !== undefined) record.output = a["ai.response.text"];
    else if (a["ai.response.object"] !== undefined) record.output = parseJson(a["ai.response.object"]);
    else if (a["ai.value"] !== undefined || a["ai.values"] !== undefined) record.input = parseJson(a["ai.value"] ?? a["ai.values"]);
  }
  const attributes: AnyRecord = {};
  for (const [k, v] of Object.entries(a)) {
    if (k.startsWith("ai.telemetry.metadata.")) attributes[k.slice("ai.telemetry.metadata.".length)] = v;
    else if (k === "ai.response.finishReason") attributes.finish_reason = v;
    else if (k === "operation.name" || k === "ai.operationId") attributes.operation = v;
  }
  if (record.kind === "function") {
    for (const [k, v] of Object.entries(a)) if (!(k in attributes)) attributes[k] = v;
  }
  if (Object.keys(attributes).length > 0) record.attributes = { ...(record.attributes ?? {}), ...attributes };
  void name;
}

/**
 * An OpenTelemetry-compatible tracer for the AI SDK 4, 5 and 6, which take a
 * tracer in `experimental_telemetry`. Spans nest under the current `trace()`
 * and are sent as Caudals spans; no OpenTelemetry package is needed.
 *
 *   await generateText({ model, prompt, experimental_telemetry: { isEnabled: true, tracer: caudalsTracer() } });
 */
export class CaudalsTracer {
  startSpan(name: string, options?: { attributes?: Attributes }): CaudalsOtelSpan {
    const kind = kindForSpanName(name);
    const record = startSpanRecord({ kind, name, integration: "vercel-ai", parent: currentParent() ?? null });
    return new CaudalsOtelSpan(record, name, options?.attributes);
  }

  startActiveSpan<F extends (span: CaudalsOtelSpan) => unknown>(name: string, ...args: unknown[]): ReturnType<F> {
    const fn = args[args.length - 1] as F;
    const options = args.length > 1 && isRecord(args[0]) ? (args[0] as { attributes?: Attributes }) : undefined;
    const span = this.startSpan(name, options);
    return runInContext({ trace: span.record.trace, span: span.record, session: getStore()?.session }, () => fn(span)) as ReturnType<F>;
  }
}

/** A tracer for `experimental_telemetry: { isEnabled: true, tracer }` in the AI SDK 4 to 6. */
export function caudalsTracer(): CaudalsTracer {
  return new CaudalsTracer();
}

