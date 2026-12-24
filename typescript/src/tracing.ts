import {
  currentParent,
  currentSession,
  createTraceId,
  getStore,
  runInContext,
  SpanRecord,
  SPAN_KINDS,
  TraceRecord,
  type AgentInfo,
  type ContextState,
  type ErrorInfo,
  type ModelInfo,
  type Parent,
  type RetrievalInfo,
  type SessionInfo,
  type SpanKind,
  type ToolInfo,
  type Usage,
} from "./context.js";
import { normalizeTraceId, nowIso, toIso } from "./ids.js";
import { safeLog, warnOnce } from "./logger.js";
import { errorToJson } from "./serialize.js";
import { buildSpanEvent, buildTraceEvent, canSend, emitSessionOnce, enqueue, getConfig } from "./state.js";

export type { SpanKind, ModelInfo, Usage, ToolInfo, RetrievalInfo, AgentInfo };

// ---------------------------------------------------------------------------
// Record lifecycle (internal; integrations use these too)
// ---------------------------------------------------------------------------

export interface TraceStartOptions {
  name?: string;
  input?: unknown;
  agent?: string;
  environment?: string;
  sessionId?: string;
  userId?: string;
  metadata?: Record<string, unknown>;
  tags?: string[];
  traceId?: string;
  startedAt?: string;
  /** Overrides the sample rate for this trace. */
  sampled?: boolean;
}

export function startTraceRecord(options: TraceStartOptions = {}): TraceRecord {
  const config = getConfig();
  const session = currentSession();
  const sampled =
    options.sampled ?? (config.sampleRate >= 1 ? true : config.sampleRate <= 0 ? false : Math.random() < config.sampleRate);
  const trace = new TraceRecord(
    options.traceId ? normalizeTraceId(options.traceId) : createTraceId(),
    options.agent ?? session?.agent ?? config.agent,
    options.environment ?? config.environment,
    sampled,
    options.sessionId ?? session?.id,
    options.userId ?? session?.userId,
    options.startedAt,
  );
  trace.name = options.name;
  trace.input = options.input;
  trace.metadata = options.metadata ? { ...options.metadata } : undefined;
  trace.tags = options.tags ? [...options.tags] : undefined;
  return trace;
}

export interface SpanStartOptions {
  kind?: SpanKind;
  name: string;
  input?: unknown;
  model?: ModelInfo;
  attributes?: Record<string, unknown>;
  tool?: ToolInfo;
  retrieval?: RetrievalInfo;
  agent?: AgentInfo;
  startedAt?: string;
  integration?: string;
  /** Parent to use instead of the current context; `null` forces a new trace. */
  parent?: Parent | null;
  /** Options for the implicit trace when the span opens one. */
  trace?: TraceStartOptions;
}

export function startSpanRecord(options: SpanStartOptions): SpanRecord {
  const parent = options.parent === undefined ? currentParent() : options.parent ?? undefined;
  const kind = options.kind && SPAN_KINDS.includes(options.kind) ? options.kind : "function";
  if (parent) {
    const span = new SpanRecord(parent.trace, parent.span, kind, options.name, options.startedAt);
    applySpanStart(span, options);
    return span;
  }
  const trace = startTraceRecord({
    name: options.name,
    input: options.input,
    startedAt: options.startedAt,
    ...(options.trace ?? {}),
  });
  const span = new SpanRecord(trace, undefined, kind, options.name, options.startedAt ?? trace.startedAt);
  trace.implicitRoot = span;
  applySpanStart(span, options);
  return span;
}

function applySpanStart(span: SpanRecord, options: SpanStartOptions): void {
  span.input = options.input;
  span.model = options.model;
  span.attributes = options.attributes ? { ...options.attributes } : undefined;
  span.tool = options.tool;
  span.retrieval = options.retrieval;
  span.agent = options.agent;
  span.integration = options.integration;
}

export interface EndOptions {
  output?: unknown;
  error?: unknown;
  endedAt?: string;
}

export function endSpanRecord(span: SpanRecord, options: EndOptions = {}): void {
  try {
    if (span.ended) return;
    if (options.output !== undefined) span.output = options.output;
    if (options.error !== undefined) markError(span, options.error);
    span.endedAt = toIso(options.endedAt) ?? nowIso();
    span.ended = true;
    if (span.kind === "llm" && span.usage) addUsage(span.trace.usageTotals, span.usage);
    if (span.trace.sampled && canSend()) {
      if (span.trace.agent) enqueue(buildSpanEvent(span));
    }
    if (span.trace.implicitRoot === span) {
      const trace = span.trace;
      if (trace.input === undefined) trace.input = span.input;
      endTraceRecord(trace, {
        output: span.output,
        error: span.status === "error" ? span.error ?? { type: "Error", message: "" } : undefined,
        endedAt: span.endedAt,
      });
    }
  } catch (err) {
    safeLog("error", "could not end a span", err);
  }
}

export function endTraceRecord(trace: TraceRecord, options: EndOptions = {}): void {
  try {
    if (trace.ended) return;
    if (options.output !== undefined) trace.output = options.output;
    if (options.error !== undefined) {
      trace.status = "error";
      trace.error = toErrorInfo(options.error);
    }
    trace.endedAt = toIso(options.endedAt) ?? nowIso();
    trace.ended = true;
    if (!trace.sampled || !canSend()) return;
    if (!trace.agent) {
      warnOnce("no-agent", "no agent set: pass agent to init() or set CAUDALS_AGENT; traces are not sent");
      return;
    }
    enqueue(buildTraceEvent(trace));
  } catch (err) {
    safeLog("error", "could not end a trace", err);
  }
}

function markError(span: SpanRecord, error: unknown): void {
  span.status = "error";
  span.error = toErrorInfo(error);
}

export function toErrorInfo(error: unknown): ErrorInfo {
  if (error && typeof error === "object" && "type" in error && "message" in error) {
    const e = error as { type: unknown; message: unknown };
    if (typeof e.type === "string" && typeof e.message === "string" && !(error instanceof Error)) {
      return { type: e.type, message: e.message };
    }
  }
  return errorToJson(error);
}

export function addUsage(total: Usage, usage: Usage): void {
  for (const key of ["input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens", "cost_usd"] as const) {
    const v = usage[key];
    if (typeof v === "number" && Number.isFinite(v)) total[key] = (total[key] ?? 0) + v;
  }
}

// ---------------------------------------------------------------------------
// Handles
// ---------------------------------------------------------------------------

/**
 * A handle on the current span. Inside the outermost `trace()` there is no
 * span yet, and the handle updates the trace itself.
 */
export class SpanHandle {
  /** @internal */
  constructor(readonly record: SpanRecord | TraceRecord) {}

  get id(): string {
    return this.record.id;
  }

  get traceId(): string {
    return this.record instanceof SpanRecord ? this.record.trace.id : this.record.id;
  }

  get isTrace(): boolean {
    return this.record instanceof TraceRecord;
  }

  get kind(): SpanKind | "trace" {
    return this.record instanceof SpanRecord ? this.record.kind : "trace";
  }

  setName(name: string): this {
    this.record.name = name;
    return this;
  }

  setInput(input: unknown): this {
    this.record.input = input;
    return this;
  }

  setOutput(output: unknown): this {
    this.record.output = output;
    return this;
  }

  /** Span attributes; on a trace, its metadata. */
  setAttributes(attributes: Record<string, unknown>): this {
    if (this.record instanceof SpanRecord) this.record.attributes = { ...(this.record.attributes ?? {}), ...attributes };
    else this.record.metadata = { ...(this.record.metadata ?? {}), ...attributes };
    return this;
  }

  setAttribute(key: string, value: unknown): this {
    return this.setAttributes({ [key]: value });
  }

  setMetadata(metadata: Record<string, unknown>): this {
    return this.setAttributes(metadata);
  }

  setModel(model: ModelInfo): this {
    if (this.record instanceof SpanRecord) this.record.model = { ...(this.record.model ?? {}), ...model };
    return this;
  }

  setUsage(usage: Usage): this {
    if (this.record instanceof SpanRecord) this.record.usage = { ...(this.record.usage ?? {}), ...usage };
    return this;
  }

  setTool(tool: ToolInfo): this {
    if (this.record instanceof SpanRecord) this.record.tool = { ...(this.record.tool ?? {}), ...tool };
    return this;
  }

  setRetrieval(retrieval: RetrievalInfo): this {
    if (this.record instanceof SpanRecord) this.record.retrieval = { ...(this.record.retrieval ?? {}), ...retrieval };
    return this;
  }

  setAgent(agent: AgentInfo): this {
    if (this.record instanceof SpanRecord) this.record.agent = { ...(this.record.agent ?? {}), ...agent };
    return this;
  }

  /** Records that this agent hands the conversation to another agent. */
  setHandoff(to: string): this {
    if (this.record instanceof SpanRecord) {
      this.record.agent = { name: this.record.agent?.name ?? this.record.name, ...(this.record.agent ?? {}), handoff_to: to };
    }
    return this;
  }

  setError(error: unknown): this {
    this.record.status = "error";
    this.record.error = toErrorInfo(error);
    return this;
  }

  setStatus(status: "ok" | "error"): this {
    this.record.status = status;
    if (status === "ok") this.record.error = undefined;
    return this;
  }

  /** Trace only: tags. */
  setTags(tags: string[]): this {
    const trace = this.record instanceof SpanRecord ? this.record.trace : this.record;
    trace.tags = [...tags];
    return this;
  }

  /** Trace only: the end user. */
  setUserId(userId: string): this {
    const trace = this.record instanceof SpanRecord ? this.record.trace : this.record;
    trace.userId = userId;
    return this;
  }

  /** Trace only: the conversation. */
  setSessionId(sessionId: string): this {
    const trace = this.record instanceof SpanRecord ? this.record.trace : this.record;
    trace.sessionId = sessionId;
    return this;
  }

  /** Ends a span opened with `startSpan()`. Spans opened by `span()` and `trace()` end on their own. */
  end(output?: unknown): void {
    if (this.record instanceof SpanRecord) endSpanRecord(this.record, { output });
    else endTraceRecord(this.record, { output });
  }

  get ended(): boolean {
    return this.record.ended;
  }
}

/** The current span (or trace, inside the outermost `trace()`), if any. */
export function getCurrentSpan(): SpanHandle | undefined {
  const parent = currentParent();
  if (!parent) return undefined;
  return new SpanHandle(parent.span ?? parent.trace);
}

export function getCurrentTraceId(): string | undefined {
  return currentParent()?.trace.id;
}

// ---------------------------------------------------------------------------
// trace(), span(), session()
// ---------------------------------------------------------------------------

export interface TraceOptions {
  name?: string;
  /** Kind of the span when this function runs inside another trace. Default `function`. */
  kind?: SpanKind;
  agent?: string;
  environment?: string;
  sessionId?: string;
  userId?: string;
  metadata?: Record<string, unknown>;
  tags?: string[];
  /** Record the arguments as input. Default true. */
  captureInput?: boolean;
  /** Record the return value as output. Default true. */
  captureOutput?: boolean;
  /** Turns the arguments into the recorded input. */
  mapInput?: (...args: unknown[]) => unknown;
  /** Turns the return value into the recorded output. */
  mapOutput?: (result: unknown) => unknown;
  /** Use this trace id (32 hex or a UUID) when the function opens a trace. */
  traceId?: string;
}

type AnyFunction = (...args: any[]) => any;

/**
 * Wraps a function so each call is traced. The outermost call opens a trace
 * (one turn or request); a call inside another trace opens a span.
 *
 *   const answer = trace("answer", async (question: string) => ...);
 */
export function trace<F extends AnyFunction>(fn: F): F;
export function trace<F extends AnyFunction>(name: string, fn: F): F;
export function trace<F extends AnyFunction>(options: TraceOptions, fn: F): F;
export function trace<F extends AnyFunction>(a: string | TraceOptions | F, b?: F): F {
  const fn = (typeof a === "function" ? a : b) as F;
  if (typeof fn !== "function") throw new TypeError("trace() needs a function to wrap");
  const options: TraceOptions = typeof a === "string" ? { name: a } : typeof a === "function" ? {} : { ...a };
  const name = options.name || fn.name || "trace";
  const wrapped = function (this: unknown, ...args: unknown[]): unknown {
    let input: unknown;
    if (options.captureInput !== false) {
      try {
        input = options.mapInput ? options.mapInput(...args) : args.length === 0 ? undefined : args.length === 1 ? args[0] : args;
      } catch (err) {
        safeLog("debug", "mapInput threw", err);
      }
    }
    let opened: Opened;
    try {
      opened = openForTrace(name, options, input);
    } catch (err) {
      safeLog("error", "could not open a trace", err);
      return fn.apply(this, args);
    }
    return runOpened(opened, options, () => fn.apply(this, args));
  };
  try {
    Object.defineProperty(wrapped, "name", { value: fn.name, configurable: true });
  } catch {
    // Some runtimes freeze function names.
  }
  return wrapped as unknown as F;
}

interface Opened {
  record: SpanRecord | TraceRecord;
  state: ContextState;
}

function openForTrace(name: string, options: TraceOptions, input: unknown): Opened {
  const parent = currentParent();
  const store = getStore();
  if (parent) {
    const span = startSpanRecord({ kind: options.kind ?? "function", name, input, parent });
    if (options.metadata) span.attributes = { ...(span.attributes ?? {}), ...options.metadata };
    return { record: span, state: { trace: span.trace, span, session: store?.session } };
  }
  const traceRecord = startTraceRecord({
    name,
    input,
    agent: options.agent,
    environment: options.environment,
    sessionId: options.sessionId,
    userId: options.userId,
    metadata: options.metadata,
    tags: options.tags,
    traceId: options.traceId,
  });
  return { record: traceRecord, state: { trace: traceRecord, span: undefined, session: store?.session } };
}

function finish(record: SpanRecord | TraceRecord, options: { captureOutput?: boolean; mapOutput?: (r: unknown) => unknown }, result: unknown, error?: unknown): void {
  let output: unknown;
  if (error === undefined && options.captureOutput !== false) {
    try {
      output = options.mapOutput ? options.mapOutput(result) : result;
    } catch (err) {
      safeLog("debug", "mapOutput threw", err);
    }
  }
  // An output set by hand with setOutput() wins over the return value.
  if (record.output !== undefined) output = undefined;
  if (record instanceof SpanRecord) endSpanRecord(record, { output, error });
  else endTraceRecord(record, { output, error });
}

function runOpened(opened: Opened, options: TraceOptions, call: () => unknown): unknown {
  let result: unknown;
  try {
    result = runInContext(opened.state, call);
  } catch (err) {
    finish(opened.record, options, undefined, err ?? new Error("unknown error"));
    throw err;
  }
  return observeResult(result, opened, options);
}

function isPromiseLike(value: unknown): value is PromiseLike<unknown> {
  return !!value && (typeof value === "object" || typeof value === "function") && typeof (value as { then?: unknown }).then === "function";
}

function isAsyncIterator(value: unknown): value is AsyncIterator<unknown> & AsyncIterable<unknown> {
  return (
    !!value &&
    typeof value === "object" &&
    typeof (value as { next?: unknown }).next === "function" &&
    typeof (value as Record<symbol, unknown>)[Symbol.asyncIterator] === "function"
  );
}

function isGenerator(value: unknown): value is Generator<unknown> {
  return (
    !!value &&
    typeof value === "object" &&
    typeof (value as { next?: unknown }).next === "function" &&
    typeof (value as { throw?: unknown }).throw === "function" &&
    typeof (value as Record<symbol, unknown>)[Symbol.iterator] === "function"
  );
}

function observeResult(result: unknown, opened: Opened, options: TraceOptions): unknown {
  if (isPromiseLike(result)) {
    // Observe on the side and hand back the original promise, so methods of
    // promise subclasses keep working.
    result.then(
      (value) => {
        if (isAsyncIterator(value) || isGenerator(value)) {
          // A promise of a stream: keep the record open until it is consumed is
          // not possible without replacing the value, so record what we have.
          finish(opened.record, options, "[stream]");
        } else {
          finish(opened.record, options, value);
        }
      },
      (err: unknown) => finish(opened.record, options, undefined, err ?? new Error("rejected")),
    );
    return result;
  }
  if (isAsyncIterator(result)) return wrapAsyncIterator(result, opened, options);
  if (isGenerator(result)) return wrapGenerator(result, opened, options);
  finish(opened.record, options, result);
  return result;
}

const MAX_COLLECTED = 1000;

function collectedOutput(items: unknown[]): unknown {
  if (items.length > 0 && items.every((i) => typeof i === "string")) return (items as string[]).join("");
  return items;
}

function wrapGenerator(gen: Generator<unknown>, opened: Opened, options: TraceOptions): Generator<unknown> {
  const items: unknown[] = [];
  let done = false;
  const settle = (error?: unknown) => {
    if (done) return;
    done = true;
    finish(opened.record, options, collectedOutput(items), error);
  };
  const step = (method: "next" | "return" | "throw", arg?: unknown): IteratorResult<unknown> => {
    let res: IteratorResult<unknown>;
    try {
      res = runInContext(opened.state, () => (gen[method] as (a?: unknown) => IteratorResult<unknown>).call(gen, arg));
    } catch (err) {
      settle(err);
      throw err;
    }
    if (res.done) settle();
    else if (items.length < MAX_COLLECTED) items.push(res.value);
    return res;
  };
  const wrapper = {
    next: (arg?: unknown) => step("next", arg),
    return: (value?: unknown) => {
      const res = step("return", value);
      settle();
      return res;
    },
    throw: (err?: unknown) => step("throw", err),
    [Symbol.iterator]() {
      return wrapper;
    },
  };
  return wrapper as unknown as Generator<unknown>;
}

function wrapAsyncIterator(
  it: AsyncIterator<unknown> & AsyncIterable<unknown>,
  opened: Opened,
  options: TraceOptions,
): AsyncGenerator<unknown> {
  const items: unknown[] = [];
  let done = false;
  const settle = (error?: unknown) => {
    if (done) return;
    done = true;
    finish(opened.record, options, collectedOutput(items), error);
  };
  const step = async (method: "next" | "return" | "throw", arg?: unknown): Promise<IteratorResult<unknown>> => {
    const fn = (it as unknown as Record<string, unknown>)[method] as ((a?: unknown) => Promise<IteratorResult<unknown>>) | undefined;
    if (typeof fn !== "function") {
      if (method === "return") {
        settle();
        return { done: true, value: arg };
      }
      settle(arg);
      throw arg;
    }
    let res: IteratorResult<unknown>;
    try {
      res = await runInContext(opened.state, () => fn.call(it, arg));
    } catch (err) {
      settle(err);
      throw err;
    }
    if (res.done) settle();
    else if (items.length < MAX_COLLECTED) items.push(res.value);
    return res;
  };
  const wrapper = {
    next: (arg?: unknown) => step("next", arg),
    return: async (value?: unknown) => {
      const res = await step("return", value);
      settle();
      return res;
    },
    throw: (err?: unknown) => step("throw", err),
    [Symbol.asyncIterator]() {
      return wrapper;
    },
  };
  return wrapper as unknown as AsyncGenerator<unknown>;
}

export interface SpanOptions {
  name: string;
  /** Default `function`. */
  kind?: SpanKind;
  input?: unknown;
  model?: ModelInfo;
  attributes?: Record<string, unknown>;
  tool?: ToolInfo;
  retrieval?: RetrievalInfo;
  agent?: AgentInfo;
}

/**
 * Runs `fn` now inside a span and returns what it returns. With no trace
 * around it, the span opens an implicit trace.
 *
 *   const docs = await span({ kind: "retrieval", name: "search" }, async (s) => { ... });
 */
export function span<T>(options: SpanOptions | string, fn: (span: SpanHandle) => T): T {
  const opts: SpanOptions = typeof options === "string" ? { name: options } : options;
  let record: SpanRecord;
  try {
    record = startSpanRecord({ ...opts, kind: opts.kind ?? "function" });
  } catch (err) {
    safeLog("error", "could not open a span", err);
    return fn(new SpanHandle(new SpanRecord(new TraceRecord(createTraceId(), undefined, "production", false), undefined, "function", opts.name)));
  }
  const handle = new SpanHandle(record);
  const opened: Opened = { record, state: { trace: record.trace, span: record, session: getStore()?.session } };
  // The callback's return value is the output unless it set one by hand.
  return runOpened(opened, {}, () => fn(handle)) as T;
}

/**
 * Opens a span that stays open until `handle.end()`. Use `span()` when the
 * work fits in a callback.
 */
export function startSpan(options: SpanOptions | string): SpanHandle {
  const opts: SpanOptions = typeof options === "string" ? { name: options } : options;
  try {
    return new SpanHandle(startSpanRecord({ ...opts, kind: opts.kind ?? "function" }));
  } catch (err) {
    safeLog("error", "could not open a span", err);
    return new SpanHandle(new SpanRecord(new TraceRecord(createTraceId(), undefined, "production", false), undefined, "function", opts.name));
  }
}

/** Runs `fn` with a handle on the span or trace it opens, ending it when `fn` settles. */
export function withSpanHandle<T>(handle: SpanHandle, fn: () => T): T {
  const record = handle.record;
  const state: ContextState =
    record instanceof SpanRecord
      ? { trace: record.trace, span: record, session: getStore()?.session }
      : { trace: record, span: undefined, session: getStore()?.session };
  return runInContext(state, fn);
}

export interface SessionOptions {
  id: string;
  /** The agent the session belongs to. Defaults to the agent given to `init()`. */
  agent?: string;
  userId?: string;
  metadata?: Record<string, unknown>;
  tags?: string[];
}

/** Groups every trace opened inside `fn` into one conversation. */
export function session<T>(options: SessionOptions, fn: () => T): T {
  if (!options || typeof options.id !== "string" || options.id.length === 0) {
    safeLog("warn", "session() needs an id; running without a session");
    return fn();
  }
  if (options.id.length > 128) safeLog("warn", "session ids hold at most 128 characters; cutting it");
  const info: SessionInfo = {
    id: options.id.slice(0, 128),
    agent: options.agent,
    userId: options.userId,
    metadata: options.metadata,
    tags: options.tags,
  };
  emitSessionOnce(info, nowIso());
  const store = getStore();
  return runInContext({ trace: store?.trace, span: store?.span, session: info }, fn);
}
