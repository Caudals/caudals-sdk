import { currentParent, getStore, runInContext, SpanRecord, type ModelInfo, type Parent, type SpanKind, type Usage } from "../context.js";
import { safeLog } from "../logger.js";
import { endSpanRecord, startSpanRecord } from "../tracing.js";

/**
 * LLM spans opened by framework integrations (LangChain) whose model call does
 * not run inside our context. A provider call that starts while one of them is
 * open just under the current parent fills it instead of opening a second span.
 */
const frameworkSpans = new Set<SpanRecord>();

export function trackFrameworkModelSpan(span: SpanRecord): void {
  frameworkSpans.add(span);
}

export function untrackFrameworkModelSpan(span: SpanRecord): void {
  frameworkSpans.delete(span);
}

function sameModel(a: string | undefined, b: string | undefined): boolean {
  if (!a || !b) return true;
  const x = a.toLowerCase();
  const y = b.toLowerCase();
  return x === y || x.startsWith(y) || y.startsWith(x) || x.endsWith(`/${y}`) || y.endsWith(`/${x}`);
}

function findHost(parent: Parent | undefined, kind: SpanKind, model: string | undefined): SpanRecord | undefined {
  const current = parent?.span;
  if (current && current.kind === kind && !current.ended && !current.claimed) return current;
  let best: SpanRecord | undefined;
  for (const span of frameworkSpans) {
    if (span.ended) {
      frameworkSpans.delete(span);
      continue;
    }
    if (span.claimed || span.kind !== kind || !sameModel(span.model?.name, model)) continue;
    const under = parent ? span.trace === parent.trace && span.parent === parent.span : !span.parent && span.trace.implicitRoot === span;
    if (under && (!best || span.seq < best.seq)) best = span;
  }
  return best;
}

export interface ModelCallStart {
  kind?: "llm" | "embedding";
  name: string;
  integration: string;
  provider?: string;
  model?: string;
  parameters?: Record<string, unknown>;
  input?: unknown;
  attributes?: Record<string, unknown>;
}

export interface ModelCallEnd {
  output?: unknown;
  usage?: Usage;
  model?: ModelInfo;
  attributes?: Record<string, unknown>;
}

/** One provider call: either a span of its own, or a host LLM span it fills in. */
export class ModelCall {
  private done = false;

  constructor(
    readonly span: SpanRecord,
    readonly owned: boolean,
  ) {}

  /** Runs the provider call with this span as the current one, when the span is ours. */
  run<T>(fn: () => T): T {
    if (!this.owned) return fn();
    return runInContext({ trace: this.span.trace, span: this.span, session: getStore()?.session }, fn);
  }

  finish(end: ModelCallEnd = {}): void {
    if (this.done) return;
    this.done = true;
    try {
      const span = this.span;
      if (this.owned) {
        if (end.model) span.model = { ...(span.model ?? {}), ...pruneModel(end.model) };
        if (end.usage && hasNumbers(end.usage)) span.usage = end.usage;
        if (end.attributes) span.attributes = { ...(span.attributes ?? {}), ...end.attributes };
        endSpanRecord(span, { output: end.output });
        return;
      }
      // Filling a host span: model and usage only, and only what is missing.
      if (end.model) {
        const current = span.model ?? {};
        span.model = {
          ...current,
          name: current.name || end.model.name,
          provider: current.provider || end.model.provider,
          parameters: current.parameters || end.model.parameters,
        };
        if (!span.model.parameters) delete span.model.parameters;
        if (!span.model.provider) delete span.model.provider;
        if (!span.model.name) delete span.model.name;
      }
      if (end.usage && hasNumbers(end.usage) && !(span.usage && hasNumbers(span.usage))) span.usage = end.usage;
    } catch (err) {
      safeLog("debug", "could not record a model call", err);
    }
  }

  fail(error: unknown): void {
    if (this.done) return;
    this.done = true;
    if (this.owned) endSpanRecord(this.span, { error });
  }
}

function pruneModel(model: ModelInfo): ModelInfo {
  const out: ModelInfo = {};
  if (model.provider) out.provider = model.provider;
  if (model.name) out.name = model.name;
  if (model.parameters && Object.keys(model.parameters).length > 0) out.parameters = model.parameters;
  return out;
}

function hasNumbers(usage: Usage): boolean {
  return Object.values(usage).some((v) => typeof v === "number" && Number.isFinite(v));
}

export function beginModelCall(start: ModelCallStart): ModelCall {
  const kind = start.kind ?? "llm";
  const parent = currentParent();
  const host = findHost(parent, kind, start.model);
  if (host) {
    host.claimed = true;
    return new ModelCall(host, false);
  }
  const model = pruneModel({ provider: start.provider, name: start.model, parameters: start.parameters });
  const span = startSpanRecord({
    kind,
    name: start.name,
    input: start.input,
    model: Object.keys(model).length > 0 ? model : undefined,
    attributes: start.attributes,
    integration: start.integration,
    parent: parent ?? null,
  });
  return new ModelCall(span, true);
}

/** Removes undefined values and empty objects from request parameters. */
export function pickParameters(body: Record<string, unknown>, keys: readonly string[]): Record<string, unknown> | undefined {
  const out: Record<string, unknown> = {};
  for (const key of keys) {
    const v = body[key];
    if (v !== undefined && v !== null) out[key] = v;
  }
  return Object.keys(out).length > 0 ? out : undefined;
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

export function isPromiseLike(value: unknown): value is PromiseLike<unknown> {
  return !!value && (typeof value === "object" || typeof value === "function") && typeof (value as { then?: unknown }).then === "function";
}

/** A marker so a prototype or instance is patched once, across CJS and ESM copies of this SDK. */
export const PATCHED = Symbol.for("caudals.patched");

export function isPatched(target: object, key: string): boolean {
  const marks = (target as Record<symbol, unknown>)[PATCHED] as Set<string> | undefined;
  return !!marks && Object.prototype.hasOwnProperty.call(target, PATCHED) && marks.has(key);
}

export function markPatched(target: object, key: string): void {
  let marks: Set<string> | undefined;
  if (Object.prototype.hasOwnProperty.call(target, PATCHED)) marks = (target as Record<symbol, unknown>)[PATCHED] as Set<string>;
  if (!marks) {
    marks = new Set();
    Object.defineProperty(target, PATCHED, { value: marks, enumerable: false, configurable: true });
  }
  marks.add(key);
}

/** Replaces `target[key]` with `wrap(original)`, once. Returns false when there is nothing to patch. */
export function patchMethod(
  target: object,
  key: string,
  wrap: (original: (...args: unknown[]) => unknown) => (...args: unknown[]) => unknown,
): boolean {
  const original = (target as Record<string, unknown>)[key];
  if (typeof original !== "function") return false;
  if (isPatched(target, key)) return true;
  const wrapped = wrap(original as (...args: unknown[]) => unknown);
  Object.defineProperty(wrapped, "name", { value: (original as { name?: string }).name ?? key, configurable: true });
  (wrapped as unknown as Record<symbol, unknown>)[Symbol.for("caudals.original")] = original;
  (target as Record<string, unknown>)[key] = wrapped;
  markPatched(target, key);
  return true;
}
