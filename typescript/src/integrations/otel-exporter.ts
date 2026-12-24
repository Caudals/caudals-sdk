import { getConfig } from "../state.js";
import { gzipBuffer, nodeTransport, sendWithRetry, type RetryOptions, type Transport } from "../http.js";
import { safeLog } from "../logger.js";
import { userAgent } from "../version.js";

type AnyRecord = Record<string, unknown>;

/** The parts of an OpenTelemetry `ReadableSpan` (SDK 1.x and 2.x) the exporter reads. */
export interface ReadableSpanLike {
  name: string;
  kind?: number;
  spanContext(): { traceId: string; spanId: string; traceState?: unknown; traceFlags?: number };
  parentSpanId?: string;
  parentSpanContext?: { spanId?: string } | undefined;
  startTime: [number, number] | number;
  endTime: [number, number] | number;
  status?: { code: number; message?: string };
  attributes?: AnyRecord;
  events?: Array<{ name: string; time: [number, number] | number; attributes?: AnyRecord }>;
  links?: Array<{ context: { traceId: string; spanId: string }; attributes?: AnyRecord }>;
  resource?: { attributes?: AnyRecord };
  instrumentationLibrary?: { name: string; version?: string };
  instrumentationScope?: { name: string; version?: string };
}

export interface ExportResultLike {
  code: 0 | 1;
  error?: Error;
}

export interface CaudalsSpanExporterOptions {
  apiKey?: string;
  baseUrl?: string;
  /** Sets the resource attribute `caudals.agent`. Defaults to the agent given to `init()` or `CAUDALS_AGENT`. */
  agent?: string;
  /** Sets `deployment.environment.name`. Defaults to the environment given to `init()`. */
  environment?: string;
  timeoutMs?: number;
  /** For tests. */
  transport?: Transport;
  retry?: RetryOptions;
}

function hrToNanos(time: [number, number] | number | undefined): string {
  if (time === undefined) return "0";
  if (Array.isArray(time)) return (BigInt(time[0]) * BigInt(1_000_000_000) + BigInt(time[1])).toString();
  // Milliseconds since the epoch.
  return (BigInt(Math.round(time * 1000)) * BigInt(1000)).toString();
}

/** An OTLP `AnyValue`. */
export function anyValue(value: unknown): AnyRecord {
  if (typeof value === "string") return { stringValue: value };
  if (typeof value === "boolean") return { boolValue: value };
  if (typeof value === "number") return Number.isInteger(value) ? { intValue: String(value) } : { doubleValue: value };
  if (typeof value === "bigint") return { intValue: value.toString() };
  if (Array.isArray(value)) return { arrayValue: { values: value.map(anyValue) } };
  if (value instanceof Uint8Array) return { bytesValue: Buffer.from(value).toString("base64") };
  if (value && typeof value === "object") {
    return { kvlistValue: { values: Object.entries(value).map(([key, v]) => ({ key, value: anyValue(v) })) } };
  }
  return { stringValue: value === undefined || value === null ? "" : String(value) };
}

function keyValues(attributes: AnyRecord | undefined): AnyRecord[] {
  return Object.entries(attributes ?? {})
    .filter(([, v]) => v !== undefined && v !== null)
    .map(([key, v]) => ({ key, value: anyValue(v) }));
}

/**
 * An OpenTelemetry `SpanExporter` that posts OTLP/HTTP JSON to Caudals
 * (`/otlp/v1/traces`), with no OpenTelemetry dependency of its own. Use it
 * with any OpenTelemetry tracer provider, Mastra's OpenTelemetry bridge, or
 * other instrumentations that read the GenAI, OpenInference or OpenLLMetry
 * conventions:
 *
 *   new BatchSpanProcessor(new CaudalsSpanExporter({ agent: "patient-agent" }))
 */
export class CaudalsSpanExporter {
  private readonly options: CaudalsSpanExporterOptions;
  private pending = new Set<Promise<void>>();
  private stopped = false;

  constructor(options: CaudalsSpanExporterOptions = {}) {
    this.options = options;
  }

  export(spans: ReadableSpanLike[], resultCallback: (result: ExportResultLike) => void): void {
    if (this.stopped) {
      resultCallback({ code: 1, error: new Error("CaudalsSpanExporter is shut down") });
      return;
    }
    const task = this.send(spans).then(
      (result) => resultCallback(result),
      (err: unknown) => resultCallback({ code: 1, error: err instanceof Error ? err : new Error(String(err)) }),
    );
    this.pending.add(task);
    void task.finally(() => this.pending.delete(task));
  }

  async forceFlush(): Promise<void> {
    await Promise.all([...this.pending]);
  }

  async shutdown(): Promise<void> {
    await this.forceFlush();
    this.stopped = true;
  }

  /** The OTLP/HTTP JSON body for a batch of spans. */
  toOtlp(spans: ReadableSpanLike[]): AnyRecord {
    const config = getConfig();
    const agent = this.options.agent ?? config.agent;
    const environment = this.options.environment ?? config.environment;
    const byResource = new Map<string, { resource: AnyRecord; scopes: Map<string, { scope: AnyRecord; spans: AnyRecord[] }> }>();
    for (const span of spans) {
      const resourceAttributes: AnyRecord = { ...(span.resource?.attributes ?? {}) };
      if (agent && resourceAttributes["caudals.agent"] === undefined) resourceAttributes["caudals.agent"] = agent;
      if (environment && resourceAttributes["deployment.environment.name"] === undefined) {
        resourceAttributes["deployment.environment.name"] = environment;
      }
      const resourceKey = JSON.stringify(resourceAttributes);
      let resource = byResource.get(resourceKey);
      if (!resource) {
        resource = { resource: { attributes: keyValues(resourceAttributes) }, scopes: new Map() };
        byResource.set(resourceKey, resource);
      }
      const scopeInfo = span.instrumentationScope ?? span.instrumentationLibrary ?? { name: "unknown" };
      const scopeKey = `${scopeInfo.name}@${scopeInfo.version ?? ""}`;
      let scope = resource.scopes.get(scopeKey);
      if (!scope) {
        scope = { scope: { name: scopeInfo.name, ...(scopeInfo.version ? { version: scopeInfo.version } : {}) }, spans: [] };
        resource.scopes.set(scopeKey, scope);
      }
      const ctx = span.spanContext();
      const parent = span.parentSpanContext?.spanId ?? span.parentSpanId;
      scope.spans.push({
        traceId: ctx.traceId,
        spanId: ctx.spanId,
        ...(parent ? { parentSpanId: parent } : {}),
        name: span.name,
        kind: (typeof span.kind === "number" ? span.kind : 0) + 1,
        startTimeUnixNano: hrToNanos(span.startTime),
        endTimeUnixNano: hrToNanos(span.endTime),
        attributes: keyValues(span.attributes),
        events: (span.events ?? []).map((e) => ({ name: e.name, timeUnixNano: hrToNanos(e.time), attributes: keyValues(e.attributes) })),
        links: (span.links ?? []).map((l) => ({ traceId: l.context.traceId, spanId: l.context.spanId, attributes: keyValues(l.attributes) })),
        status: { code: span.status?.code ?? 0, ...(span.status?.message ? { message: span.status.message } : {}) },
      });
    }
    return {
      resourceSpans: [...byResource.values()].map((r) => ({
        resource: r.resource,
        scopeSpans: [...r.scopes.values()].map((s) => ({ scope: s.scope, spans: s.spans })),
      })),
    };
  }

  private async send(spans: ReadableSpanLike[]): Promise<ExportResultLike> {
    const config = getConfig();
    const apiKey = this.options.apiKey ?? config.apiKey;
    const baseUrl = (this.options.baseUrl ?? config.baseUrl).replace(/\/+$/, "");
    if (!config.enabled || !apiKey || spans.length === 0) return { code: 0 };
    for (let i = 0; i < spans.length; i += 1000) {
      const raw = Buffer.from(JSON.stringify(this.toOtlp(spans.slice(i, i + 1000))), "utf8");
      const headers: Record<string, string> = {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
        "User-Agent": userAgent(),
      };
      let body: Buffer = raw;
      if (raw.length > 16 * 1024) {
        body = await gzipBuffer(raw);
        headers["Content-Encoding"] = "gzip";
      }
      try {
        const response = await sendWithRetry(
          this.options.transport ?? nodeTransport,
          { method: "POST", url: `${baseUrl}/otlp/v1/traces`, headers, body, timeoutMs: this.options.timeoutMs ?? 10_000 },
          this.options.retry,
        );
        if (response.status < 200 || response.status >= 300) {
          safeLog("warn", `OTLP export answered ${response.status}; dropped ${Math.min(1000, spans.length - i)} spans`);
          return { code: 1, error: new Error(`OTLP export failed with ${response.status}`) };
        }
      } catch (err) {
        safeLog("warn", "OTLP export failed", err);
        return { code: 1, error: err instanceof Error ? err : new Error(String(err)) };
      }
    }
    return { code: 0 };
  }
}
