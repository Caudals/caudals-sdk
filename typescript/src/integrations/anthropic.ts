import { safeLog } from "../logger.js";
import { beginModelCall, isPatched, num, patchMethod, pickParameters, usageOf, type ModelCall, type ModelCallEnd } from "./llm.js";
import { observeApiResult, shouldTrace } from "./openai.js";
import { observeStream } from "./streams.js";

type AnyRecord = Record<string, unknown>;

const PARAMETERS = ["max_tokens", "temperature", "top_p", "top_k", "stop_sequences", "tool_choice", "thinking", "service_tier"] as const;

function isRecord(value: unknown): value is AnyRecord {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function providerOf(resource: unknown): string {
  const client = isRecord(resource) && isRecord(resource._client) ? resource._client : undefined;
  const base = client && typeof client.baseURL === "string" ? client.baseURL : "";
  if (/bedrock/.test(base)) return "bedrock";
  if (/aiplatform\.googleapis\.com/.test(base)) return "vertex";
  return "anthropic";
}

/**
 * Anthropic's `input_tokens` leaves out cached tokens. Caudals counts
 * `cached_input_tokens` as part of `input_tokens`, as OpenAI does, so the
 * cache reads and writes are added back.
 */
export function anthropicUsage(usage: unknown) {
  if (!isRecord(usage)) return undefined;
  const input = num(usage.input_tokens);
  const cacheRead = num(usage.cache_read_input_tokens) ?? 0;
  const cacheWrite = num(usage.cache_creation_input_tokens) ?? 0;
  return usageOf({
    input_tokens: input === undefined ? undefined : input + cacheRead + cacheWrite,
    output_tokens: num(usage.output_tokens),
    cached_input_tokens: cacheRead || undefined,
  });
}

function messageInput(body: AnyRecord): unknown {
  const messages: unknown[] = [];
  if (body.system !== undefined && body.system !== null) messages.push({ role: "system", content: body.system });
  if (Array.isArray(body.messages)) messages.push(...body.messages);
  return messages;
}

/** `{ role, content }`: the text when every block is text, else the blocks. */
export function anthropicOutput(content: unknown): unknown {
  const blocks = Array.isArray(content) ? content : [];
  const allText = blocks.every((b) => isRecord(b) && b.type === "text");
  return {
    role: "assistant",
    content: allText ? blocks.map((b) => (b as AnyRecord).text as string).join("") : blocks,
  };
}

function messageEnd(value: AnyRecord, body: AnyRecord, provider: string): ModelCallEnd {
  return {
    output: anthropicOutput(value.content),
    usage: anthropicUsage(value.usage),
    model: { provider, name: (value.model as string) || (body.model as string) },
    attributes: value.stop_reason ? { stop_reason: value.stop_reason } : undefined,
  };
}

function streamCollector(body: AnyRecord, provider: string) {
  let model: string | undefined;
  let usage: AnyRecord = {};
  let stopReason: unknown;
  const blocks: AnyRecord[] = [];
  const partialJson = new Map<number, string>();
  return {
    onChunk(event: unknown) {
      if (!isRecord(event)) return;
      switch (event.type) {
        case "message_start":
          if (isRecord(event.message)) {
            if (typeof event.message.model === "string") model = event.message.model;
            if (isRecord(event.message.usage)) usage = { ...usage, ...event.message.usage };
          }
          break;
        case "content_block_start":
          if (typeof event.index === "number" && isRecord(event.content_block)) blocks[event.index] = { ...event.content_block };
          break;
        case "content_block_delta": {
          const index = typeof event.index === "number" ? event.index : 0;
          const delta = isRecord(event.delta) ? event.delta : {};
          const block = blocks[index] ?? (blocks[index] = { type: "text", text: "" });
          if (delta.type === "text_delta" && typeof delta.text === "string") block.text = `${(block.text as string) ?? ""}${delta.text}`;
          else if (delta.type === "input_json_delta" && typeof delta.partial_json === "string") {
            partialJson.set(index, (partialJson.get(index) ?? "") + delta.partial_json);
          } else if (delta.type === "thinking_delta" && typeof delta.thinking === "string") {
            block.thinking = `${(block.thinking as string) ?? ""}${delta.thinking}`;
          }
          break;
        }
        case "message_delta":
          if (isRecord(event.usage)) {
            for (const [k, v] of Object.entries(event.usage)) if (v !== null && v !== undefined) usage[k] = v;
          }
          if (isRecord(event.delta) && event.delta.stop_reason) stopReason = event.delta.stop_reason;
          break;
        default:
          break;
      }
    },
    result(): ModelCallEnd {
      for (const [index, json] of partialJson) {
        const block = blocks[index];
        if (!block) continue;
        try {
          block.input = JSON.parse(json);
        } catch {
          block.input = json;
        }
      }
      return {
        output: anthropicOutput(blocks.filter(Boolean)),
        usage: anthropicUsage(usage),
        model: { provider, name: model || (body.model as string) },
        attributes: { stream: true, ...(stopReason ? { stop_reason: stopReason } : {}) },
      };
    },
  };
}

function wrapCreate(original: (...args: unknown[]) => unknown) {
  return function patchedCreate(this: unknown, ...args: unknown[]): unknown {
    if (!shouldTrace()) return original.apply(this, args);
    const body = isRecord(args[0]) ? args[0] : {};
    let call: ModelCall | undefined;
    const provider = providerOf(this);
    try {
      const model = typeof body.model === "string" ? body.model : undefined;
      call = beginModelCall({
        kind: "llm",
        name: `chat ${model ?? ""}`.trim(),
        integration: "anthropic",
        provider,
        model,
        parameters: pickParameters(body, PARAMETERS),
        input: messageInput(body),
        attributes:
          Array.isArray(body.tools) && body.tools.length > 0
            ? { tools: body.tools.map((t) => (isRecord(t) ? t.name ?? t.type : undefined)).filter(Boolean) }
            : undefined,
      });
    } catch (err) {
      safeLog("debug", "could not open an Anthropic span", err);
    }
    if (!call) return original.apply(this, args);
    const active = call;
    let result: unknown;
    try {
      result = active.run(() => original.apply(this, args));
    } catch (err) {
      active.fail(err);
      throw err;
    }
    try {
      observeApiResult(
        result,
        (value) => {
          if (body.stream === true && value && typeof value === "object") {
            const collector = streamCollector(body, provider);
            const observed = observeStream(value, {
              onChunk: (chunk) => collector.onChunk(chunk),
              onEnd: () => active.finish(collector.result()),
              onError: (err) => active.fail(err),
            });
            if (!observed) active.finish({});
            return;
          }
          if (isRecord(value)) active.finish(messageEnd(value, body, provider));
          else active.finish({});
        },
        (err) => active.fail(err),
      );
    } catch (err) {
      safeLog("debug", "could not watch an Anthropic call", err);
    }
    return result;
  };
}

function anthropicClass(mod: unknown): unknown {
  const m = mod as AnyRecord | undefined;
  if (!m) return undefined;
  if (typeof m.Anthropic === "function") return m.Anthropic;
  if (typeof m.default === "function") return m.default;
  if (isRecord(m.default) && typeof m.default.Anthropic === "function") return m.default.Anthropic;
  return typeof mod === "function" ? mod : undefined;
}

function messageResources(client: AnyRecord): object[] {
  const out: object[] = [];
  if (isRecord(client.messages)) out.push(client.messages);
  if (isRecord(client.beta) && isRecord(client.beta.messages)) out.push(client.beta.messages);
  return out;
}

/**
 * Patches `@anthropic-ai/sdk` so every client traces `messages.create`,
 * including streams and `messages.stream()`, which goes through `create`.
 */
export function instrumentAnthropic(mod: unknown): boolean {
  try {
    const Anthropic = anthropicClass(mod) as (new (options: AnyRecord) => AnyRecord) | undefined;
    if (!Anthropic) return false;
    const probe = new Anthropic({ apiKey: "caudals-instrumentation-probe", baseURL: "http://127.0.0.1:9", maxRetries: 0 });
    let patched = false;
    for (const resource of messageResources(probe)) {
      patched = patchMethod(Object.getPrototypeOf(resource) as object, "create", wrapCreate) || patched;
    }
    return patched;
  } catch (err) {
    safeLog("debug", "could not instrument @anthropic-ai/sdk", err);
    return false;
  }
}

/** Traces one Anthropic client without patching the package. Returns the same client. */
export function wrapAnthropic<T>(client: T): T {
  try {
    for (const resource of messageResources(client as unknown as AnyRecord)) {
      const proto = Object.getPrototypeOf(resource) as object;
      if (proto && isPatched(proto, "create")) continue;
      patchMethod(resource, "create", wrapCreate);
    }
  } catch (err) {
    safeLog("debug", "could not wrap the Anthropic client", err);
  }
  return client;
}
