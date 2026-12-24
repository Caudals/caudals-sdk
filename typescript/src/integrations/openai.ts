import { currentParent } from "../context.js";
import { safeLog } from "../logger.js";
import { canSend } from "../state.js";
import { beginModelCall, isPatched, isPromiseLike, num, patchMethod, pickParameters, usageOf, type ModelCall, type ModelCallEnd } from "./llm.js";
import { observeStream } from "./streams.js";

type Kind = "chat" | "responses" | "embeddings";
type AnyRecord = Record<string, unknown>;

const CHAT_PARAMETERS = [
  "temperature",
  "top_p",
  "max_tokens",
  "max_completion_tokens",
  "frequency_penalty",
  "presence_penalty",
  "seed",
  "n",
  "stop",
  "reasoning_effort",
  "verbosity",
  "response_format",
  "tool_choice",
  "parallel_tool_calls",
  "service_tier",
  "logprobs",
  "top_logprobs",
] as const;

const RESPONSES_PARAMETERS = [
  "temperature",
  "top_p",
  "max_output_tokens",
  "reasoning",
  "text",
  "tool_choice",
  "parallel_tool_calls",
  "service_tier",
  "truncation",
  "previous_response_id",
] as const;

const EMBEDDING_PARAMETERS = ["dimensions", "encoding_format"] as const;

const HOST_PROVIDERS: Array<[RegExp, string]> = [
  [/(^|\.)openai\.azure\.com$/, "azure"],
  [/(^|\.)azure-api\.net$/, "azure"],
  [/(^|\.)openai\.com$/, "openai"],
  [/(^|\.)openrouter\.ai$/, "openrouter"],
  [/(^|\.)groq\.com$/, "groq"],
  [/(^|\.)together\.(xyz|ai)$/, "together"],
  [/(^|\.)deepseek\.com$/, "deepseek"],
  [/(^|\.)mistral\.ai$/, "mistral"],
  [/(^|\.)googleapis\.com$/, "google"],
  [/(^|\.)x\.ai$/, "xai"],
  [/(^|\.)fireworks\.ai$/, "fireworks"],
  [/(^|\.)perplexity\.ai$/, "perplexity"],
  [/(^|\.)cerebras\.ai$/, "cerebras"],
  [/(^|\.)anthropic\.com$/, "anthropic"],
];

/** The provider behind an OpenAI-compatible base URL. */
export function providerFromBaseUrl(baseUrl: unknown): string {
  if (typeof baseUrl !== "string") return "openai";
  try {
    const url = new URL(baseUrl);
    for (const [pattern, provider] of HOST_PROVIDERS) if (pattern.test(url.hostname)) return provider;
    if (url.port === "11434") return "ollama";
    if (url.hostname === "localhost" || url.hostname === "127.0.0.1") return "openai-compatible";
  } catch {
    // Not a URL.
  }
  return "openai";
}

function isRecord(value: unknown): value is AnyRecord {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function clientOf(resource: unknown): AnyRecord | undefined {
  const client = isRecord(resource) ? resource._client : undefined;
  return isRecord(client) ? client : undefined;
}

// ---------------------------------------------------------------------------
// Request and response mapping
// ---------------------------------------------------------------------------

function responsesInput(body: AnyRecord): unknown {
  const messages: unknown[] = [];
  if (body.instructions) messages.push({ role: "system", content: body.instructions });
  if (typeof body.input === "string") messages.push({ role: "user", content: body.input });
  else if (Array.isArray(body.input)) messages.push(...body.input);
  else if (body.input !== undefined) messages.push(body.input);
  return messages;
}

function chatMessage(message: unknown): unknown {
  if (!isRecord(message)) return message;
  const out: AnyRecord = { role: message.role ?? "assistant", content: message.content ?? null };
  if (message.refusal) out.refusal = message.refusal;
  if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) out.tool_calls = message.tool_calls;
  return out;
}

export function chatUsage(usage: unknown) {
  if (!isRecord(usage)) return undefined;
  const prompt = isRecord(usage.prompt_tokens_details) ? usage.prompt_tokens_details : {};
  const completion = isRecord(usage.completion_tokens_details) ? usage.completion_tokens_details : {};
  return usageOf({
    input_tokens: num(usage.prompt_tokens),
    output_tokens: num(usage.completion_tokens),
    cached_input_tokens: num(prompt.cached_tokens),
    reasoning_tokens: num(completion.reasoning_tokens),
  });
}

export function responsesUsage(usage: unknown) {
  if (!isRecord(usage)) return undefined;
  const input = isRecord(usage.input_tokens_details) ? usage.input_tokens_details : {};
  const output = isRecord(usage.output_tokens_details) ? usage.output_tokens_details : {};
  return usageOf({
    input_tokens: num(usage.input_tokens),
    output_tokens: num(usage.output_tokens),
    cached_input_tokens: num(input.cached_tokens),
    reasoning_tokens: num(output.reasoning_tokens),
  });
}

/** An assistant message out of a Responses API result's `output` items. */
export function responsesOutput(response: AnyRecord): unknown {
  const items = Array.isArray(response.output) ? response.output : [];
  const texts: string[] = [];
  const toolCalls: unknown[] = [];
  for (const item of items) {
    if (!isRecord(item)) continue;
    if (item.type === "message" && Array.isArray(item.content)) {
      for (const part of item.content) {
        if (isRecord(part) && typeof part.text === "string") texts.push(part.text);
        else if (isRecord(part) && typeof part.refusal === "string") texts.push(part.refusal);
      }
    } else if (item.type === "function_call") {
      toolCalls.push({ id: item.call_id, type: "function", function: { name: item.name, arguments: item.arguments } });
    } else if (typeof item.type === "string" && item.type.endsWith("_call")) {
      toolCalls.push({ id: item.id, type: item.type });
    }
  }
  if (texts.length === 0 && typeof response.output_text === "string") texts.push(response.output_text);
  const message: AnyRecord = { role: "assistant", content: texts.length > 0 ? texts.join("") : null };
  if (toolCalls.length > 0) message.tool_calls = toolCalls;
  return message;
}

function chatEnd(value: AnyRecord, body: AnyRecord, provider: string): ModelCallEnd {
  const choices = Array.isArray(value.choices) ? value.choices : [];
  const messages = choices.map((c) => chatMessage(isRecord(c) ? c.message : undefined));
  const finish = choices.map((c) => (isRecord(c) ? c.finish_reason : undefined)).filter(Boolean);
  return {
    output: messages.length === 1 ? messages[0] : messages,
    usage: chatUsage(value.usage),
    model: { provider, name: (value.model as string) || (body.model as string) },
    attributes: finish.length > 0 ? { finish_reason: finish.length === 1 ? finish[0] : finish } : undefined,
  };
}

function responsesEnd(value: AnyRecord, body: AnyRecord, provider: string): ModelCallEnd {
  return {
    output: responsesOutput(value),
    usage: responsesUsage(value.usage),
    model: { provider, name: (value.model as string) || (body.model as string) },
    attributes: value.status && value.status !== "completed" ? { status: value.status } : undefined,
  };
}

function embeddingsEnd(value: AnyRecord, body: AnyRecord, provider: string): ModelCallEnd {
  const data = Array.isArray(value.data) ? value.data : [];
  const first = isRecord(data[0]) ? data[0].embedding : undefined;
  const usage = isRecord(value.usage) ? usageOf({ input_tokens: num(value.usage.prompt_tokens) }) : undefined;
  return {
    output: { embeddings: data.length, dimensions: Array.isArray(first) ? first.length : undefined },
    usage,
    model: { provider, name: (value.model as string) || (body.model as string) },
  };
}

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------

function chatStreamCollector(body: AnyRecord, provider: string) {
  const choices = new Map<number, { content: string; role?: string; toolCalls: Map<number, AnyRecord>; finish?: unknown }>();
  let model: string | undefined;
  let usage: ReturnType<typeof chatUsage>;
  return {
    onChunk(chunk: unknown) {
      if (!isRecord(chunk)) return;
      if (typeof chunk.model === "string") model = chunk.model;
      if (chunk.usage) usage = chatUsage(chunk.usage);
      for (const c of Array.isArray(chunk.choices) ? chunk.choices : []) {
        if (!isRecord(c)) continue;
        const index = typeof c.index === "number" ? c.index : 0;
        let state = choices.get(index);
        if (!state) {
          state = { content: "", toolCalls: new Map() };
          choices.set(index, state);
        }
        const delta = isRecord(c.delta) ? c.delta : {};
        if (typeof delta.role === "string") state.role = delta.role;
        if (typeof delta.content === "string") state.content += delta.content;
        for (const tc of Array.isArray(delta.tool_calls) ? delta.tool_calls : []) {
          if (!isRecord(tc)) continue;
          const i = typeof tc.index === "number" ? tc.index : 0;
          const call = state.toolCalls.get(i) ?? { id: undefined, type: "function", function: { name: "", arguments: "" } };
          if (tc.id) call.id = tc.id;
          const fn = isRecord(tc.function) ? tc.function : {};
          const target = call.function as AnyRecord;
          if (typeof fn.name === "string") target.name = `${target.name as string}${fn.name}`;
          if (typeof fn.arguments === "string") target.arguments = `${target.arguments as string}${fn.arguments}`;
          state.toolCalls.set(i, call);
        }
        if (c.finish_reason) state.finish = c.finish_reason;
      }
    },
    result(): ModelCallEnd {
      const messages = [...choices.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([, s]) => {
          const m: AnyRecord = { role: s.role ?? "assistant", content: s.content || null };
          if (s.toolCalls.size > 0) m.tool_calls = [...s.toolCalls.entries()].sort((a, b) => a[0] - b[0]).map(([, c]) => c);
          return m;
        });
      const finish = [...choices.values()].map((s) => s.finish).filter(Boolean);
      return {
        output: messages.length === 1 ? messages[0] : messages,
        usage,
        model: { provider, name: model || (body.model as string) },
        attributes: { stream: true, ...(finish.length > 0 ? { finish_reason: finish.length === 1 ? finish[0] : finish } : {}) },
      };
    },
  };
}

function responsesStreamCollector(body: AnyRecord, provider: string) {
  let final: AnyRecord | undefined;
  let text = "";
  return {
    onChunk(event: unknown) {
      if (!isRecord(event)) return;
      if (event.type === "response.output_text.delta" && typeof event.delta === "string") text += event.delta;
      if (
        (event.type === "response.completed" || event.type === "response.incomplete" || event.type === "response.failed") &&
        isRecord(event.response)
      ) {
        final = event.response;
      }
    },
    result(): ModelCallEnd {
      if (final) {
        const end = responsesEnd(final, body, provider);
        return { ...end, attributes: { ...(end.attributes ?? {}), stream: true } };
      }
      return { output: { role: "assistant", content: text || null }, model: { provider, name: body.model as string }, attributes: { stream: true } };
    },
  };
}

// ---------------------------------------------------------------------------
// Patching
// ---------------------------------------------------------------------------

function startCall(kind: Kind, body: AnyRecord, resource: unknown): ModelCall {
  const provider = providerFromBaseUrl(clientOf(resource)?.baseURL);
  const model = typeof body.model === "string" ? body.model : undefined;
  if (kind === "embeddings") {
    return beginModelCall({
      kind: "embedding",
      name: `embeddings ${model ?? ""}`.trim(),
      integration: "openai",
      provider,
      model,
      parameters: pickParameters(body, EMBEDDING_PARAMETERS),
      input: body.input,
    });
  }
  return beginModelCall({
    kind: "llm",
    name: `${kind === "chat" ? "chat" : "responses"} ${model ?? ""}`.trim(),
    integration: "openai",
    provider,
    model,
    parameters: pickParameters(body, kind === "chat" ? CHAT_PARAMETERS : RESPONSES_PARAMETERS),
    input: kind === "chat" ? body.messages : responsesInput(body),
    attributes: Array.isArray(body.tools) && body.tools.length > 0 ? { tools: toolNames(body.tools) } : undefined,
  });
}

function toolNames(tools: unknown[]): string[] {
  return tools
    .map((t) => {
      if (!isRecord(t)) return undefined;
      if (isRecord(t.function) && typeof t.function.name === "string") return t.function.name;
      if (typeof t.name === "string") return t.name;
      return typeof t.type === "string" ? t.type : undefined;
    })
    .filter((n): n is string => !!n);
}

function handleValue(kind: Kind, value: unknown, body: AnyRecord, provider: string, call: ModelCall): unknown {
  if (body.stream === true && value && typeof value === "object" && (Symbol.asyncIterator in (value as object) || "iterator" in (value as object))) {
    const collector = kind === "responses" ? responsesStreamCollector(body, provider) : chatStreamCollector(body, provider);
    observeStream(value, {
      onChunk: (chunk) => collector.onChunk(chunk),
      onEnd: () => call.finish(collector.result()),
      onError: (err) => call.fail(err),
    });
    return value;
  }
  if (!isRecord(value)) {
    call.finish({});
    return value;
  }
  const end = kind === "chat" ? chatEnd(value, body, provider) : kind === "responses" ? responsesEnd(value, body, provider) : embeddingsEnd(value, body, provider);
  call.finish(end);
  return value;
}

/**
 * Watches an SDK call's result without changing it. For the Stainless
 * `APIPromise` this wraps its `parseResponse`, so nothing is read before the
 * application asks for it and `.asResponse()` keeps working.
 */
export function observeApiResult(result: unknown, onValue: (value: unknown) => void, onError: (err: unknown) => void): void {
  const p = result as AnyRecord;
  if (p && typeof p.parseResponse === "function" && isPromiseLike(p.responsePromise)) {
    const originalParse = p.parseResponse as (...a: unknown[]) => unknown;
    p.parseResponse = async function (this: unknown, ...a: unknown[]) {
      let value: unknown;
      try {
        value = await originalParse.apply(this, a);
      } catch (err) {
        onError(err);
        throw err;
      }
      try {
        onValue(value);
      } catch (err) {
        safeLog("debug", "could not read a model response", err);
      }
      return value;
    };
    (p.responsePromise as Promise<unknown>).then(undefined, (err: unknown) => onError(err));
    return;
  }
  if (isPromiseLike(result)) {
    result.then(
      (value) => {
        try {
          onValue(value);
        } catch (err) {
          safeLog("debug", "could not read a model response", err);
        }
      },
      (err: unknown) => onError(err),
    );
    return;
  }
  onValue(result);
}

/** Tracing costs nothing when the SDK cannot send and no trace is open. */
export function shouldTrace(): boolean {
  return canSend() || currentParent() !== undefined;
}

function wrapCreate(kind: Kind) {
  return (original: (...args: unknown[]) => unknown) =>
    function patchedCreate(this: unknown, ...args: unknown[]): unknown {
      if (!shouldTrace()) return original.apply(this, args);
      const body = isRecord(args[0]) ? args[0] : {};
      let call: ModelCall | undefined;
      let provider = "openai";
      try {
        provider = providerFromBaseUrl(clientOf(this)?.baseURL);
        call = startCall(kind, body, this);
      } catch (err) {
        safeLog("debug", "could not open an OpenAI span", err);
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
          (value) => handleValue(kind, value, body, provider, active),
          (err) => active.fail(err),
        );
      } catch (err) {
        safeLog("debug", "could not watch an OpenAI call", err);
      }
      return result;
    };
}

function openAIClass(mod: unknown): unknown {
  const m = mod as AnyRecord | undefined;
  if (!m) return undefined;
  if (typeof m.OpenAI === "function") return m.OpenAI;
  if (typeof m.default === "function") return m.default;
  if (isRecord(m.default) && typeof m.default.OpenAI === "function") return m.default.OpenAI;
  return typeof mod === "function" ? mod : undefined;
}

function resourcePrototypes(client: AnyRecord): Array<[object, Kind]> {
  const out: Array<[object, Kind]> = [];
  const chat = isRecord(client.chat) ? client.chat.completions : undefined;
  if (chat && typeof chat === "object") out.push([Object.getPrototypeOf(chat) as object, "chat"]);
  if (client.responses && typeof client.responses === "object") out.push([Object.getPrototypeOf(client.responses) as object, "responses"]);
  if (client.embeddings && typeof client.embeddings === "object") out.push([Object.getPrototypeOf(client.embeddings) as object, "embeddings"]);
  return out;
}

/**
 * Patches the `openai` package's resource prototypes so every client traces
 * chat completions, responses and embeddings. Pass the module object, as
 * imported or required. Returns true when something was patched.
 */
export function instrumentOpenAI(mod: unknown): boolean {
  try {
    const OpenAI = openAIClass(mod) as (new (options: AnyRecord) => AnyRecord) | undefined;
    if (!OpenAI) return false;
    let targets: Array<[object, Kind]> = [];
    try {
      const probe = new OpenAI({ apiKey: "caudals-instrumentation-probe", baseURL: "http://127.0.0.1:9/v1", maxRetries: 0 });
      targets = resourcePrototypes(probe);
    } catch {
      const C = OpenAI as unknown as AnyRecord;
      const chat = isRecord(C.Chat) || typeof C.Chat === "function" ? (C.Chat as AnyRecord).Completions : undefined;
      if (typeof chat === "function") targets.push([chat.prototype as object, "chat"]);
      if (typeof C.Responses === "function") targets.push([(C.Responses as { prototype: object }).prototype, "responses"]);
      if (typeof C.Embeddings === "function") targets.push([(C.Embeddings as { prototype: object }).prototype, "embeddings"]);
    }
    let patched = false;
    for (const [proto, kind] of targets) patched = patchMethod(proto, "create", wrapCreate(kind)) || patched;
    return patched;
  } catch (err) {
    safeLog("debug", "could not instrument openai", err);
    return false;
  }
}

/** Traces one OpenAI client (chat completions, responses, embeddings) without patching the package. Returns the same client. */
export function wrapOpenAI<T>(client: T): T {
  try {
    const c = client as unknown as AnyRecord;
    const resources: Array<[unknown, Kind]> = [
      [isRecord(c.chat) ? c.chat.completions : undefined, "chat"],
      [c.responses, "responses"],
      [c.embeddings, "embeddings"],
    ];
    for (const [resource, kind] of resources) {
      if (!resource || typeof resource !== "object") continue;
      const proto = Object.getPrototypeOf(resource) as object;
      if (proto && isPatched(proto, "create")) continue;
      patchMethod(resource, "create", wrapCreate(kind));
    }
  } catch (err) {
    safeLog("debug", "could not wrap the OpenAI client", err);
  }
  return client;
}
