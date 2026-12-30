/** Reads what the function given to `evaluate` returned: its text or messages, the tools it called, the passages it found and what it cost. */
import type { ToolCall } from "./client.js";
import { Collector, readEvents } from "./collect.js";
import type { Usage } from "./context.js";
import { normalizeOutput, type AgentOutput } from "./evaluate.js";
import { isAiResult, isHttpResponse, isIterable, isIterator, isLive, isNodeReadable, isStream, type Loose } from "./kinds.js";
import { contentText, errorToJson, toJsonValue } from "./serialize.js";
import { aiSdkUsage, isRecord, num, usageOf } from "./usage.js";

export interface Answer {
  output: AgentOutput;
  /** What the function says it used. */
  usage?: Usage;
  /** What a library reports. It counts only when the trace saw no model call. */
  reportedUsage?: Usage;
  latencyMs?: number;
}

/** The function returned something of the wrong shape. */
export class AnswerError extends TypeError {}

const ANSWER_FIELDS = new Set(["text", "messages", "toolCalls", "tool_calls", "toolResults", "context", "usage", "latencyMs", "latency_ms"]);

/** Throws an AnswerError that says which field is wrong. */
export async function readAnswer(raw: unknown): Promise<Answer> {
  const value = isLive(raw) ? await readLive(raw) : raw;
  if (!isRecord(value)) {
    const output = normalizeOutput(value);
    return { output: withCalls(output, Array.isArray(value) ? callsInMessages(value) : undefined) };
  }
  const plain = [Object.prototype, null].includes(Object.getPrototypeOf(value) as object | null);
  const calls = value.toolCalls ?? value.tool_calls;
  // `{ text, ... }` is an answer written for us, where a mistake has to be heard. Anything else may use these names for something of its own.
  const ours = plain && !Array.isArray(value.choices) && (typeof value.text === "string" || Object.keys(value).every((k) => ANSWER_FIELDS.has(k)));
  if (!ours) return readForeign(value, calls);

  const latency = value.latencyMs ?? value.latency_ms;
  if (value.text != null && typeof value.text !== "string" && [calls, value.context, value.usage, latency].some((v) => v != null)) throw new AnswerError(`text is a text, not ${said(value.text)}`);
  const answer: Answer = { output: normalizeOutput(calls !== undefined && value.text == null && !value.messages ? { text: "" } : value) };
  if (calls !== undefined && calls !== null) answer.output.toolCalls = withResults(readCalls(calls), value.toolResults);
  else answer.output = withCalls(answer.output, Array.isArray(value.messages) ? callsInMessages(value.messages) : undefined);
  if (value.context !== undefined && value.context !== null) answer.output.context = readContext(value.context);
  if (value.usage !== undefined && value.usage !== null) answer.usage = readUsage(value.usage);
  if (latency !== undefined && latency !== null) {
    if (num(latency) === undefined || (latency as number) < 0) throw new AnswerError(`latencyMs is a number of milliseconds, not ${said(latency)}`);
    answer.latencyMs = latency as number;
  }
  return answer;
}

/** The result of a library, or a state with fields of its own: what can be read is read, and the rest is not a mistake. */
function readForeign(value: Record<string, unknown>, calls: unknown): Answer {
  const choice = Array.isArray(value.choices) && isRecord(value.choices[0]) && isRecord(value.choices[0].message) ? value.choices[0].message : undefined;
  const steps = Array.isArray(value.steps) ? value.steps.filter(isRecord) : [];
  const found = steps.length > 0 ? steps.flatMap((s) => withResults(attempt(() => readCalls(s.toolCalls ?? [])) ?? [], s.toolResults)) : attempt(() => readCalls(choice?.tool_calls ?? calls ?? []));
  const foundCalls = found?.length ? found : Array.isArray(value.messages) ? callsInMessages(value.messages) : undefined;
  const onlyCalls = foundCalls?.length && choice && contentText(choice.content) === undefined;
  const output = withCalls(onlyCalls ? { text: "" } : normalizeOutput(value), foundCalls);
  const context = value.context === undefined || value.context === null ? undefined : attempt(() => readContext(value.context));
  if (context) output.context = context;
  return { output, reportedUsage: attempt(() => readUsage(value.totalUsage ?? value.usage)) };
}

function attempt<T>(fn: () => T): T | undefined {
  try {
    return fn();
  } catch {
    return undefined;
  }
}

function withCalls(output: AgentOutput, calls: ToolCall[] | undefined): AgentOutput {
  // No calls in what a library returned does not mean that there were none: an agent of several steps returns its last one.
  return calls?.length ? { ...output, toolCalls: calls } : output;
}

function said(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return "a list";
  return typeof value === "string" ? JSON.stringify(value.slice(0, 40)) : typeof value === "object" ? "an object" : String(value);
}

function parsed(value: unknown): unknown {
  if (typeof value !== "string" || !/^\s*[[{]/.test(value)) return value;
  try {
    return JSON.parse(value);
  } catch {
    return value;
  }
}

/** Tool calls as Caudals writes them, or as OpenAI, LangChain and the AI SDK do. */
function readCalls(value: unknown): ToolCall[] {
  if (!Array.isArray(value)) throw new AnswerError(`toolCalls is a list of { name, arguments, result }, not ${said(value)}`);
  return value.map((raw, i) => {
    if (!isRecord(raw)) throw new AnswerError(`toolCalls[${i}] is { name, arguments, result }, not ${said(raw)}`);
    const fn = isRecord(raw.function) ? raw.function : raw;
    const name = fn.name ?? raw.toolName;
    if (typeof name !== "string" || !name) throw new AnswerError(`toolCalls[${i}] needs the name of the tool, such as { name: "search", arguments: { query: "prices" } }`);
    const call: ToolCall = { name };
    const args = toJsonValue(parsed(fn.arguments ?? fn.args ?? fn.input));
    const result = toJsonValue(raw.result ?? raw.output);
    if (args !== undefined && args !== null) call.arguments = args;
    if (result !== undefined && result !== null) call.result = result;
    const id = raw.id ?? raw.toolCallId;
    if (typeof id === "string") IDS.set(call, id);
    return call;
  });
}

/** The id of a call pairs it with its result, and is not sent. */
const IDS = new WeakMap<ToolCall, string>();

function withResults(calls: ToolCall[], results: unknown): ToolCall[] {
  for (const r of Array.isArray(results) ? results.filter(isRecord) : []) {
    const call = calls.find((c) => IDS.get(c) !== undefined && IDS.get(c) === (r.toolCallId ?? r.tool_call_id));
    const result = toJsonValue(r.output ?? r.result ?? r.content);
    if (call && call.result === undefined && result !== undefined && result !== null) call.result = result;
  }
  return calls;
}

/** The tools called since the user last wrote. */
function callsInMessages(messages: unknown[]): ToolCall[] {
  const all = messages.filter(isRecord);
  const roleOf = (m: Record<string, unknown>) => normalizeOutput([m]).messages?.[0]?.role;
  const from = all.map(roleOf).lastIndexOf("user") + 1;
  const calls = all.slice(from).flatMap((m) => attempt(() => readCalls(m.tool_calls ?? [])) ?? []);
  return withResults(calls, all.slice(from).filter((m) => roleOf(m) === "tool"));
}

function readContext(value: unknown): string[] {
  const list = typeof value === "string" ? [value] : value;
  if (!Array.isArray(list)) throw new AnswerError(`context is a list with the text of each passage, not ${said(value)}`);
  return list.map((passage, i) => {
    const text = typeof passage === "string" ? passage : isRecord(passage) ? (passage.pageContent ?? passage.page_content ?? passage.content ?? passage.text) : undefined;
    if (typeof text !== "string") throw new AnswerError(`context[${i}] is the text of a passage, not ${said(passage)}`);
    return toJsonValue(text) as string;
  });
}

function readUsage(value: unknown): Usage {
  if (!isRecord(value)) throw new AnswerError(`usage is { input_tokens, output_tokens, cost_usd }, not ${said(value)}`);
  for (const key of ["input_tokens", "output_tokens", "cost_usd", "costUsd"]) {
    const given = value[key];
    if (given !== undefined && given !== null && (num(given) === undefined || (given as number) < 0)) throw new AnswerError(`usage.${key} is a number, not ${said(given)}`);
  }
  const own = usageOf({
    input_tokens: num(value.input_tokens) ?? num(value.prompt_tokens),
    output_tokens: num(value.output_tokens) ?? num(value.completion_tokens),
    cached_input_tokens: num(value.cached_input_tokens),
    reasoning_tokens: num(value.reasoning_tokens),
    cost_usd: num(value.cost_usd) ?? num(value.costUsd),
  });
  return { ...aiSdkUsage(value), ...own };
}

function asError(error: unknown): Error {
  if (error instanceof Error) return error;
  return new Error(typeof error === "string" ? error : errorToJson(error).message);
}

/** Reads a stream, a generator or a response to its end: here nobody else is going to. */
export async function readLive(value: unknown): Promise<unknown> {
  const live = value as Loose;
  if (isHttpResponse(live)) {
    const text = (await live.text()) as string;
    if (live.status >= 400) throw new Error(`The agent answered ${live.status}${text ? `: ${text.slice(0, 500)}` : ""}`);
    if (!/event-stream/i.test(String(live.headers.get?.("content-type") ?? ""))) return parsed(text);
    const { output, error } = readEvents(text);
    if (error !== undefined) throw asError(error);
    return output;
  }
  const source = isAiResult(live) ? (live.fullStream ?? live.stream) : live;
  const collector = new Collector();
  if (isStream(source) && typeof source[Symbol.asyncIterator] !== "function") {
    const reader = source.getReader();
    for (let step = await reader.read(); !step.done; step = await reader.read()) collector.add(step.value);
  } else if (isNodeReadable(source) || isIterable(source) || isIterator(source)) {
    for await (const chunk of source as AsyncIterable<unknown>) collector.add(chunk);
  } else {
    return value;
  }
  if (collector.error !== undefined) throw asError(collector.error);
  const output = collector.output();
  if (!isAiResult(live) && collector.calls.length === 0) return output;
  return {
    text: typeof output === "string" ? output : output === undefined || collector.calls.length > 0 ? "" : JSON.stringify(output),
    // The stream of an answer has every call in it, so none means none.
    toolCalls: collector.calls,
    usage: collector.usage ?? null,
  };
}
