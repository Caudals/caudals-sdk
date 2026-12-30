/** Tells streams, HTTP messages and generators from data, whatever library or realm they come from. */
import { isRecord } from "./usage.js";

export type Loose = any;

export function has(value: Loose, ...methods: Array<string | symbol>): boolean {
  return methods.every((m) => typeof value[m] === "function");
}

export const isStream = (value: Loose): boolean => has(value, "getReader", "tee", "pipeTo");
export const isHttpResponse = (value: Loose): boolean => typeof value.status === "number" && has(value, "clone", "arrayBuffer") && isRecord(value.headers);
export const isNodeReadable = (value: Loose): boolean => has(value, "on", "pipe", "read", "emit", Symbol.asyncIterator);
/** `messages.stream()` of Anthropic, and `chat.completions.stream()` and `responses.stream()` of OpenAI. */
export const isModelStream = (value: Loose): boolean =>
  has(value, "on", "done", "abort") && (has(value, "finalMessage") || has(value, "finalChatCompletion") || has(value, "finalResponse"));
export const isIterator = (value: Loose): boolean => has(value, "next") && (has(value, Symbol.asyncIterator) || has(value, Symbol.iterator));
/** A page of a list can be iterated too, but it is data. */
export const isIterable = (value: Loose): boolean => has(value, Symbol.asyncIterator) && !Array.isArray(value.data);
/** What `streamText` and `streamObject` of the AI SDK return. Its getters are not touched: reading one consumes the stream. */
export const isAiResult = (value: Loose): boolean => "textStream" in value && ("fullStream" in value || "stream" in value);

/** Whether a value is a stream, a response or a generator, and not data. */
export function isLive(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  try {
    return isAiResult(value) || isStream(value) || isHttpResponse(value) || isNodeReadable(value) || isModelStream(value) || isIterator(value) || isIterable(value);
  } catch {
    return false;
  }
}

/** What a live object is called where data was expected, or undefined when it is data. Its insides would fill the trace, and may hold credentials. */
export function nameOfLive(value: object): string | { [key: string]: string | number } | undefined {
  try {
    const proto = Object.getPrototypeOf(value) as unknown;
    if ((proto === Object.prototype || proto === null) && !(Symbol.asyncIterator in value)) return undefined;
    const v = value as Loose;
    if (typeof v.method === "string" && typeof v.url === "string" && isRecord(v.headers) && (has(v, "arrayBuffer") || has(v, "on", "pipe"))) return { method: v.method, url: v.url };
    if (isHttpResponse(v)) return { status: v.status };
    // `pipe` and `emit`: the response and the sockets of Node, which are not read but written.
    return isLive(v) || has(v, "on", "emit", "pipe") ? "[stream]" : undefined;
  } catch {
    return undefined;
  }
}
