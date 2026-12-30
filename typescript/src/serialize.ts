/**
 * Turns any value into plain JSON before it is queued: class instances become
 * plain objects, cycles and functions are dropped, binary data is summarized
 * and strings over 256 KB are cut, so one large field cannot break a batch.
 */
import { nameOfLive } from "./kinds.js";
import { isRecord } from "./usage.js";

export const MAX_STRING_BYTES = 256 * 1024;
export const TRUNCATION_MARK = "…[truncated]";
const MAX_DEPTH = 24;
const MAX_ARRAY_ITEMS = 5000;

export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

export function truncateString(value: string, maxBytes: number = MAX_STRING_BYTES): string {
  // A UTF-16 code unit never takes more than 3 bytes in UTF-8.
  if (value.length * 3 <= maxBytes) return value;
  if (Buffer.byteLength(value, "utf8") <= maxBytes) return value;
  let cut = Buffer.from(value, "utf8").subarray(0, maxBytes).toString("utf8");
  // Drop a replacement character left by cutting inside a multi-byte sequence.
  while (cut.endsWith("\uFFFD")) cut = cut.slice(0, -1);
  return cut + TRUNCATION_MARK;
}

export function toJsonValue(value: unknown): JsonValue | undefined {
  return convert(value, 0, new WeakSet<object>());
}

function convert(value: unknown, depth: number, seen: WeakSet<object>): JsonValue | undefined {
  switch (typeof value) {
    case "undefined":
    case "function":
    case "symbol":
      return undefined;
    case "string":
      return truncateString(value);
    case "number":
      return Number.isFinite(value) ? value : null;
    case "boolean":
      return value;
    case "bigint":
      return value.toString();
    default:
      break;
  }
  if (value === null) return null;
  const obj = value as object;
  if (depth >= MAX_DEPTH) return "[max depth]";
  if (seen.has(obj)) return "[circular]";

  if (value instanceof Date) return isNaN(value.getTime()) ? null : value.toISOString();
  if (value instanceof Error) return errorToJson(value);
  if (value instanceof RegExp) return value.toString();
  if (typeof URL !== "undefined" && value instanceof URL) return value.toString();
  if (Buffer.isBuffer(value) || value instanceof ArrayBuffer || ArrayBuffer.isView(value)) {
    const size = (value as ArrayBuffer | ArrayBufferView).byteLength;
    return `[${size} bytes]`;
  }

  seen.add(obj);
  try {
    if (Array.isArray(value)) {
      const out: JsonValue[] = [];
      const limit = Math.min(value.length, MAX_ARRAY_ITEMS);
      for (let i = 0; i < limit; i++) {
        const item = convert(value[i], depth + 1, seen);
        out.push(item === undefined ? null : item);
      }
      if (value.length > limit) out.push(`[${value.length - limit} more items]`);
      return out;
    }
    if (value instanceof Map) {
      const out: { [key: string]: JsonValue } = {};
      for (const [k, v] of value) {
        const item = convert(v, depth + 1, seen);
        if (item !== undefined) out[String(k)] = item;
      }
      return out;
    }
    if (value instanceof Set) {
      return convert(Array.from(value), depth, seen);
    }
    const live = nameOfLive(obj);
    if (live !== undefined) return live;
    const maybeJson = (value as { toJSON?: unknown }).toJSON;
    if (typeof maybeJson === "function") {
      try {
        const json = (maybeJson as () => unknown).call(value);
        if (json !== value) return convert(json, depth + 1, seen);
      } catch {
        // Fall through to the plain-object conversion.
      }
    }
    if (typeof (value as { then?: unknown }).then === "function") return "[promise]";
    const out: { [key: string]: JsonValue } = {};
    for (const key of Object.keys(obj)) {
      let item: unknown;
      try {
        item = (value as Record<string, unknown>)[key];
      } catch {
        continue;
      }
      const converted = convert(item, depth + 1, seen);
      if (converted !== undefined) out[key] = converted;
    }
    return out;
  } finally {
    seen.delete(obj);
  }
}

export function errorToJson(error: unknown): { type: string; message: string } {
  if (error instanceof Error) {
    return { type: error.name || error.constructor?.name || "Error", message: truncateString(error.message ?? "") };
  }
  if (error && typeof error === "object") {
    const e = error as { name?: unknown; type?: unknown; message?: unknown };
    const type = typeof e.type === "string" ? e.type : typeof e.name === "string" ? e.name : "Error";
    const message = typeof e.message === "string" ? e.message : safeStringify(error);
    return { type, message: truncateString(message) };
  }
  return { type: "Error", message: truncateString(String(error)) };
}

export function safeStringify(value: unknown): string {
  try {
    const json = JSON.stringify(toJsonValue(value));
    return json === undefined ? String(value) : json;
  } catch {
    return String(value);
  }
}

/** Text out of message content: a string, or a list of parts with `text`. */
export function contentText(content: unknown): string | undefined {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts = content
      .map((p) => (typeof p === "string" ? p : isRecord(p) && typeof p.text === "string" ? p.text : undefined))
      .filter((p): p is string => p !== undefined);
    return parts.length > 0 ? parts.join("") : undefined;
  }
  return undefined;
}

/** Removes keys whose value is undefined, in place, and returns the object. */
export function compact<T extends Record<string, unknown>>(obj: T): T {
  for (const key of Object.keys(obj)) {
    if (obj[key] === undefined) delete obj[key];
  }
  return obj;
}
