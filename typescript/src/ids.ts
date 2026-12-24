import { createHash, randomBytes, randomUUID } from "node:crypto";

const ZERO_TRACE = "0".repeat(32);
const ZERO_SPAN = "0".repeat(16);

/** A W3C trace id: 32 lowercase hex characters, never all zeros. */
export function newTraceId(): string {
  let id = randomBytes(16).toString("hex");
  while (id === ZERO_TRACE) id = randomBytes(16).toString("hex");
  return id;
}

/** A W3C span id: 16 lowercase hex characters, never all zeros. */
export function newSpanId(): string {
  let id = randomBytes(8).toString("hex");
  while (id === ZERO_SPAN) id = randomBytes(8).toString("hex");
  return id;
}

/** A UUID v4, for feedback ids and idempotency keys. */
export function uuid4(): string {
  return randomUUID();
}

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function isUuid(value: string): boolean {
  return UUID_RE.test(value);
}

const NAMESPACE_URL = Buffer.from("6ba7b8119dad11d180b400c04fd430c8", "hex");

/** RFC 4122 UUID v5 in the URL namespace, as 32 hex characters (Python's `uuid5(NAMESPACE_URL, name).hex`). */
export function uuid5Hex(name: string): string {
  const hash = createHash("sha1").update(NAMESPACE_URL).update(name, "utf8").digest();
  const bytes = Buffer.from(hash.subarray(0, 16));
  bytes[6] = (bytes[6] & 0x0f) | 0x50;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  return bytes.toString("hex");
}

/**
 * Accepts a W3C trace id, a UUID, or a framework id such as `trace_<hex>`.
 * Anything else is hashed into a stable 32-hex id, so the same input always
 * maps to the same trace. Matches the Python SDK.
 */
export function normalizeTraceId(value: unknown): string {
  let text = String(value).trim().toLowerCase();
  if (text.startsWith("trace_")) text = text.slice("trace_".length);
  const compact = text.replace(/-/g, "");
  if (/^[0-9a-f]{32}$/.test(compact)) return compact;
  return uuid5Hex(`caudals:trace:${String(value)}`);
}

/** Maps a foreign span id to a 16-hex W3C span id, stably. Matches the Python SDK. */
export function normalizeSpanId(value: unknown): string {
  const text = String(value).trim().toLowerCase();
  if (/^[0-9a-f]{16}$/.test(text)) return text;
  return uuid5Hex(`caudals:span:${String(value)}`).slice(0, 16);
}

export function nowIso(): string {
  return new Date().toISOString();
}

/** Normalizes a Date, epoch milliseconds or ISO string to ISO 8601 UTC with milliseconds. */
export function toIso(value: unknown): string | undefined {
  if (value === undefined || value === null) return undefined;
  if (value instanceof Date) return isNaN(value.getTime()) ? undefined : value.toISOString();
  if (typeof value === "number") {
    const d = new Date(value);
    return isNaN(d.getTime()) ? undefined : d.toISOString();
  }
  if (typeof value === "string") {
    const d = new Date(value);
    return isNaN(d.getTime()) ? undefined : d.toISOString();
  }
  // OpenTelemetry HrTime: [seconds, nanoseconds]
  if (Array.isArray(value) && value.length === 2 && typeof value[0] === "number" && typeof value[1] === "number") {
    return new Date(value[0] * 1000 + Math.floor(value[1] / 1e6)).toISOString();
  }
  return undefined;
}
