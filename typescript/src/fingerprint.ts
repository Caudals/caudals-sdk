import { createHash } from "node:crypto";
import { toJsonValue } from "./serialize.js";

/**
 * RFC 8785 (JSON Canonicalization Scheme): object keys sorted by UTF-16 code
 * units, no whitespace, ECMAScript number formatting, minimal string escapes.
 */
export function canonicalJson(value: unknown): string {
  if (value === null || value === undefined) return "null";
  switch (typeof value) {
    case "boolean":
      return value ? "true" : "false";
    case "number":
      if (!Number.isFinite(value)) throw new TypeError("canonical JSON has no NaN or Infinity");
      // ECMAScript Number-to-String is exactly what RFC 8785 asks for (-0 becomes 0).
      return JSON.stringify(value);
    case "string":
      return JSON.stringify(value);
    case "bigint":
      return value.toString();
    case "object": {
      if (Array.isArray(value)) {
        return `[${value.map((item) => (item === undefined ? "null" : canonicalJson(item))).join(",")}]`;
      }
      const record = value as Record<string, unknown>;
      const keys = Object.keys(record)
        .filter((key) => record[key] !== undefined)
        .sort();
      return `{${keys.map((key) => `${JSON.stringify(key)}:${canonicalJson(record[key])}`).join(",")}}`;
    }
    default:
      throw new TypeError(`canonical JSON cannot encode ${typeof value}`);
  }
}

/** Fields of an `agent_config` event that the fingerprint covers. */
export const AGENT_CONFIG_FIELDS = [
  "agent",
  "name",
  "description",
  "channel",
  "framework",
  "prompts",
  "models",
  "tools",
  "sub_agents",
  "channels",
  "automations",
  "skills",
  "mcp_servers",
  "knowledge",
  "memory",
  "guardrails",
  "network",
  "metadata",
] as const;

/**
 * SHA-256 hex of the canonical JSON of every `agent_config` field except
 * `type` and `fingerprint`, with null and absent fields left out.
 */
export function agentConfigFingerprint(config: Record<string, unknown>): string {
  const fields: Record<string, unknown> = {};
  for (const [key, raw] of Object.entries(config)) {
    if (key === "type" || key === "fingerprint") continue;
    if (raw === null || raw === undefined) continue;
    const value = toJsonValue(raw);
    if (value === null || value === undefined) continue;
    fields[key] = value;
  }
  return createHash("sha256").update(canonicalJson(fields), "utf8").digest("hex");
}
