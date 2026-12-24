import { currentParent } from "./context.js";
import { normalizeTraceId, uuid4 } from "./ids.js";
import { safeLog } from "./logger.js";
import { enqueue, masked } from "./state.js";

export const FEEDBACK_SOURCES = ["end_user", "member", "code"] as const;

export interface FeedbackOptions {
  /** The trace the feedback is about. Defaults to the current trace. */
  traceId?: string;
  /** Thumbs up is 1, thumbs down 0. `true` and `false` become 1 and 0. */
  score?: number | boolean;
  comment?: string;
  correction?: string;
  /** The server's default is `rating`. */
  name?: string;
  /** A label, when the feedback is categorical. */
  value?: string;
  spanId?: string;
  userId?: string;
  /** `end_user` (the server's default), `member` or `code`. */
  source?: "end_user" | "member" | "code";
  /** Pass an earlier feedback id to update that feedback. Default a new UUID. */
  id?: string;
}

/**
 * Records a rating, correction or comment on a trace. Returns the feedback id
 * (pass it again as `id` to update the same feedback), or undefined when
 * nothing was recorded. Never throws.
 */
export function feedback(options: FeedbackOptions): string | undefined {
  try {
    const target = options?.traceId || currentParent()?.trace.id;
    if (!target) {
      safeLog("warn", "feedback needs a traceId (none given and no current trace); nothing recorded");
      return undefined;
    }
    const id = options.id ? String(options.id) : uuid4();
    const event: Record<string, unknown> & { type: string } = {
      type: "feedback",
      id,
      trace_id: normalizeTraceId(target),
    };
    if (options.spanId) event.span_id = String(options.spanId);
    if (options.name) event.name = String(options.name);
    if (options.score !== undefined && options.score !== null) {
      if (typeof options.score === "boolean") event.score = options.score ? 1 : 0;
      else if (typeof options.score === "number" && Number.isFinite(options.score)) event.score = options.score;
      else safeLog("warn", `feedback score ${String(options.score)} is not a number; leaving it out`);
    }
    if (options.value !== undefined && options.value !== null) event.value = String(options.value);
    if (options.comment !== undefined && options.comment !== null) event.comment = textOf(masked(String(options.comment)));
    if (options.correction !== undefined && options.correction !== null) {
      event.correction = textOf(masked(String(options.correction)));
    }
    if (options.userId !== undefined && options.userId !== null) event.user_id = String(options.userId);
    if (options.source !== undefined && options.source !== null) {
      if (!(FEEDBACK_SOURCES as readonly string[]).includes(options.source)) {
        safeLog("warn", `feedback source "${String(options.source)}" is not one of ${FEEDBACK_SOURCES.join(", ")}`);
      }
      event.source = String(options.source);
    }
    enqueue(event);
    return id;
  } catch (err) {
    safeLog("warn", "could not record feedback", err);
    return undefined;
  }
}

function textOf(value: unknown): string {
  if (typeof value === "string") return value;
  if (value === null || value === undefined) return "";
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}
