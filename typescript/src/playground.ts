/** `playground()`: a function of yours that people run from the playground of Caudals while `caudals serve` is running. */
import { readLive } from "./answer.js";
import type { Message } from "./client.js";
import { runInContext } from "./context.js";
import { CaudalsError } from "./errors.js";
import { normalizeOutput, type AgentOutput } from "./evaluate.js";
import { isLive } from "./kinds.js";
import { getConfig } from "./state.js";
import { endTraceRecord, startTraceRecord } from "./tracing.js";

const LONGEST_S = 600;
const NAME = /^[A-Za-z_][\w.-]{0,79}$/;

/** What the playground can change: each name with its value, or the list to choose from, whose first is the usual one. */
export type PlaygroundParameters = Record<string, boolean | number | string | readonly string[]>;

export type PlaygroundValues<P extends PlaygroundParameters> = {
  -readonly [K in keyof P]: P[K] extends readonly (infer V)[] ? V : P[K] extends boolean ? boolean : P[K] extends number ? number : string;
};

export interface PlaygroundOptions<P extends PlaygroundParameters> {
  parameters?: P;
  description?: string;
  /** The seconds an answer may take: 120, or up to 600. */
  timeoutS?: number;
}

export interface PlaygroundCall {
  /** The whole conversation. The question is its last message of the user. */
  messages: Message[];
  /** The same in every message of one conversation. */
  conversation: string;
}

export interface ServedCall {
  messages: Message[];
  parameters?: Record<string, boolean | number | string>;
  conversation: string;
}

export interface ServedAnswer {
  text?: string;
  error?: string;
  ms: number;
  context?: string[];
  tool_calls?: Array<Record<string, unknown>>;
  usage?: Record<string, number>;
}

/** A function that `caudals serve` found, with everything it needs to run it. The command line may be another copy of this package. */
export interface ServedProgram {
  name: string;
  offer: Record<string, unknown>;
  agent(): string | undefined;
  run(call: ServedCall, agent: string): Promise<ServedAnswer>;
}

const REGISTRY = Symbol.for("caudals.playground");

/** Shared by every copy of the package in the process, ES module or CommonJS. */
export function servedPrograms(): Map<string, ServedProgram> {
  const shared = globalThis as { [REGISTRY]?: Map<string, ServedProgram> };
  return (shared[REGISTRY] ??= new Map());
}

function offered(name: string, value: PlaygroundParameters[string]): Record<string, unknown> {
  if (typeof value === "boolean") return { name, type: "yes_no", default: value };
  if (typeof value === "number") return { name, type: "number", default: value };
  if (typeof value === "string") return { name, type: "text", default: value };
  if (Array.isArray(value) && value.length > 0 && value.every((v) => typeof v === "string")) return { name, type: "choice", default: value[0] as string, choices: [...(value as string[])] };
  throw new CaudalsError(`The parameter ${name} is a boolean, a number, a text or a list of texts`);
}

/**
 * Offers a function to the playground of Caudals, where people ask it questions and change its parameters. Leave
 * `caudals serve` running with its file.
 *
 * ```ts
 * export const bookingFlow = playground(
 *   "booking_flow",
 *   { parameters: { retries: true, tone: ["short", "warm"] } },
 *   (question, { retries, tone }) => agent.run(question, { retries, tone }),
 * );
 * ```
 */
export function playground(name: string, fn: (question: string, parameters: Record<string, never>, call: PlaygroundCall) => unknown): typeof fn;
export function playground<const P extends PlaygroundParameters, R>(
  name: string,
  options: PlaygroundOptions<P>,
  fn: (question: string, parameters: PlaygroundValues<P>, call: PlaygroundCall) => R,
): typeof fn;
export function playground(name: string, second: unknown, third?: unknown): unknown {
  const fn = (third ?? second) as (question: string, parameters: Record<string, unknown>, call: PlaygroundCall) => unknown;
  const options = (third ? second : {}) as PlaygroundOptions<PlaygroundParameters>;
  if (typeof fn !== "function") throw new CaudalsError("playground(name, options, fn) needs a function");
  if (!NAME.test(name)) throw new CaudalsError(`"${name}" is not a name: it has letters, numbers, hyphens, dots and underscores, and starts with a letter`);
  if (options.timeoutS !== undefined && !(options.timeoutS >= 5 && options.timeoutS <= LONGEST_S)) throw new CaudalsError(`timeoutS goes from 5 to ${LONGEST_S}`);
  const parameters = Object.entries(options.parameters ?? {}).map(([key, value]) => offered(key, value));
  const usual = Object.fromEntries(parameters.map((p) => [p.name as string, p.default]));
  servedPrograms().set(name, {
    name,
    offer: {
      name,
      parameters,
      ...(options.description ? { description: options.description.slice(0, 500) } : {}),
      ...(options.timeoutS ? { timeout_s: Math.round(options.timeoutS) } : {}),
    },
    agent: () => getConfig().agent,
    async run(call, agent) {
      const question = [...call.messages].reverse().find((m) => m.role === "user")?.content;
      const text = typeof question === "string" ? question : question === undefined ? "" : JSON.stringify(question);
      const trace = startTraceRecord({
        name,
        input: call.messages.length > 1 ? { messages: call.messages } : text,
        agent,
        environment: "development",
        sessionId: call.conversation,
        metadata: { caudals_program: name, ...(call.parameters ? { parameters: call.parameters } : {}) },
        tags: ["playground"],
      });
      const started = performance.now();
      const ms = () => Math.min(Math.round((performance.now() - started) * 10) / 10, LONGEST_S * 1000);
      try {
        const raw = await runInContext({ trace, span: undefined, session: undefined }, async () => {
          const given = await fn(text, { ...usual, ...call.parameters }, { messages: call.messages, conversation: call.conversation });
          return isLive(given) ? readLive(given) : given;
        });
        const answer: ServedAnswer = { text: textOf(normalizeOutput(raw)).slice(0, 200_000), ms: ms(), ...partsOf(raw) };
        endTraceRecord(trace, { output: answer.text });
        const usage = Object.fromEntries(
          Object.entries(trace.usageTotals).filter(([k, v]) => ["input_tokens", "output_tokens", "cost_usd"].includes(k) && typeof v === "number"),
        ) as Record<string, number>;
        return Object.keys(usage).length > 0 ? { ...answer, usage } : answer;
      } catch (err) {
        endTraceRecord(trace, { error: err });
        return { error: describeError(err), ms: ms() };
      }
    },
  });
  return fn;
}

function textOf(output: AgentOutput): string {
  if (output.text !== undefined) return output.text;
  const last = [...(output.messages ?? [])].reverse().find((m) => m.role === "assistant")?.content;
  return typeof last === "string" ? last : last === undefined || last === null ? "" : JSON.stringify(last);
}

/** The passages and the tool calls of `{ text, context, tool_calls }`. */
function partsOf(raw: unknown): Pick<ServedAnswer, "context" | "tool_calls"> {
  if (typeof raw !== "object" || raw === null) return {};
  const { context, tool_calls, toolCalls } = raw as Record<string, unknown>;
  const calls = tool_calls ?? toolCalls;
  return {
    ...(Array.isArray(context) ? { context: context.slice(0, 100).map((c) => (typeof c === "string" ? c : JSON.stringify(c))) } : {}),
    ...(Array.isArray(calls)
      ? { tool_calls: calls.filter((c): c is Record<string, unknown> => typeof c === "object" && c !== null && typeof (c as { name?: unknown }).name === "string").slice(0, 200) }
      : {}),
  };
}

/** `SlotConflict in reserve(): that slot is taken`. */
export function describeError(err: unknown): string {
  if (!(err instanceof Error)) return String(err).slice(0, 4000) || "It stopped with an error";
  const where = /^\s*at (?:async )?(?:new )?([\w$.<>]+)(?: \[as [^\]]+\])? \(/m.exec(err.stack?.slice(err.stack.indexOf("\n    at ") + 1) ?? "")?.[1];
  const named = where && where !== "<anonymous>" && !where.startsWith("Object.<") ? ` in ${where.replace(/^Object\./, "")}()` : "";
  const kind = err.name !== "Error" ? err.name : err.constructor.name;
  return `${kind}${named}${err.message ? `: ${err.message}` : ""}`.slice(0, 4000);
}
