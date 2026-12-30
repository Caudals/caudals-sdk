import { AnswerError, readAnswer, type Answer } from "./answer.js";
import {
  CaudalsClient,
  type Evaluation,
  type EvaluationResult,
  type Message,
  type ResultUpload,
  type Scenario,
  type Score,
  type TestCase,
  type ToolCall,
} from "./client.js";
import { runInContext, type Usage } from "./context.js";
import { CaudalsError, ThresholdError } from "./errors.js";
import type { RetryOptions, Transport } from "./http.js";
import { uuid4 } from "./ids.js";
import { safeLog } from "./logger.js";
import { contentText, errorToJson, safeStringify, toJsonValue } from "./serialize.js";
import { canSend, flush, getConfig } from "./state.js";
import { addUsage, endTraceRecord, startTraceRecord } from "./tracing.js";

/** An answer with more than its text. The metrics about tools and searches need `toolCalls` and `context`. */
export interface AgentAnswer {
  text?: string;
  messages?: Message[];
  /** Every tool called for this answer. An empty list says that none was. */
  toolCalls?: ToolCall[];
  /** The text of each passage the agent found. */
  context?: string[];
  /** Wins over what the trace saw. */
  usage?: Usage;
  /** Wins over the time the function took. */
  latencyMs?: number;
}

/** What a code metric receives: the answer, normalized. */
export type AgentOutput = Pick<AgentAnswer, "text" | "messages" | "toolCalls" | "context">;

export type CaseInput = TestCase["input"];

export type AgentFunction = (input: CaseInput, testCase: TestCase) => unknown;

export interface MetricVerdict {
  score?: number | null;
  passed?: boolean | null;
  reason?: string | null;
}

export type MetricReturn = boolean | number | MetricVerdict | null | undefined;

export type MetricFunction = ((output: AgentOutput, testCase: TestCase) => MetricReturn | Promise<MetricReturn>) & {
  metricName?: string;
};

/** Gives a code metric a name other than its function name. */
export function metric(name: string, fn: (output: AgentOutput, testCase: TestCase) => MetricReturn | Promise<MetricReturn>): MetricFunction {
  const named = ((output: AgentOutput, testCase: TestCase) => fn(output, testCase)) as MetricFunction;
  named.metricName = name;
  return named;
}

export interface SimulateUserContext {
  /** The conversation so far, in order. */
  messages: Message[];
  scenario: Scenario;
  /** 1 for the first user turn. */
  turn: number;
  maxTurns: number;
  testCase: TestCase;
}

/** Plays the user in a scenario case: returns the next user message, or null to end the conversation. */
export type SimulateUserFunction = (context: SimulateUserContext) => string | null | undefined | Promise<string | null | undefined>;

export interface EvaluateOptions {
  /** Your agent: gets the case input (`{ messages, text }`) and the case, returns its answer: a text, an `AgentAnswer` or what a library returned. */
  agent: AgentFunction;
  /** A dataset id, or a dataset name of the agent. */
  dataset: string;
  /** Server metric keys and code metrics, mixed. */
  metrics?: Array<string | MetricFunction>;
  /** The dataset version. Default the latest. */
  version?: number | "latest";
  /** The agent's slug or id. Defaults to the agent given to `init()` or `CAUDALS_AGENT`. */
  agentSlug?: string;
  /** The agent version being evaluated, if you track it. */
  agentVersion?: number | string;
  name?: string;
  /** Cases run at the same time. Default 4. */
  concurrency?: number;
  /** The bar `passed` and `assertThreshold()` check. */
  minPassRate?: number;
  /** Plays the user in multi-turn scenario cases. Without it they are skipped. */
  simulateUser?: SimulateUserFunction;
  /** How long to wait for scoring once every result is uploaded. Default 30 minutes. */
  timeoutMs?: number;
  /** How often to check the evaluation while it is scoring. Default 2 seconds. */
  pollIntervalMs?: number;
  apiKey?: string;
  baseUrl?: string;
  /** For tests: replaces the HTTP transport. */
  transport?: Transport;
  /** For tests: replaces retry delays. */
  retry?: RetryOptions;
}

export interface CaseResult {
  caseId: string;
  caseKey: string | null;
  verdict: string;
  scores: Score[];
  output: unknown;
  latencyMs: number | null;
  traceId: string | null;
  error?: { type: string; message: string } | null;
}

export interface SkippedCase {
  caseId: string;
  caseKey: string | null;
  reason: string;
}

export interface EvaluationReport {
  id: string;
  status: string;
  /** Passed cases over scored cases, or null when nothing was scored. */
  passRate: number | null;
  counts: { passed: number; partial: number; failed: number; errors: number; total: number } | null;
  byRisk: Record<string, number | null> | null;
  url: string | null;
  results: CaseResult[];
  skipped: SkippedCase[];
  /** The evaluation completed, and its pass rate reaches `minPassRate` when one was given. */
  passed: boolean;
  minPassRate?: number;
  evaluation: Evaluation;
  /** Throws a ThresholdError when the pass rate is under the bar. Returns the report otherwise. */
  assertThreshold(minPassRate?: number): EvaluationReport;
}

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

/**
 * Runs your agent on a Caudals dataset and scores it: creates a local
 * evaluation, runs every case, uploads the results, waits for scoring and
 * returns the pass rate and per-case verdicts. Unlike tracing, it throws on
 * errors, because a failure here must stop the script or the CI job.
 */
export async function evaluate(options: EvaluateOptions): Promise<EvaluationReport> {
  if (!options || typeof options.agent !== "function") throw new CaudalsError("evaluate needs an agent function");
  if (!options.dataset) throw new CaudalsError("evaluate needs a dataset id or name");
  const config = getConfig();
  const client = new CaudalsClient({
    apiKey: options.apiKey ?? config.apiKey,
    baseUrl: options.baseUrl ?? (config.baseUrl || undefined),
    transport: options.transport,
    retry: options.retry,
  });
  if (!client.apiKey) throw new CaudalsError("No API key: set CAUDALS_API_KEY, pass apiKey, or run `caudals login`.");
  const agentSlug = options.agentSlug ?? config.agent;
  if (!agentSlug) throw new CaudalsError("evaluate needs the agent: pass agentSlug, or set agent in init() or CAUDALS_AGENT");

  const serverMetrics: string[] = [];
  const codeMetrics: Array<{ name: string; fn: MetricFunction }> = [];
  (options.metrics ?? []).forEach((m, index) => {
    if (typeof m === "string") serverMetrics.push(m);
    else if (typeof m === "function") codeMetrics.push({ name: metricName(m, index), fn: m });
    else throw new CaudalsError(`metric #${index + 1} is neither a metric key nor a function`);
  });

  const dataset = await client.resolveDataset(options.dataset, agentSlug);
  const created = await client.createEvaluation({
    agent: agentSlug,
    dataset: dataset.id,
    dataset_version: options.version,
    agent_version: options.agentVersion,
    metrics: serverMetrics.length > 0 ? serverMetrics : undefined,
    name: options.name,
    mode: "local",
  });
  const skipped: SkippedCase[] = [];
  let uploads: ResultUpload[];
  try {
    uploads = await runCases(client, created, { slug: agentSlug, dataset: dataset.id }, options, codeMetrics, skipped);
  } catch (err) {
    // Nobody is going to send the rest.
    await client.cancelEvaluation(created.id).catch(() => undefined);
    throw err;
  }

  const evaluation = await waitForEvaluation(client, created.id, options.timeoutMs ?? 30 * 60_000, options.pollIntervalMs ?? 2000);
  const serverResults = evaluation.status === "completed" ? await client.listResults(created.id) : [];
  const uploadedByCase = new Map(uploads.map((u) => [u.case_id, u]));
  const results: CaseResult[] = serverResults.map((r: EvaluationResult) => ({
    caseId: r.case_id,
    caseKey: (r.case_key as string | null | undefined) ?? null,
    verdict: r.verdict,
    scores: Array.isArray(r.scores) ? r.scores : [],
    output: r.output ?? uploadedByCase.get(r.case_id)?.output ?? null,
    latencyMs: r.latency_ms ?? uploadedByCase.get(r.case_id)?.latency_ms ?? null,
    traceId: r.trace_id ?? uploadedByCase.get(r.case_id)?.trace_id ?? null,
    error: uploadedByCase.get(r.case_id)?.error ?? null,
  }));
  return buildReport(evaluation, results, skipped, options.minPassRate);
}

/** Runs the agent on every case it can, and sends the results. Those it skips go to `skipped`. */
async function runCases(
  client: CaudalsClient,
  created: Evaluation,
  agent: { slug: string; dataset: string },
  options: EvaluateOptions,
  codeMetrics: Array<{ name: string; fn: MetricFunction }>,
  skipped: SkippedCase[],
): Promise<ResultUpload[]> {
  const cases = (Array.isArray(created.cases) ? created.cases : await client.listCases(agent.dataset, options.version ?? "latest")).map(wholeInput);

  const runnable: TestCase[] = [];
  for (const c of cases) {
    if (c.scenario && !options.simulateUser) {
      skipped.push({ caseId: c.id, caseKey: c.key ?? null, reason: "multi-turn scenario: pass simulateUser to run it" });
    } else {
      runnable.push(c);
    }
  }
  if (skipped.length > 0) {
    safeLog(
      "warn",
      `skipped ${skipped.length} scenario case${skipped.length === 1 ? "" : "s"} (${skipped
        .map((s) => s.caseKey ?? s.caseId)
        .join(", ")}): pass simulateUser to run multi-turn cases`,
    );
  }

  const results = await mapConcurrent(runnable, options.concurrency ?? 4, (c) => runCase(c, created.id, agent.slug, options, codeMetrics));

  for (const batch of batches(results)) await client.postResults(created.id, batch, uuid4());
  // The traces of the cases go out before the evaluation is scored.
  await flush();
  await client.completeEvaluation(created.id);
  return results;
}

const RESULTS_PER_CALL = 100;
/** A result with long passages is not small, and the API refuses a call that is too large. */
const BYTES_PER_CALL = 4_500_000;

function* batches(results: ResultUpload[]): Generator<ResultUpload[]> {
  let batch: ResultUpload[] = [];
  let bytes = 0;
  for (const result of results) {
    const size = Buffer.byteLength(JSON.stringify(result), "utf8");
    if (batch.length >= RESULTS_PER_CALL || (batch.length > 0 && bytes + size > BYTES_PER_CALL)) {
      yield batch;
      batch = [];
      bytes = 0;
    }
    batch.push(result);
    bytes += size;
  }
  if (batch.length > 0) yield batch;
}

function buildReport(evaluation: Evaluation, results: CaseResult[], skipped: SkippedCase[], minPassRate?: number): EvaluationReport {
  const passRate = typeof evaluation.pass_rate === "number" ? evaluation.pass_rate : null;
  const completed = evaluation.status === "completed";
  const report: EvaluationReport = {
    id: evaluation.id,
    status: evaluation.status,
    passRate,
    counts: evaluation.counts ?? null,
    byRisk: evaluation.by_risk ?? null,
    url: typeof evaluation.url === "string" ? evaluation.url : null,
    results,
    skipped,
    passed: completed && (minPassRate === undefined || (passRate !== null && passRate >= minPassRate)),
    minPassRate,
    evaluation,
    assertThreshold(bar?: number): EvaluationReport {
      const min = bar ?? minPassRate;
      if (!completed) {
        throw new ThresholdError(`Evaluation ${evaluation.id} ended ${evaluation.status}`, passRate, min ?? 0);
      }
      if (min !== undefined && (passRate === null || passRate < min)) {
        throw new ThresholdError(
          `Pass rate ${formatRate(passRate)} is under the bar of ${formatRate(min)} (evaluation ${evaluation.id})`,
          passRate,
          min,
        );
      }
      return report;
    },
  };
  return report;
}

export function formatRate(rate: number | null | undefined): string {
  if (rate === null || rate === undefined) return "n/a";
  return `${Math.round(rate * 1000) / 10}%`;
}

async function waitForEvaluation(client: CaudalsClient, id: string, timeoutMs: number, intervalMs: number): Promise<Evaluation> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const evaluation = await client.getEvaluation(id);
    if (TERMINAL.has(evaluation.status)) return evaluation;
    if (Date.now() + intervalMs > deadline) {
      throw new CaudalsError(`Evaluation ${id} is still ${evaluation.status} after ${Math.round(timeoutMs / 1000)} s`);
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}

async function mapConcurrent<T, R>(items: T[], concurrency: number, fn: (item: T) => Promise<R>): Promise<R[]> {
  const out: R[] = new Array(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.max(1, Math.min(Math.floor(concurrency) || 1, items.length || 1)) }, async () => {
    for (;;) {
      const index = next++;
      if (index >= items.length) return;
      out[index] = await fn(items[index]);
    }
  });
  await Promise.all(workers);
  return out;
}

/** The case with its input written both ways: a question comes as `text` or as `messages`, and the agent reads whichever it wants. */
function wholeInput(testCase: TestCase): TestCase {
  const given = testCase.input ?? {};
  const messages = given.messages?.length ? given.messages : given.text ? [{ role: "user" as const, content: given.text }] : undefined;
  const text = given.text || contentText(messages?.filter((m) => m.role === "user").at(-1)?.content);
  return { ...testCase, input: { ...given, ...(messages ? { messages } : {}), ...(text ? { text } : {}) } };
}

async function runCase(
  testCase: TestCase,
  evaluationId: string,
  agentSlug: string,
  options: EvaluateOptions,
  codeMetrics: Array<{ name: string; fn: MetricFunction }>,
): Promise<ResultUpload> {
  const trace = startTraceRecord({
    name: `evaluation case ${testCase.key ?? testCase.id}`,
    input: testCase.input?.messages ? { ...testCase.input, text: undefined } : testCase.input,
    agent: agentSlug,
    environment: "development",
    metadata: { caudals_evaluation_id: evaluationId, caudals_case_id: testCase.id },
    sampled: true,
  });
  const started = Date.now();
  let answer: Answer | null = null;
  let error: { type: string; message: string } | null = null;
  try {
    answer = await runInContext({ trace, span: undefined, session: undefined }, () => (testCase.scenario ? runScenario(testCase, options) : ask(testCase, options.agent)));
    endTraceRecord(trace, { output: answer.output });
  } catch (err) {
    error = errorToJson(err);
    endTraceRecord(trace, { error: err });
  }
  const latency = answer?.latencyMs ?? Date.now() - started;
  const scores: Score[] = [];
  if (answer) {
    for (const m of codeMetrics) {
      const score = await runMetric(m.name, m.fn, answer.output, testCase);
      if (score) scores.push(score);
    }
  }
  const seen = usageForUpload(trace.usageTotals);
  return {
    case_id: testCase.id,
    output: answer ? outputForUpload(answer.output) : null,
    trace_id: canSend() ? trace.id : null,
    latency_ms: latency,
    usage: answer?.usage ? { ...seen, ...usageForUpload(answer.usage) } : (seen ?? (answer?.reportedUsage ? usageForUpload(answer.reportedUsage) : null)),
    error,
    scores,
  };
}

function outputForUpload({ text, messages, toolCalls, context }: AgentOutput): ResultUpload["output"] {
  return {
    ...(text !== undefined ? { text } : {}),
    ...(messages ? { messages } : {}),
    ...(toolCalls ? { tool_calls: toolCalls } : {}),
    ...(context ? { context } : {}),
  };
}

function usageForUpload(usage: Usage): Record<string, number> | null {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(usage)) if (typeof v === "number") out[k] = v;
  return Object.keys(out).length > 0 ? out : null;
}

/** One answer of the agent. An answer that cannot be read is an error of its question, as one that throws. */
async function ask(testCase: TestCase, agent: AgentFunction, messages?: Message[]): Promise<Answer> {
  const input = cloneInput(testCase.input);
  const raw = await agent(messages ? { ...input, messages } : input, testCase);
  try {
    return await readAnswer(raw);
  } catch (err) {
    if (err instanceof AnswerError) err.message = `The answer to ${testCase.key ?? testCase.id} cannot be scored: ${err.message}`;
    throw err;
  }
}

async function runScenario(testCase: TestCase, options: EvaluateOptions): Promise<Answer> {
  const scenario = testCase.scenario as Scenario;
  const simulate = options.simulateUser as SimulateUserFunction;
  const maxTurns = typeof scenario.max_turns === "number" && scenario.max_turns > 0 ? scenario.max_turns : 8;
  const messages: Message[] = Array.isArray(testCase.input?.messages) ? [...testCase.input.messages] : [];
  let lastText = "";
  const answers: Answer[] = [];
  for (let turn = 1; turn <= maxTurns; turn++) {
    // The question may bring the first message, which the agent answers before anybody writes another.
    if (messages.at(-1)?.role !== "user") {
      const next = await simulate({ messages: [...messages], scenario, turn, maxTurns, testCase });
      if (next === null || next === undefined) break;
      messages.push({ role: "user", content: String(next) });
    }
    const answer = await ask(testCase, options.agent, [...messages]);
    answers.push(answer);
    lastText = answer.output.text ?? lastMessageText(answer.output.messages) ?? "";
    messages.push({ role: "assistant", content: lastText });
  }
  const output: AgentOutput = { text: lastText, messages };
  if (answers.some((a) => a.output.toolCalls)) output.toolCalls = answers.flatMap((a) => a.output.toolCalls ?? []);
  if (answers.some((a) => a.output.context)) output.context = answers.flatMap((a) => a.output.context ?? []);
  const latencies = answers.map((a) => a.latencyMs);
  return {
    output,
    usage: sumUsage(answers.map((a) => a.usage)),
    reportedUsage: sumUsage(answers.map((a) => a.reportedUsage)),
    latencyMs: latencies.length > 0 && latencies.every((l) => l !== undefined) ? (latencies as number[]).reduce((sum, l) => sum + l, 0) : undefined,
  };
}

function sumUsage(all: Array<Usage | undefined>): Usage | undefined {
  const total: Usage = {};
  for (const usage of all) if (usage) addUsage(total, usage);
  return Object.keys(total).length > 0 ? total : undefined;
}

function cloneInput(input: CaseInput): CaseInput {
  const json = toJsonValue(input ?? {});
  return (json && typeof json === "object" && !Array.isArray(json) ? json : {}) as CaseInput;
}

/**
 * Runs a code metric. A metric that throws, or returns something that is not a
 * verdict, fails the case (score 0) with the error as the reason: a broken
 * metric must not let a CI gate pass. `null` or `undefined` gives no score.
 */
async function runMetric(name: string, fn: MetricFunction, output: AgentOutput, testCase: TestCase): Promise<Score | null> {
  try {
    return toScore(name, await fn(output, testCase));
  } catch (err) {
    const e = errorToJson(err);
    safeLog("warn", `metric ${name} threw on case ${testCase.key ?? testCase.id}: ${e.type}: ${e.message}`);
    return { metric: name, score: 0, passed: false, reason: `The metric threw ${e.type}: ${e.message}` };
  }
}

function finiteScore(value: unknown): number {
  const score = typeof value === "boolean" ? (value ? 1 : 0) : typeof value === "number" ? value : Number.NaN;
  if (!Number.isFinite(score)) throw new TypeError("the metric returned a score that is not a finite number");
  return score;
}

/** A metric's return value as a score; throws when it is not a verdict. */
export function toScore(name: string, value: MetricReturn): Score | null {
  if (value === null || value === undefined) return null;
  if (typeof value === "boolean") return { metric: name, score: value ? 1 : 0, passed: value, reason: null };
  if (typeof value === "number") {
    const score = finiteScore(value);
    return { metric: name, score, passed: score >= 0.5, reason: null };
  }
  if (typeof value === "object") {
    const score = value.score === null || value.score === undefined ? null : finiteScore(value.score);
    const passed = typeof value.passed === "boolean" ? value.passed : score !== null ? score >= 0.5 : null;
    if (passed === null) throw new TypeError("the metric's result needs a score or passed");
    return {
      metric: name,
      score: score ?? (passed ? 1 : 0),
      passed,
      reason: typeof value.reason === "string" ? value.reason : null,
    };
  }
  throw new TypeError(`a metric returns a boolean, a number or { score, passed, reason }; got ${typeof value}`);
}

export function kebabCase(name: string): string {
  return name
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1-$2")
    .replace(/([a-z0-9])([A-Z])/g, "$1-$2")
    .replace(/[_\s.]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "")
    .toLowerCase();
}

function metricName(fn: MetricFunction, index: number): string {
  if (fn.metricName) return fn.metricName;
  const name = kebabCase(fn.name || "");
  return name && name !== "anonymous" ? name : `metric-${index + 1}`;
}

// ---------------------------------------------------------------------------
// Output normalization
// ---------------------------------------------------------------------------

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

const LANGCHAIN_ROLES: Record<string, string> = { human: "user", ai: "assistant", system: "system", tool: "tool", function: "function", generic: "user" };

/** A LangChain message, a `{ role, content }` object, or nothing. */
export function toMessage(value: unknown): Message | undefined {
  if (!isRecord(value)) return undefined;
  let role: string | undefined;
  for (const getter of ["getType", "_getType"]) {
    const fn = value[getter];
    if (typeof fn === "function") {
      try {
        const type = (fn as () => unknown).call(value);
        if (typeof type === "string") role = LANGCHAIN_ROLES[type] ?? type;
      } catch {
        // Not a LangChain message.
      }
      if (role) break;
    }
  }
  if (!role && typeof value.role === "string") role = value.role;
  if (!role && typeof value.type === "string" && LANGCHAIN_ROLES[value.type]) role = LANGCHAIN_ROLES[value.type];
  if (!role || !("content" in value)) return undefined;
  const text = contentText(value.content);
  const message: Message = { role, content: text ?? toJsonValue(value.content) ?? "" };
  const toolCalls = value.tool_calls;
  if (Array.isArray(toolCalls) && toolCalls.length > 0) message.tool_calls = toJsonValue(toolCalls) as unknown[];
  return message;
}

function lastMessageText(messages: Message[] | undefined): string | undefined {
  if (!messages) return undefined;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.role === "assistant" || m.role === "ai") return contentText(m.content) ?? safeStringify(m.content);
  }
  return undefined;
}

/**
 * Turns what the agent returned into `{ text }` or `{ messages }`: strings,
 * message lists, objects with `text` or `messages`, and OpenAI, Anthropic,
 * LangChain, AI SDK and OpenAI Agents results.
 */
export function normalizeOutput(value: unknown): AgentOutput {
  if (value === null || value === undefined) return { text: "" };
  if (typeof value === "string") return { text: value };
  if (typeof value === "number" || typeof value === "boolean") return { text: String(value) };
  if (Array.isArray(value)) {
    const messages = value.map(toMessage);
    if (value.length > 0 && messages.every((m) => m !== undefined)) return { messages: messages as Message[] };
    return { text: safeStringify(value) };
  }
  if (!isRecord(value)) return { text: String(value) };

  // OpenAI Chat Completions.
  if (Array.isArray(value.choices)) {
    const first = value.choices[0] as Record<string, unknown> | undefined;
    const message = first && isRecord(first.message) ? first.message : undefined;
    const text = message ? contentText(message.content) : undefined;
    if (text !== undefined) return { text };
  }
  // OpenAI Responses (`output_text` is a getter on the SDK's result).
  if (typeof value.output_text === "string" && value.output_text) return { text: value.output_text };
  if (value.object === "response" && Array.isArray(value.output)) {
    const texts: string[] = [];
    for (const item of value.output) {
      if (isRecord(item) && Array.isArray(item.content)) {
        for (const part of item.content) if (isRecord(part) && typeof part.text === "string") texts.push(part.text);
      }
    }
    if (texts.length > 0) return { text: texts.join("") };
  }
  // Anthropic Messages.
  if (value.type === "message" && Array.isArray(value.content)) {
    const text = contentText(value.content.filter((b) => isRecord(b) && b.type === "text"));
    if (text !== undefined) return { text };
  }
  // OpenAI Agents RunResult.
  if ("finalOutput" in value && value.finalOutput !== undefined) {
    const final = value.finalOutput;
    return { text: typeof final === "string" ? final : safeStringify(final) };
  }
  // A LangChain message.
  const asMessage = toMessage(value);
  if (asMessage && (asMessage.role === "assistant" || typeof value.getType === "function" || typeof value._getType === "function")) {
    return { text: contentText(asMessage.content) ?? safeStringify(asMessage.content) };
  }
  // Objects with text or messages (AI SDK results, LangGraph state, plain objects).
  const out: AgentOutput = {};
  if (typeof value.text === "string") out.text = value.text;
  if (Array.isArray(value.messages)) {
    const messages = value.messages.map(toMessage);
    if (messages.every((m) => m !== undefined)) out.messages = messages as Message[];
  }
  if (out.text !== undefined || out.messages !== undefined) return out;
  return { text: safeStringify(value) };
}
