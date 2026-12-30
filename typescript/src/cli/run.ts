import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { CaudalsClient, type Evaluation, type EvaluationResult, type TraceSummary } from "../client.js";
import { configFilePath, deleteConfigKey, readConfigFile, resolveCredentials, writeConfigFile } from "../config.js";
import { CaudalsAPIError, CaudalsError } from "../errors.js";
import type { Transport } from "../http.js";
import { VERSION, DEFAULT_BASE_URL } from "../version.js";
import { bool, list, parseArgs, positiveInteger, positiveNumber, str, UsageError, type FlagSpec, type Parsed } from "./args.js";
import { day, json, percent, short, table } from "./format.js";
import { approveInBrowser } from "./login.js";
import { isCommand, RESOURCES, type Command, type Context } from "./resources.js";
import { serve } from "./serve.js";

export const EXIT_OK = 0;
export const EXIT_EVALUATION = 1;
export const EXIT_USAGE = 2;
export const EXIT_API = 3;

export interface CliIO {
  stdout: (text: string) => void;
  stderr: (text: string) => void;
  env: Record<string, string | undefined>;
  /** Reads a secret without echoing it (`login --api-key -`). */
  readSecret: (prompt: string) => Promise<string>;
  /** The standard input whole (`api --data -`). */
  readInput?: () => Promise<Buffer>;
  /** A signal for a command that runs until the person stops it. */
  untilStopped?: () => AbortSignal;
  /** Opens a page in the person's browser, when there is one. */
  openUrl?: (url: string) => void;
  sleep: (ms: number) => Promise<void>;
  /** For tests: replaces the HTTP transport. */
  transport?: Transport;
}

const COMMON: Record<string, FlagSpec> = {
  "api-key": { value: true },
  "base-url": { value: true },
  help: { alias: "h" },
};

const HELP = `caudals ${VERSION}: the Caudals command line

Usage: caudals <command> [options]

Commands:
  login                                       Approve this computer in the browser and save its key
  login --api-key KEY                         Save a key you already have (- asks for it, hidden)
  logout                                      Remove the saved key
  agents [list] [--json]                      List agents
  versions list --agent A [--json]            List the versions of an agent
  release --agent A --version N [--check] [--json]
                                              Put a version live, if it meets its conditions
  rules list --agent A [--json]               List the rules of an agent
  documents list [--agent A] [--json]         List the documents your agents answer from
  metrics list [--json]                       List metrics
  datasets list [--agent A] [--json]          List datasets
  datasets pull <dataset> [--version N] [-o file.jsonl] [--agent A]
                                              Write a dataset version as JSON Lines
  datasets push <dataset> <file.jsonl> -m <message> [--agent A] [--create]
                                              Publish a file as the dataset's next version
  eval run --agent A --dataset D [--dataset-version N] [--agent-version V]
           [--metric KEY]... [--name NAME] [--wait] [--min-pass-rate R]
           [--timeout S] [--json]             Start an evaluation; wait for it with --wait or --min-pass-rate
  traces tail --agent A [--environment E] [--interval S] [--json]
                                              Follow new traces
  run ...                                     The same as eval run
  evaluations list [--agent A] [--json]       List evaluations
  results <evaluation-id> [--json] [--failed] Show an evaluation and its per-case verdicts
  topics list --agent A [--json]              List what people ask an agent about
  users list --agent A [--json]               List the people who write to an agent
  questions list --agent A [--json]           List the questions asked of the conversations
  issues list [--agent A] [--open | --status open|resolved|ignored] [--json]
                                              List issues
  issues get|close|reopen <issue> [--agent A] [--json]
                                              An issue is its id, or its number with --agent
  alerts list --agent A [--json]              List the alerts of an agent
  automations list --agent A [--json]         List the automations of an agent
  dashboards list [--agent A] [--json]        List dashboards
  serve <file> [--agent A] [--name COMPUTER] [--at-once N]
                                              Run your functions from the playground: playground() in the file
  api <method> <path> [-d JSON|@file|-] [-q name=value]... [--file F] [--all]
                                              Call any endpoint of the API and print its answer

<dataset> is a dataset id, or a dataset name with --agent.

Every command takes:
  --api-key KEY     Default CAUDALS_API_KEY, then the key saved by \`caudals login\`
  --base-url URL    Default CAUDALS_BASE_URL, then ${DEFAULT_BASE_URL}

Exit codes: 0 success, 1 an evaluation under --min-pass-rate, failed or cancelled,
or a version that does not meet its conditions, 2 a usage error, 3 an API, authentication or network error.
`;

class CommandContext implements Context {
  constructor(
    readonly io: CliIO,
    readonly parsed: Parsed,
  ) {}

  client(): CaudalsClient {
    const creds = resolveCredentials({ apiKey: str(this.parsed, "api-key"), baseUrl: str(this.parsed, "base-url") }, this.io.env);
    if (!creds.apiKey) {
      throw new CaudalsError("No API key: run `caudals login`, set CAUDALS_API_KEY, or pass --api-key.");
    }
    return new CaudalsClient({
      apiKey: creds.apiKey,
      baseUrl: creds.baseUrl,
      transport: this.io.transport,
      retry: { sleep: this.io.sleep },
    });
  }

  out(text: string): void {
    this.io.stdout(text);
  }

  err(text: string): void {
    this.io.stderr(text.endsWith("\n") ? text : `${text}\n`);
  }

  get asJson(): boolean {
    return bool(this.parsed, "json");
  }

  async readInput(): Promise<Buffer> {
    return this.io.readInput ? this.io.readInput() : Buffer.alloc(0);
  }

  sleep = (ms: number): Promise<void> => this.io.sleep(ms);

  untilStopped(): AbortSignal {
    return this.io.untilStopped?.() ?? new AbortController().signal;
  }
}

function parse(argv: string[], spec: Record<string, FlagSpec>): Parsed {
  return parseArgs(argv, { ...COMMON, ...spec });
}

function noExtra(parsed: Parsed, count: number, usage: string): void {
  if (parsed.positionals.length > count) throw new UsageError(`unexpected argument "${parsed.positionals[count]}". Usage: ${usage}`);
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

async function login(argv: string[], io: CliIO): Promise<number> {
  const parsed = parse(argv, {});
  noExtra(parsed, 0, "caudals login [--api-key KEY]");
  const path = configFilePath(io.env);
  const saved = readConfigFile(path);
  const baseUrl = resolveCredentials({ apiKey: "-", baseUrl: str(parsed, "base-url") }, io.env).baseUrl;
  let key = str(parsed, "api-key");
  let organization: string;
  if (key === undefined) {
    ({ apiKey: key, organization } = await approveInBrowser(io, baseUrl));
  } else {
    if (key === "-") key = (await io.readSecret("Caudals API key: ")).trim();
    if (!key) throw new UsageError("no API key given");
    const me = await new CaudalsClient({ apiKey: key, baseUrl, transport: io.transport, retry: { sleep: io.sleep } }).me();
    organization = me.organization?.name ?? "Caudals";
  }
  const config = { ...saved, api_key: key } as Record<string, unknown>;
  if (baseUrl !== DEFAULT_BASE_URL) config.base_url = baseUrl;
  else delete config.base_url;
  writeConfigFile(config, path);
  io.stdout(`Connected to ${organization}. The key is saved in ${path}\n`);
  if (io.env.CAUDALS_API_KEY && io.env.CAUDALS_API_KEY !== key) io.stderr("CAUDALS_API_KEY is set, and it wins over the saved key.\n");
  return EXIT_OK;
}

async function logout(argv: string[], io: CliIO): Promise<number> {
  const parsed = parse(argv, {});
  noExtra(parsed, 0, "caudals logout");
  const path = configFilePath(io.env);
  const removed = deleteConfigKey("api_key", path);
  io.stdout(removed ? `Removed the saved key from ${path}\n` : "No saved key.\n");
  return EXIT_OK;
}

async function agents(argv: string[], io: CliIO): Promise<number> {
  const ctx = new CommandContext(io, parse(argv, { json: {} }));
  if (ctx.parsed.positionals[0] === "list") ctx.parsed.positionals.shift();
  noExtra(ctx.parsed, 0, "caudals agents [list] [--json]");
  const list = await ctx.client().listAgents();
  if (ctx.asJson) {
    ctx.out(json(list));
    return EXIT_OK;
  }
  if (list.length === 0) {
    ctx.err("No agents yet.");
    return EXIT_OK;
  }
  ctx.out(
    table(
      ["SLUG", "NAME", "STATUS", "PASS RATE", "LAST EVALUATION"],
      list.map((a) => [a.slug, a.name, a.status, percent(a.pass_rate), day(a.last_evaluation_at)]),
    ),
  );
  return EXIT_OK;
}

async function datasets(argv: string[], io: CliIO): Promise<number> {
  const [sub, ...rest] = argv;
  if (sub === "list") return datasetsList(rest, io);
  if (sub === "pull") return datasetsPull(rest, io);
  if (sub === "push") return datasetsPush(rest, io);
  if (sub === undefined || sub === "--help" || sub === "-h") {
    io.stdout(HELP);
    return sub === undefined ? EXIT_USAGE : EXIT_OK;
  }
  throw new UsageError(`unknown command "datasets ${sub}"; use list, pull or push`);
}

async function datasetsList(argv: string[], io: CliIO): Promise<number> {
  const ctx = new CommandContext(io, parse(argv, { agent: { value: true }, json: {} }));
  noExtra(ctx.parsed, 0, "caudals datasets list [--agent A] [--json]");
  const list = await ctx.client().listDatasets(str(ctx.parsed, "agent"));
  if (ctx.asJson) {
    ctx.out(json(list));
    return EXIT_OK;
  }
  if (list.length === 0) {
    ctx.err("No datasets yet.");
    return EXIT_OK;
  }
  ctx.out(table(["ID", "NAME", "VERSION", "CASES", "UPDATED"], list.map((d) => [d.id, d.name, d.latest_version, d.case_count, day(d.updated_at)])));
  return EXIT_OK;
}

async function datasetsPull(argv: string[], io: CliIO): Promise<number> {
  const ctx = new CommandContext(io, parse(argv, { version: { value: true }, output: { value: true, alias: "o" }, agent: { value: true } }));
  const usage = "caudals datasets pull <dataset> [--version N] [-o file.jsonl] [--agent A]";
  const [datasetArg] = ctx.parsed.positionals;
  if (!datasetArg) throw new UsageError(`missing <dataset>. Usage: ${usage}`);
  noExtra(ctx.parsed, 1, usage);
  const version = positiveInteger(str(ctx.parsed, "version"), "version");
  const client = ctx.client();
  const dataset = await client.resolveDataset(datasetArg, str(ctx.parsed, "agent"));
  const cases = await client.listCases(dataset.id, version ?? "latest");
  const body = cases.map((c) => JSON.stringify(c)).join("\n") + (cases.length > 0 ? "\n" : "");
  const output = str(ctx.parsed, "output");
  const label = `${dataset.name} v${version ?? dataset.latest_version ?? "latest"}`;
  if (output && output !== "-") {
    try {
      writeFileSync(output, body);
    } catch (err) {
      throw new UsageError(`cannot write ${output}: ${err instanceof Error ? err.message : String(err)}`);
    }
    ctx.err(`Wrote ${cases.length} cases of ${label} to ${output}`);
  } else {
    ctx.out(body);
    ctx.err(`Wrote ${cases.length} cases of ${label}`);
  }
  return EXIT_OK;
}

function readJsonl(file: string): unknown[] {
  if (!existsSync(file)) throw new UsageError(`no such file: ${file}`);
  let text: string;
  try {
    text = readFileSync(file, "utf8");
  } catch (err) {
    throw new UsageError(`cannot read ${file}: ${err instanceof Error ? err.message : String(err)}`);
  }
  // Some editors of Windows start the file with a mark that is not JSON.
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/);
  const out: unknown[] = [];
  lines.forEach((line, index) => {
    if (!line.trim()) return;
    try {
      out.push(JSON.parse(line));
    } catch {
      throw new UsageError(`${file}:${index + 1} is not valid JSON`);
    }
  });
  return out;
}

async function datasetsPush(argv: string[], io: CliIO): Promise<number> {
  const ctx = new CommandContext(io, parse(argv, { message: { value: true, alias: "m" }, agent: { value: true }, create: {} }));
  const usage = "caudals datasets push <dataset> <file.jsonl> -m <message> [--agent A] [--create]";
  const [datasetArg, file] = ctx.parsed.positionals;
  if (!datasetArg || !file) throw new UsageError(`missing ${datasetArg ? "<file.jsonl>" : "<dataset>"}. Usage: ${usage}`);
  noExtra(ctx.parsed, 2, usage);
  const message = str(ctx.parsed, "message");
  if (!message) throw new UsageError(`missing -m <message>. Usage: ${usage}`);
  const cases = readJsonl(file);
  if (cases.length === 0) throw new UsageError(`${file} holds no cases`);
  const agent = str(ctx.parsed, "agent");
  const client = ctx.client();
  let datasetId: string | undefined;
  let datasetName = datasetArg;
  try {
    const dataset = await client.resolveDataset(datasetArg, agent);
    datasetId = dataset.id;
    datasetName = dataset.name;
  } catch (err) {
    if (!(err instanceof CaudalsAPIError && err.status === 404 && bool(ctx.parsed, "create"))) throw err;
  }
  if (!datasetId) {
    if (!agent) throw new UsageError("--create needs --agent");
    const created = await client.createDataset({ agent, name: datasetArg, cases });
    ctx.out(`Created ${created.name ?? datasetArg} (${created.id}) with ${cases.length} cases as version ${created.latest_version ?? 1}.\n`);
    return EXIT_OK;
  }
  const published = await client.publishDatasetVersion(datasetId, { cases, message });
  const version = published.version ?? published.number ?? published.latest_version;
  if (published.unchanged) {
    ctx.out(`Nothing changed: ${datasetName} is still version ${String(version)}.\n`);
    return EXIT_OK;
  }
  ctx.out(`Published ${datasetName}${version !== undefined ? ` version ${String(version)}` : ""} with ${cases.length} cases.\n`);
  return EXIT_OK;
}

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

function evaluationSummary(e: Evaluation): string {
  const lines = [
    `Evaluation ${e.id}: ${e.status}`,
    `Pass rate:  ${percent(e.pass_rate)}`,
  ];
  if (e.counts) {
    const c = e.counts;
    lines.push(`Cases:      ${c.passed} passed, ${c.partial} partial, ${c.failed} failed, ${c.errors} errors, ${c.total} scored`);
  }
  if (e.by_risk && Object.keys(e.by_risk).length > 0) {
    lines.push(`By risk:    ${Object.entries(e.by_risk).map(([k, v]) => `${k} ${percent(v)}`).join(", ")}`);
  }
  if (e.url) lines.push(`Report:     ${e.url}`);
  return lines.join("\n") + "\n";
}

async function evalCommand(argv: string[], io: CliIO): Promise<number> {
  const [sub, ...rest] = argv;
  if (sub !== "run") {
    if (sub === undefined) {
      io.stdout(HELP);
      return EXIT_USAGE;
    }
    throw new UsageError(`unknown command "eval ${sub}"; use eval run`);
  }
  const ctx = new CommandContext(
    io,
    parse(rest, {
      agent: { value: true },
      dataset: { value: true },
      "dataset-version": { value: true },
      "agent-version": { value: true },
      metric: { value: true, multiple: true },
      name: { value: true },
      wait: {},
      "min-pass-rate": { value: true },
      timeout: { value: true },
      json: {},
    }),
  );
  const usage = "caudals eval run --agent A --dataset D [options]";
  noExtra(ctx.parsed, 0, usage);
  const agent = str(ctx.parsed, "agent");
  const datasetArg = str(ctx.parsed, "dataset");
  if (!agent) throw new UsageError(`missing --agent. Usage: ${usage}`);
  if (!datasetArg) throw new UsageError(`missing --dataset. Usage: ${usage}`);
  const datasetVersion = positiveInteger(str(ctx.parsed, "dataset-version"), "dataset-version");
  const minRaw = str(ctx.parsed, "min-pass-rate");
  let minPassRate: number | undefined;
  if (minRaw !== undefined) {
    minPassRate = Number(minRaw);
    if (!Number.isFinite(minPassRate) || minPassRate < 0 || minPassRate > 1) throw new UsageError("--min-pass-rate must be between 0 and 1, such as 0.8");
  }
  const timeoutS = positiveNumber(str(ctx.parsed, "timeout"), "timeout") ?? 3600;
  const intervalS = 5;
  const agentVersion = str(ctx.parsed, "agent-version");
  const client = ctx.client();
  const dataset = await client.resolveDataset(datasetArg, agent);
  const metrics = list(ctx.parsed, "metric");
  let evaluation = await client.createEvaluation({
    agent,
    dataset: dataset.id,
    dataset_version: datasetVersion,
    agent_version: agentVersion === undefined ? undefined : /^\d+$/.test(agentVersion) ? Number(agentVersion) : agentVersion,
    metrics: metrics.length > 0 ? metrics : undefined,
    name: str(ctx.parsed, "name"),
    mode: "remote",
  });
  ctx.err(`Started evaluation ${evaluation.id} of ${agent} on ${dataset.name}${evaluation.url ? `: ${evaluation.url}` : ""}`);
  const wait = bool(ctx.parsed, "wait") || minPassRate !== undefined;
  if (!wait) {
    ctx.out(ctx.asJson ? json(evaluation) : `${evaluation.id}\n`);
    return EXIT_OK;
  }
  const deadline = Date.now() + timeoutS * 1000;
  let lastStatus = evaluation.status;
  while (!TERMINAL.has(evaluation.status)) {
    if (Date.now() >= deadline) {
      ctx.err(`Evaluation ${evaluation.id} is still ${evaluation.status} after ${timeoutS} s.`);
      if (ctx.asJson) ctx.out(json(evaluation));
      return EXIT_EVALUATION;
    }
    await io.sleep(intervalS * 1000);
    evaluation = await client.getEvaluation(evaluation.id);
    if (evaluation.status !== lastStatus) {
      ctx.err(`${evaluation.status}…`);
      lastStatus = evaluation.status;
    }
  }
  ctx.out(ctx.asJson ? json(evaluation) : evaluationSummary(evaluation));
  if (evaluation.status !== "completed") {
    ctx.err(`Evaluation ${evaluation.id} ended ${evaluation.status}.`);
    return EXIT_EVALUATION;
  }
  if (minPassRate !== undefined) {
    const rate = typeof evaluation.pass_rate === "number" ? evaluation.pass_rate : null;
    if (rate === null || rate < minPassRate) {
      ctx.err(`Pass rate ${percent(rate)} is under the bar of ${percent(minPassRate)}.`);
      return EXIT_EVALUATION;
    }
    ctx.err(`Pass rate ${percent(rate)} meets the bar of ${percent(minPassRate)}.`);
  }
  return EXIT_OK;
}

function traceLine(t: TraceSummary): string {
  return [t.started_at, t.environment ?? "-", t.status ?? "ok", t.session_id ?? "-", t.name ?? "-", short(t.input, 50), "→", short(t.output, 50)].join("  ") + "\n";
}

async function traces(argv: string[], io: CliIO): Promise<number> {
  const [sub, ...rest] = argv;
  if (sub !== "tail") {
    if (sub === undefined) {
      io.stdout(HELP);
      return EXIT_USAGE;
    }
    throw new UsageError(`unknown command "traces ${sub}"; use traces tail`);
  }
  const ctx = new CommandContext(
    io,
    parse(rest, { agent: { value: true }, environment: { value: true }, interval: { value: true }, json: {}, "max-polls": { value: true } }),
  );
  noExtra(ctx.parsed, 0, "caudals traces tail --agent A [--environment E] [--interval S] [--json]");
  const agent = str(ctx.parsed, "agent");
  if (!agent) throw new UsageError("missing --agent. Usage: caudals traces tail --agent A [--environment E] [--interval S] [--json]");
  const environment = str(ctx.parsed, "environment");
  const intervalS = positiveNumber(str(ctx.parsed, "interval"), "interval") ?? 2;
  const maxPolls = positiveInteger(str(ctx.parsed, "max-polls"), "max-polls");
  const client = ctx.client();
  const seen = new Set<string>();
  const print = (t: TraceSummary) => {
    if (seen.has(t.id)) return;
    seen.add(t.id);
    // The oldest leave first: the ones at the edge of the next page must still be known.
    if (seen.size > 5_000) seen.delete(seen.values().next().value as string);
    ctx.out(ctx.asJson ? `${JSON.stringify(t)}\n` : traceLine(t));
  };
  // First the latest few traces, oldest first, then everything newer as it arrives.
  const first = await client.listTraces({ agent, environment, order: "desc", limit: 10 });
  const recent = [...(first.data ?? [])].reverse();
  recent.forEach(print);
  let since = recent.length > 0 ? recent[recent.length - 1].started_at : new Date().toISOString();
  if (!ctx.asJson) ctx.err(`Following traces of ${agent}${environment ? ` in ${environment}` : ""}. Press Ctrl-C to stop.`);
  for (let poll = 1; maxPolls === undefined || poll <= maxPolls; poll++) {
    await io.sleep(intervalS * 1000);
    let cursor: string | undefined;
    do {
      const page = await client.listTraces({ agent, environment, order: "asc", since, cursor, limit: 200 });
      for (const t of page.data ?? []) {
        print(t);
        if (t.started_at > since) since = t.started_at;
      }
      cursor = page.next_cursor ?? undefined;
    } while (cursor);
  }
  return EXIT_OK;
}

function scoreCell(r: EvaluationResult): string {
  const error = r.error as { message?: unknown } | string | null | undefined;
  if (r.verdict === "error" && error) return short(typeof error === "string" ? error : (error.message ?? error), 70);
  return (r.scores ?? []).map((s) => `${s.metric} ${s.passed === true ? "pass" : s.passed === false ? "fail" : "-"}`).join(", ");
}

async function results(argv: string[], io: CliIO): Promise<number> {
  const ctx = new CommandContext(io, parse(argv, { json: {}, failed: {} }));
  const usage = "caudals results <evaluation-id> [--json] [--failed]";
  const [id] = ctx.parsed.positionals;
  if (!id) throw new UsageError(`missing <evaluation-id>. Usage: ${usage}`);
  noExtra(ctx.parsed, 1, usage);
  const client = ctx.client();
  const evaluation = await client.getEvaluation(id);
  let rows = await client.listResults(id);
  if (bool(ctx.parsed, "failed")) rows = rows.filter((r) => r.verdict === "fail" || r.verdict === "partial" || r.verdict === "error");
  if (ctx.asJson) {
    ctx.out(json({ evaluation, results: rows }));
    return EXIT_OK;
  }
  ctx.out(evaluationSummary(evaluation));
  ctx.out("\n");
  if (rows.length === 0) {
    ctx.out(bool(ctx.parsed, "failed") ? "No failed cases.\n" : "No results.\n");
    return EXIT_OK;
  }
  ctx.out(table(["CASE", "VERDICT", "SCORES", "TRACE"], rows.map((r) => [r.case_key ?? r.case_id, r.verdict, scoreCell(r), r.trace_id ?? null])));
  return EXIT_OK;
}

// ---------------------------------------------------------------------------
// Entry
// ---------------------------------------------------------------------------

const COMMANDS: Record<string, (argv: string[], io: CliIO) => Promise<number>> = {
  login,
  logout,
  agents,
  datasets,
  eval: evalCommand,
  run: (argv, io) => evalCommand(["run", ...argv], io),
  traces,
  results,
};

/** The command a line names, with what is left of it, or undefined when there is none. */
function resourceCommand(name: string, rest: string[]): { command: Command; argv: string[] } | undefined {
  const found = Object.hasOwn(RESOURCES, name) ? RESOURCES[name] : undefined;
  if (!found) return undefined;
  if (isCommand(found)) return { command: found, argv: rest };
  const [action, ...argv] = rest;
  const actions = Object.keys(found).join(", ");
  if (action === undefined) throw new UsageError(`say what to do with ${name}: ${actions}`);
  if (!Object.hasOwn(found, action)) throw new UsageError(`unknown command "${name} ${action}"; use ${actions}`);
  return { command: found[action], argv };
}

async function runResource(command: Command, argv: string[], io: CliIO): Promise<number> {
  const ctx = new CommandContext(io, parse(argv, command.flags));
  noExtra(ctx.parsed, command.takes, command.usage);
  return command.run(ctx);
}

function describe(err: unknown): string {
  if (err instanceof CaudalsAPIError) {
    if (err.status === 401) return `The API key was refused (401 ${err.code}). Run \`caudals login\` or check CAUDALS_API_KEY.`;
    if (err.status === 403) return `The API key may not do this (403 ${err.code}): ${err.message}`;
    return `${err.message}${err.requestId ? ` (request ${err.requestId})` : ""}`;
  }
  if (err instanceof Error) return err.message;
  return String(err);
}

/** Runs the CLI and returns its exit code. Never throws. */
export async function runCli(argv: string[], io: CliIO): Promise<number> {
  const [command, ...rest] = argv;
  if (command === undefined || command === "--help" || command === "-h" || command === "help") {
    io.stdout(HELP);
    return command === undefined ? EXIT_USAGE : EXIT_OK;
  }
  if (command === "--version" || command === "-V" || command === "version") {
    io.stdout(`${VERSION}\n`);
    return EXIT_OK;
  }
  const handler = Object.hasOwn(COMMANDS, command) ? COMMANDS[command] : undefined;
  if (!handler && command !== "serve" && !Object.hasOwn(RESOURCES, command)) {
    io.stderr(`caudals: unknown command "${command}". Run \`caudals --help\` for the list.\n`);
    return EXIT_USAGE;
  }
  if (rest.includes("--help") || rest.includes("-h")) {
    io.stdout(HELP);
    return EXIT_OK;
  }
  try {
    if (handler) return await handler(rest, io);
    const resource = command === "serve" ? { command: serve, argv: rest } : resourceCommand(command, rest);
    return resource ? await runResource(resource.command, resource.argv, io) : EXIT_USAGE;
  } catch (err) {
    if (err instanceof UsageError) {
      io.stderr(`caudals: ${err.message}\n`);
      return EXIT_USAGE;
    }
    io.stderr(`caudals: ${describe(err)}\n`);
    return EXIT_API;
  }
}
