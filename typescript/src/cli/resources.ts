/** `caudals <thing> list`, `caudals issues`, `caudals release`, and `caudals api`, which reaches everything else of the API. */
import { readFileSync } from "node:fs";
import { extname } from "node:path";
import type { CaudalsClient } from "../client.js";
import { CaudalsAPIError } from "../errors.js";
import { bool, list, str, UsageError, type FlagSpec, type Parsed } from "./args.js";
import { json, percent, short, table } from "./format.js";

type Thing = Record<string, any>;
type Cell = string | number | null | undefined;

/** What a command needs of the command line around it. */
export interface Context {
  parsed: Parsed;
  client(): CaudalsClient;
  out(text: string): void;
  err(text: string): void;
  asJson: boolean;
  readInput(): Promise<Buffer>;
  sleep(ms: number): Promise<void>;
  /** Aborted when the person stops the command. */
  untilStopped(): AbortSignal;
}

export interface Command {
  usage: string;
  flags: Record<string, FlagSpec>;
  /** How many arguments it takes at most. */
  takes: number;
  run(ctx: Context): Promise<number>;
}

interface Listing {
  /** With {agent} when --agent is required. */
  path: string;
  headers: string[];
  row(thing: Thing): Cell[];
}

const day = (value: unknown): string => (typeof value === "string" ? value.slice(0, 10) : "");
const agentOf = (thing: Thing): string => thing.agent?.slug ?? "";
const segment = encodeURIComponent;

export const LISTINGS: Record<string, Listing> = {
  evaluations: {
    path: "/v1/evaluations",
    headers: ["ID", "NAME", "STATUS", "PASS RATE", "STARTED"],
    row: (e) => [e.id, short(e.name, 50), e.status, percent(e.pass_rate), day(e.created_at)],
  },
  issues: {
    path: "/v1/issues",
    headers: ["NUMBER", "AGENT", "SEVERITY", "TIMES", "TITLE"],
    row: (i) => [i.number, agentOf(i), i.severity, i.times, short(i.title, 80)],
  },
  versions: {
    path: "/v1/agents/{agent}/versions",
    headers: ["VERSION", "LABELS", "SAVED", "MESSAGE"],
    row: (v) => [v.number, (v.labels ?? []).join(", "), day(v.created_at), short(v.message, 60)],
  },
  rules: {
    path: "/v1/agents/{agent}/rules",
    headers: ["RULE", "RISK", "CRITICAL", "TITLE"],
    row: (r) => [r.key, r.risk, r.critical ? "yes" : "", short(r.title, 80)],
  },
  documents: {
    path: "/v1/documents",
    headers: ["ID", "NAME", "STATUS", "UPDATED"],
    row: (d) => [d.id, short(d.name, 60), d.status, day(d.updated_at)],
  },
  metrics: {
    path: "/v1/metrics",
    headers: ["KEY", "NAME", "JUDGED BY", "RISK", "FROM"],
    row: (m) => [m.key, short(m.name, 50), m.type, m.risk, m.own ? "you" : "Caudals"],
  },
  topics: {
    path: "/v1/agents/{agent}/topics",
    headers: ["TOPIC", "CONVERSATIONS", "BEFORE", "THEME"],
    row: (t) => [short(t.name, 50), t.conversations, t.before, t.theme],
  },
  users: {
    path: "/v1/agents/{agent}/users",
    headers: ["USER", "CONVERSATIONS", "MOOD", "LAST"],
    row: (u) => [u.id, u.conversations, u.mood, day(u.last_at)],
  },
  questions: {
    path: "/v1/agents/{agent}/questions",
    headers: ["NUMBER", "STATUS", "YES", "NO", "UNCLEAR", "QUESTION"],
    row: (q) => [q.number, q.status, q.yes, q.no, q.unclear, short(q.ask, 80)],
  },
  alerts: {
    path: "/v1/agents/{agent}/alerts",
    headers: ["ID", "STATE", "NAME", "WHEN"],
    row: (a) => [a.id, a.firing ? "firing" : a.enabled ? "on" : "off", short(a.name, 50), short(a.says, 80)],
  },
  automations: {
    path: "/v1/agents/{agent}/automations",
    headers: ["NUMBER", "STATE", "NAME"],
    row: (a) => [a.number, a.enabled ? "on" : "off", short(a.name, 80)],
  },
  dashboards: {
    path: "/v1/dashboards",
    headers: ["NUMBER", "NAME", "AGENT", "ADDRESS"],
    row: (d) => [d.number, short(d.name, 50), agentOf(d) || "all", d.url],
  },
};

const STATUSES = ["open", "resolved", "ignored"];

function listCommand(name: string, listing: Listing): Command {
  const needsAgent = listing.path.includes("{agent}");
  const issues = name === "issues";
  const usage = `caudals ${name} list ${needsAgent ? "--agent A" : "[--agent A]"}${issues ? " [--open | --status open|resolved|ignored]" : ""} [--json]`;
  return {
    usage,
    takes: 0,
    flags: { agent: { value: true }, json: {}, ...(issues ? { status: { value: true }, open: {} } : {}) },
    async run(ctx) {
      const agent = str(ctx.parsed, "agent");
      if (needsAgent && !agent) throw new UsageError(`missing --agent. Usage: ${usage}`);
      const status = str(ctx.parsed, "status") ?? "open";
      if (!STATUSES.includes(status)) throw new UsageError(`--status is ${STATUSES.join(", ")}`);
      if (bool(ctx.parsed, "open") && status !== "open") throw new UsageError("--open and --status say different things");
      const rows = await ctx
        .client()
        .listAll<Thing>(listing.path.replace("{agent}", segment(agent ?? "")), { ...(needsAgent ? {} : { agent }), ...(issues ? { status } : {}) });
      if (ctx.asJson) ctx.out(json(rows));
      else if (rows.length > 0) ctx.out(table(listing.headers, rows.map(listing.row)));
      else ctx.err(`No ${name}.`);
      return 0;
    },
  };
}

/** By its id, or by the number it has in its agent. */
async function findIssue(client: CaudalsClient, ref: string, agent: string | undefined): Promise<Thing> {
  if (/^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(ref)) return client.request("GET", `/v1/issues/${ref}`);
  const number = ref.replace(/^#/, "");
  if (!/^\d+$/.test(number)) throw new UsageError("An issue is its id, or its number with --agent");
  if (!agent) throw new UsageError("Say the agent too: --agent. Numbers repeat from one agent to another");
  const found = await client.request<{ data?: Thing[] }>("GET", "/v1/issues", { query: { agent, number } });
  if (!found?.data?.length) throw new CaudalsAPIError(`Issue ${number} not found`, 404, "not_found", []);
  return client.request("GET", `/v1/issues/${String(found.data[0].id)}`);
}

function issueCommand(action: "get" | "close" | "reopen"): Command {
  const usage = `caudals issues ${action} <issue> [--agent A] [--json]`;
  return {
    usage,
    takes: 1,
    flags: { agent: { value: true }, json: {} },
    async run(ctx) {
      const [ref] = ctx.parsed.positionals;
      if (!ref) throw new UsageError(`missing <issue>. Usage: ${usage}`);
      const client = ctx.client();
      const issue = await findIssue(client, ref, str(ctx.parsed, "agent"));
      if (action !== "get") {
        const changed = await client.request<Thing>("PATCH", `/v1/issues/${String(issue.id)}`, { body: { status: action === "close" ? "resolved" : "open" } });
        if (ctx.asJson) ctx.out(json(changed));
        else ctx.err(`${action === "close" ? "Closed" : "Open again"}: ${String(changed.title)}`);
        return 0;
      }
      if (ctx.asJson) {
        ctx.out(json(issue));
        return 0;
      }
      const lines = [
        `${agentOf(issue)} #${issue.number}: ${issue.title}`,
        `${issue.status}, ${issue.severity}, seen ${issue.times === 1 ? "once" : `${issue.times} times`}, last on ${day(issue.last_seen_at)}`,
        ...[["", issue.description], ["Cause: ", issue.cause], ["Suggested fix: ", issue.suggested_fix], ["", issue.url]].filter(([, text]) => text).map(([name, text]) => `\n${name}${text}`),
      ];
      ctx.out(`${lines.join("\n")}\n`);
      return 0;
    },
  };
}

const RELEASE_USAGE = "caudals release --agent A --version N [--check] [--json]";
const release: Command = {
  usage: RELEASE_USAGE,
  takes: 0,
  flags: { agent: { value: true }, version: { value: true }, check: {}, json: {} },
  async run(ctx) {
    const agent = str(ctx.parsed, "agent");
    const wanted = str(ctx.parsed, "version");
    if (!agent || !wanted) throw new UsageError(`missing --${agent ? "version" : "agent"}. Usage: ${RELEASE_USAGE}`);
    const client = ctx.client();
    const base = `/v1/agents/${segment(agent)}`;
    const answer = await client.request<Thing>("GET", `${base}/versions/${segment(wanted)}/release`);
    const ready = answer.ready === true;
    const live = ready && !bool(ctx.parsed, "check");
    if (live) await client.request("PUT", `${base}/labels/production`, { body: { version: answer.version } });
    if (ctx.asJson) {
      ctx.out(json({ ...answer, released: live }));
    } else {
      for (const c of (answer.conditions ?? []) as Thing[]) ctx.out(`${String(c.state).padEnd(7)}  ${c.name}: ${c.says}\n`);
      ctx.out(`Version ${answer.version} ${live ? "is live" : ready ? "can go live" : "cannot go live yet"}\n`);
    }
    return ready ? 0 : 1;
  },
};

const METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"];
const TYPES: Record<string, string> = {
  ".pdf": "application/pdf",
  ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  ".html": "text/html",
  ".htm": "text/html",
  ".md": "text/markdown",
  ".csv": "text/csv",
  ".txt": "text/plain",
};

function readFile(path: string): Buffer {
  try {
    return readFileSync(path);
  } catch (err) {
    throw new UsageError(`cannot read ${path}: ${err instanceof Error ? err.message : String(err)}`);
  }
}

const API_USAGE = "caudals api <method> <path> [-d JSON|@file|-] [-q name=value]... [--file F] [--all]";
const api: Command = {
  usage: API_USAGE,
  takes: 2,
  flags: { data: { value: true, alias: "d" }, query: { value: true, multiple: true, alias: "q" }, file: { value: true }, all: {} },
  async run(ctx) {
    const [given, where] = ctx.parsed.positionals;
    if (!given || !where) throw new UsageError(`missing ${given ? "<path>" : "<method>"}. Usage: ${API_USAGE}`);
    const method = given.toUpperCase();
    if (!METHODS.includes(method)) throw new UsageError(`${given} is not a method; use ${METHODS.join(", ")}`);
    let path = `/${where.replace(/^\/+/, "")}`;
    if (path !== "/v1" && !path.startsWith("/v1/")) path = `/v1${path}`;
    const query = new URLSearchParams();
    for (const pair of list(ctx.parsed, "query")) {
      const at = pair.indexOf("=");
      if (at < 1) throw new UsageError("--query is name=value, such as --query status=open");
      query.append(pair.slice(0, at), pair.slice(at + 1));
    }
    const asked = query.toString();
    if (asked) path += `${path.includes("?") ? "&" : "?"}${asked}`;
    const data = str(ctx.parsed, "data");
    const file = str(ctx.parsed, "file");
    const all = bool(ctx.parsed, "all");
    if (data !== undefined && file) throw new UsageError("send --data or --file, one of the two");
    if (method === "GET" && (data !== undefined || file)) throw new UsageError("GET sends nothing; use --query");
    if (all && method !== "GET") throw new UsageError("--all is for GET");
    let body: unknown;
    if (data !== undefined) {
      const text = data === "-" ? (await ctx.readInput()).toString("utf8") : data.startsWith("@") ? readFile(data.slice(1)).toString("utf8") : data;
      try {
        body = JSON.parse(text);
      } catch (err) {
        throw new UsageError(`--data is not valid JSON: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
    const content = file ? readFile(file) : undefined;
    const client = ctx.client();
    const answer = all
      ? { data: await client.listAll(path), next_cursor: null }
      : await client.request(method, path, { body, content, contentType: file && (TYPES[extname(file).toLowerCase()] ?? "application/octet-stream") });
    if (answer !== undefined) ctx.out(json(answer));
    return 0;
  },
};

/** By name, or by name and action: `issues list`. */
export const RESOURCES: Record<string, Command | Record<string, Command>> = {
  ...Object.fromEntries(Object.entries(LISTINGS).map(([name, listing]) => [name, { list: listCommand(name, listing) }])),
  issues: { list: listCommand("issues", LISTINGS.issues), get: issueCommand("get"), close: issueCommand("close"), reopen: issueCommand("reopen") },
  release,
  api,
};

export const isCommand = (found: Command | Record<string, Command>): found is Command => typeof found.run === "function";
