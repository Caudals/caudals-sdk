/**
 * A mock of the Caudals API built from the public API reference
 * (https://docs.caudals.com/api) and the shared fixtures in testdata/. It behaves the same way as the Python
 * suite's mock (tests/mock_api.py): change both.
 */
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";

type Json = Record<string, unknown>;

export interface Fixtures {
  valid_key_prefix: string;
  page_size_cap: number;
  me: Json;
  agents: Json[];
  metrics: Json[];
  datasets: Json[];
  dataset_cases: Record<string, Record<string, Json[]>>;
  evaluations: Json[];
  evaluation_results: Record<string, Json[]>;
  traces: Json[];
  /** Lists by their path. */
  lists: Record<string, Json[]>;
  /** One answer by method and path; null is 204. */
  answers: Record<string, Json | null>;
}

export function loadFixtures(): Fixtures {
  const path = fileURLToPath(new URL("../../testdata/fixtures.json", import.meta.url));
  return JSON.parse(readFileSync(path, "utf8")) as Fixtures;
}

export interface RecordedRequest {
  method: string;
  path: string;
  query: Record<string, string>;
  headers: Record<string, string>;
  /** The decoded JSON body, or the raw text when it is not JSON. */
  body: unknown;
  /** Bytes as sent, before gunzip. */
  rawLength: number;
}

interface Failure {
  status: number;
  retryAfter?: string;
}

interface EvaluationState {
  evaluation: Json;
  cases: Json[];
  results: Map<string, Json>;
  /** Reads left before the next status change. */
  pending: string[];
  remote: boolean;
}

export interface MockApi {
  url: string;
  fixtures: Fixtures;
  requests: RecordedRequest[];
  /** Accepted ingest events, in order of arrival. */
  events: Json[];
  /** OTLP bodies received at /otlp/v1/traces. */
  otlp: Json[];
  /** The next `times` requests to `path` answer `status` (with `Retry-After` when given). */
  failNext(path: string, status: number, options?: { retryAfter?: number | string; times?: number }): void;
  requestsTo(path: string, method?: string): RecordedRequest[];
  /** What the browser approval answers each time the command line asks. The last one repeats. */
  approvals: string[];
  /** What people ask in the playground, and what the programs said, by the id of the call. */
  questions: Json[];
  said: Map<string, Json>;
  /** Ingested objects of a type, merged by id as the API does. */
  stored(type: string): Map<string, Json>;
  reset(): void;
  close(): Promise<void>;
}

const REQUIRED: Record<string, string[]> = {
  session: ["id", "agent"],
  trace: ["id", "agent", "started_at"],
  span: ["id", "trace_id", "kind", "name", "started_at"],
  feedback: ["id", "trace_id"],
  agent_config: ["agent", "fingerprint"],
};

const MAX_BODY = 5 * 1024 * 1024;

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

export async function startMockApi(): Promise<MockApi> {
  const fixtures = loadFixtures();
  let requestCounter = 0;
  const requests: RecordedRequest[] = [];
  const events: Json[] = [];
  const otlp: Json[] = [];
  const failures = new Map<string, Failure[]>();
  const store = new Map<string, Map<string, Json>>();
  let datasets: Json[] = clone(fixtures.datasets);
  let datasetCases: Record<string, Record<string, Json[]>> = clone(fixtures.dataset_cases);
  const evaluations = new Map<string, EvaluationState>();
  const approvals: string[] = [];
  const questions: Json[] = [];
  const said = new Map<string, Json>();

  const resetState = () => {
    requests.length = 0;
    events.length = 0;
    otlp.length = 0;
    failures.clear();
    store.clear();
    datasets = clone(fixtures.datasets);
    datasetCases = clone(fixtures.dataset_cases);
    evaluations.clear();
    approvals.length = 0;
    questions.length = 0;
    said.clear();
    for (const e of fixtures.evaluations) {
      evaluations.set(String(e.id), {
        evaluation: clone(e),
        cases: [],
        results: new Map((fixtures.evaluation_results[String(e.id)] ?? []).map((r) => [String(r.case_id), clone(r)])),
        pending: [],
        remote: true,
      });
    }
  };
  resetState();

  const findAgent = (ref: unknown) => fixtures.agents.find((a) => a.id === ref || a.slug === ref);

  const send = (res: ServerResponse, status: number, body?: unknown, headers: Record<string, string> = {}) => {
    requestCounter += 1;
    res.statusCode = status;
    res.setHeader("x-request-id", `req_${requestCounter}`);
    for (const [k, v] of Object.entries(headers)) res.setHeader(k, v);
    if (body === undefined) {
      res.end();
      return;
    }
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify(body));
  };

  const error = (res: ServerResponse, status: number, code: string, message: string, details: unknown[] = [], headers?: Record<string, string>) =>
    send(res, status, { error: { code, message, details } }, headers);

  const page = (res: ServerResponse, items: unknown[], query: Record<string, string>) => {
    const requested = Number(query.limit ?? 50);
    const limit = Math.max(1, Math.min(Number.isFinite(requested) ? requested : 50, fixtures.page_size_cap));
    const offset = query.cursor ? Number(Buffer.from(query.cursor, "base64url").toString("utf8")) || 0 : 0;
    const data = items.slice(offset, offset + limit);
    const next = offset + limit < items.length ? Buffer.from(String(offset + limit), "utf8").toString("base64url") : null;
    send(res, 200, { data, next_cursor: next });
  };

  const casesOf = (datasetId: string, version: string | undefined): Json[] | undefined => {
    const versions = datasetCases[datasetId];
    if (!versions) return undefined;
    const dataset = datasets.find((d) => d.id === datasetId);
    const v = !version || version === "latest" ? String(dataset?.latest_version ?? "") : version;
    return versions[v];
  };

  const advance = (state: EvaluationState) => {
    const next = state.pending.shift();
    if (next) {
      state.evaluation.status = next;
      if (next === "running" && !state.evaluation.started_at) state.evaluation.started_at = new Date().toISOString();
      if (next === "completed") state.evaluation.completed_at = new Date().toISOString();
    }
  };

  const score = (state: EvaluationState) => {
    let passed = 0;
    let partial = 0;
    let failed = 0;
    let errors = 0;
    const results: Json[] = [];
    for (const c of state.cases) {
      const r = state.results.get(String(c.id));
      let verdict: string;
      const scores = Array.isArray(r?.scores) ? (r?.scores as Json[]) : [];
      if (!r) verdict = "not_scored";
      else if (r.error) verdict = "error";
      else if (scores.length === 0) verdict = "not_scored";
      else {
        const ok = scores.filter((s) => s.passed === true).length;
        verdict = ok === scores.length ? "pass" : ok === 0 ? "fail" : "partial";
      }
      if (verdict === "pass") passed++;
      else if (verdict === "partial") partial++;
      else if (verdict === "fail") failed++;
      else if (verdict === "error") errors++;
      results.push({
        case_id: c.id,
        case_key: c.key ?? null,
        verdict,
        scores,
        output: r?.output ?? null,
        latency_ms: r?.latency_ms ?? null,
        trace_id: r?.trace_id ?? null,
      });
    }
    const total = passed + partial + failed + errors;
    state.evaluation.counts = { passed, partial, failed, errors, total };
    state.evaluation.pass_rate = total > 0 ? passed / total : null;
    state.evaluation.by_risk = {};
    state.results = new Map(results.map((r) => [String(r.case_id), r]));
  };

  const merge = (type: string, id: string, event: Json) => {
    let byId = store.get(type);
    if (!byId) {
      byId = new Map();
      store.set(type, byId);
    }
    const current = byId.get(id) ?? {};
    for (const [k, v] of Object.entries(event)) if (v !== null && v !== undefined) current[k] = v;
    byId.set(id, current);
  };

  const handle = async (req: IncomingMessage, res: ServerResponse) => {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    const raw = Buffer.concat(chunks);
    const url = new URL(req.url ?? "/", "http://mock");
    const path = url.pathname;
    const query: Record<string, string> = {};
    url.searchParams.forEach((v, k) => (query[k] = v));
    const headers: Record<string, string> = {};
    for (const [k, v] of Object.entries(req.headers)) if (typeof v === "string") headers[k] = v;
    let decoded = raw;
    if (headers["content-encoding"] === "gzip" && raw.length > 0) {
      try {
        decoded = Buffer.from(gunzipSync(raw));
      } catch {
        requests.push({ method: req.method ?? "GET", path, query, headers, body: undefined, rawLength: raw.length });
        return error(res, 400, "invalid_request", "the body is not valid gzip");
      }
    }
    let body: unknown;
    const text = decoded.toString("utf8");
    if (text.length > 0) {
      try {
        body = JSON.parse(text);
      } catch {
        body = text;
      }
    }
    const method = req.method ?? "GET";
    requests.push({ method, path, query, headers, body, rawLength: raw.length });

    const queued = failures.get(path);
    if (queued && queued.length > 0) {
      const failure = queued.shift() as Failure;
      const extra: Record<string, string> = failure.retryAfter !== undefined ? { "Retry-After": failure.retryAfter } : {};
      const code = failure.status === 429 ? "rate_limited" : failure.status === 503 ? "unavailable" : failure.status >= 500 ? "internal" : "invalid_request";
      return error(res, failure.status, code, `injected ${failure.status}`, [], extra);
    }

    // Signing in through the browser needs no key.
    if (method === "POST" && path === "/v1/login") {
      const code = `HLVT-${2946 + requests.filter((r) => r.path === path).length - 1}`;
      return send(res, 201, { device_code: `device-${code}`, user_code: code, verification_url: `https://app.caudals.com/approve/${code}`, expires_in: 600, interval: 3 });
    }
    if (method === "POST" && path === "/v1/login/token") {
      const status = (approvals.length > 1 ? approvals.shift() : approvals[0]) ?? "pending";
      return send(res, 200, status === "approved" ? { status, api_key: TEST_KEY, organization: fixtures.me.organization } : { status });
    }

    const auth = headers.authorization?.startsWith("Bearer ") ? headers.authorization.slice(7) : headers["x-caudals-api-key"];
    if (!auth || !auth.startsWith(fixtures.valid_key_prefix)) return error(res, 401, "unauthenticated", "missing or unknown API key");
    if (decoded.length > MAX_BODY) return error(res, 413, "payload_too_large", "the body is over 5 MB");

    // Ingestion.
    if (method === "POST" && path === "/v1/ingest") {
      const envelope = body as Json | undefined;
      if (!envelope || typeof envelope !== "object" || !Array.isArray(envelope.events) || typeof envelope.sdk !== "object" || envelope.sdk === null) {
        return error(res, 400, "invalid_request", "the envelope needs sdk and events");
      }
      const list = envelope.events as unknown[];
      if (list.length > 1000) return error(res, 400, "invalid_request", "at most 1,000 events a request");
      const rejected: Json[] = [];
      list.forEach((item, index) => {
        const event = item as Json;
        const type = event && typeof event === "object" ? String(event.type) : "";
        const required = REQUIRED[type];
        if (!required) {
          rejected.push({ index, code: "invalid_event", message: `unknown event type ${type}` });
          return;
        }
        const missing = required.find((f) => event[f] === undefined || event[f] === null || event[f] === "");
        if (missing) {
          rejected.push({ index, code: "invalid_event", message: `${type}.${missing} is required` });
          return;
        }
        events.push(event);
        const id = type === "agent_config" ? `${String(event.agent)}:${String(event.fingerprint)}` : String(event.id);
        merge(type, id, event);
      });
      return send(res, 202, { accepted: list.length - rejected.length, rejected });
    }
    if (method === "POST" && path === "/otlp/v1/traces") {
      otlp.push(body as Json);
      return send(res, 200, {});
    }

    const answer = fixtures.answers[`${method} ${path}`];
    if (answer === null) {
      res.writeHead(204).end();
      return;
    }
    if (answer) return send(res, 200, answer);
    if (method === "GET" && fixtures.lists[path]) return page(res, fixtures.lists[path], query);

    if (method === "GET" && path === "/v1/me") return send(res, 200, fixtures.me);
    if (method === "GET" && path === "/v1/agents") return page(res, fixtures.agents, query);
    let m = /^\/v1\/agents\/([^/]+)$/.exec(path);
    if (method === "GET" && m) {
      const agent = findAgent(decodeURIComponent(m[1]));
      return agent ? send(res, 200, agent) : error(res, 404, "not_found", "no such agent");
    }
    if (method === "GET" && path === "/v1/metrics") return page(res, fixtures.metrics, query);

    // Programs, run from the playground.
    if (method === "POST" && path === "/v1/programs") {
      const { agent: ref, programs } = body as { agent: string; programs: Json[] };
      const agent = findAgent(ref);
      if (!agent) return error(res, 404, "not_found", "Agent not found");
      return send(res, 200, {
        agent: { id: agent.id, slug: agent.slug, name: agent.name },
        url: `https://app.caudals.com/playgrounds?agent=${String(agent.slug)}`,
        programs: programs.map((p) => ({ id: `program-${String(p.name)}`, name: p.name })),
      });
    }
    if (method === "POST" && path === "/v1/programs/next") {
      const calls = questions.splice(0, (body as { most: number }).most);
      if (calls.length === 0) await new Promise((done) => setTimeout(done, 20));
      return send(res, 200, { calls });
    }
    m = /^\/v1\/programs\/(?:calls\/(.+)|stop)$/.exec(path);
    if (method === "POST" && m) {
      if (m[1]) said.set(m[1], body as Json);
      return send(res, 204);
    }

    // Datasets.
    if (method === "GET" && path === "/v1/datasets") {
      const agent = query.agent ? findAgent(query.agent) : undefined;
      if (query.agent && !agent) return page(res, [], query);
      return page(res, agent ? datasets.filter((d) => d.agent_id === agent.id) : datasets, query);
    }
    if (method === "POST" && path === "/v1/datasets") {
      const b = (body ?? {}) as Json;
      const agent = findAgent(b.agent);
      if (!agent) return error(res, 404, "not_found", "no such agent");
      if (typeof b.name !== "string" || !b.name) return error(res, 400, "invalid_request", "name is required");
      const id = randomUUID();
      const cases = Array.isArray(b.cases) ? (b.cases as Json[]).map((c) => ({ ...c, id: c.id ?? randomUUID() })) : [];
      const dataset = {
        id,
        agent_id: agent.id,
        name: b.name,
        latest_version: cases.length > 0 ? 1 : null,
        case_count: cases.length,
        updated_at: new Date().toISOString(),
      };
      datasets.push(dataset);
      datasetCases[id] = cases.length > 0 ? { "1": cases } : {};
      return send(res, 201, dataset);
    }
    m = /^\/v1\/datasets\/([^/]+)$/.exec(path);
    if (method === "GET" && m) {
      const dataset = datasets.find((d) => d.id === m?.[1]);
      return dataset ? send(res, 200, dataset) : error(res, 404, "not_found", "no such dataset");
    }
    m = /^\/v1\/datasets\/([^/]+)\/cases$/.exec(path);
    if (method === "GET" && m) {
      const cases = casesOf(m[1], query.version);
      return cases ? page(res, cases, query) : error(res, 404, "not_found", "no such dataset or version");
    }
    m = /^\/v1\/datasets\/([^/]+)\/versions$/.exec(path);
    if (method === "POST" && m) {
      const dataset = datasets.find((d) => d.id === m?.[1]);
      if (!dataset) return error(res, 404, "not_found", "no such dataset");
      const b = (body ?? {}) as Json;
      if (!Array.isArray(b.cases)) return error(res, 400, "invalid_request", "cases is required");
      const version = Number(dataset.latest_version ?? 0) + 1;
      const cases = (b.cases as Json[]).map((c) => ({ ...c, id: c.id ?? randomUUID() }));
      datasetCases[String(dataset.id)] = { ...(datasetCases[String(dataset.id)] ?? {}), [String(version)]: cases };
      dataset.latest_version = version;
      dataset.case_count = cases.length;
      dataset.updated_at = new Date().toISOString();
      return send(res, 201, { dataset_id: dataset.id, version, case_count: cases.length, message: b.message ?? null, created_at: dataset.updated_at });
    }

    // Evaluations.
    if (method === "POST" && path === "/v1/evaluations") {
      const b = (body ?? {}) as Json;
      const agent = findAgent(b.agent);
      if (!agent) return error(res, 404, "not_found", "no such agent");
      const dataset = datasets.find((d) => d.id === b.dataset);
      if (!dataset) return error(res, 404, "not_found", "no such dataset");
      const version = b.dataset_version === undefined || b.dataset_version === null ? String(dataset.latest_version) : String(b.dataset_version);
      const cases = casesOf(String(dataset.id), version);
      if (!cases) return error(res, 404, "not_found", "no such dataset version");
      const id = randomUUID();
      const remote = b.mode !== "local";
      const evaluation: Json = {
        id,
        status: remote ? "queued" : "awaiting_results",
        mode: remote ? "remote" : "local",
        agent: { id: agent.id, slug: agent.slug },
        dataset: { id: dataset.id, version: Number(version) },
        agent_version: b.agent_version ?? null,
        name: b.name ?? null,
        metrics: b.metrics ?? [],
        pass_rate: null,
        counts: null,
        by_risk: null,
        url: `https://app.caudals.com/agents/${String(agent.slug)}/evaluations/${id}`,
        created_at: new Date().toISOString(),
        started_at: null,
        completed_at: null,
      };
      const state: EvaluationState = { evaluation, cases: clone(cases), results: new Map(), pending: [], remote };
      if (remote) {
        const fixture = fixtures.evaluations[0];
        state.pending = ["running", "completed"];
        evaluation.pass_rate = null;
        state.results = new Map((fixtures.evaluation_results[String(fixture.id)] ?? []).map((r) => [String(r.case_id), clone(r)]));
        state.evaluation.__final = { pass_rate: fixture.pass_rate, counts: fixture.counts, by_risk: fixture.by_risk };
      }
      evaluations.set(id, state);
      const out = clone(evaluation);
      delete out.__final;
      if (!remote) out.cases = clone(cases);
      return send(res, 201, out);
    }
    if (method === "GET" && path === "/v1/evaluations") {
      const agent = query.agent ? findAgent(query.agent) : undefined;
      const all = [...evaluations.values()]
        .map((s) => s.evaluation)
        .filter((e) => !agent || (e.agent as Json).id === agent.id)
        .map((e) => {
          const out = clone(e);
          delete out.__final;
          return out;
        });
      return page(res, all, query);
    }
    m = /^\/v1\/evaluations\/([^/]+)(\/(results|complete|cancel))?$/.exec(path);
    if (m) {
      const state = evaluations.get(m[1]);
      if (!state) return error(res, 404, "not_found", "no such evaluation");
      const action = m[3];
      if (method === "GET" && !action) {
        advance(state);
        if (state.evaluation.status === "completed" && state.evaluation.__final) {
          Object.assign(state.evaluation, state.evaluation.__final as Json);
          delete state.evaluation.__final;
        }
        const out = clone(state.evaluation);
        delete out.__final;
        return send(res, 200, out);
      }
      if (method === "POST" && action === "results") {
        const b = (body ?? {}) as Json;
        if (!Array.isArray(b.results)) return error(res, 400, "invalid_request", "results is required");
        if (b.results.length > 100) return error(res, 400, "invalid_request", "at most 100 results a call");
        if (state.evaluation.status !== "awaiting_results") return error(res, 409, "conflict", "the evaluation takes no more results");
        const known = new Set(state.cases.map((c) => String(c.id)));
        const details: Json[] = [];
        for (const r of b.results as Json[]) {
          if (!known.has(String(r.case_id))) details.push({ case_id: r.case_id, message: "not a case of this evaluation" });
          else state.results.set(String(r.case_id), r);
        }
        if (details.length > 0) return error(res, 400, "invalid_request", "unknown cases", details);
        return send(res, 200, { accepted: (b.results as unknown[]).length });
      }
      if (method === "POST" && action === "complete") {
        if (state.evaluation.status !== "awaiting_results") return error(res, 409, "conflict", "the evaluation is not awaiting results");
        state.evaluation.status = "scoring";
        state.evaluation.started_at = state.evaluation.started_at ?? new Date().toISOString();
        score(state);
        const scored = { pass_rate: state.evaluation.pass_rate, counts: state.evaluation.counts };
        state.evaluation.pass_rate = null;
        state.evaluation.counts = null;
        // Scoring for one read, then completed.
        state.pending = ["scoring", "completed"];
        state.evaluation.__final = scored;
        const out = clone(state.evaluation);
        delete out.__final;
        return send(res, 200, out);
      }
      if (method === "POST" && action === "cancel") {
        state.evaluation.status = "cancelled";
        state.pending = [];
        const out = clone(state.evaluation);
        delete out.__final;
        return send(res, 200, out);
      }
      if (method === "GET" && action === "results") {
        if (state.evaluation.status !== "completed") return page(res, [], query);
        return page(res, [...state.results.values()], query);
      }
    }

    // Traces.
    if (method === "GET" && path === "/v1/traces") {
      const ingested = [...(store.get("trace")?.values() ?? [])];
      let list = [...clone(fixtures.traces), ...ingested.map((t) => clone(t))];
      if (query.agent) {
        const agent = findAgent(query.agent);
        list = list.filter((t) => t.agent === query.agent || (agent && (t.agent === agent.slug || t.agent === agent.id)));
      }
      if (query.environment) list = list.filter((t) => (t.environment ?? "production") === query.environment);
      if (query.since) list = list.filter((t) => String(t.started_at) > query.since);
      list.sort((a, b) => String(a.started_at).localeCompare(String(b.started_at)));
      if (query.order !== "asc") list.reverse();
      list = list.map((t) => {
        const out = { ...t };
        delete out.type;
        return out;
      });
      return page(res, list, query);
    }
    m = /^\/v1\/traces\/([^/]+)$/.exec(path);
    if (method === "GET" && m) {
      const id = m[1];
      const trace = fixtures.traces.find((t) => t.id === id) ?? store.get("trace")?.get(id);
      if (!trace) return error(res, 404, "not_found", "no such trace");
      const spans = [...(store.get("span")?.values() ?? [])].filter((s) => s.trace_id === id);
      const feedback = [...(store.get("feedback")?.values() ?? [])].filter((f) => f.trace_id === id);
      return send(res, 200, { ...trace, spans, feedback });
    }

    return error(res, 404, "not_found", `no route ${method} ${path}`);
  };

  const server: Server = createServer((req, res) => {
    handle(req, res).catch((err: unknown) => {
      error(res, 500, "internal", err instanceof Error ? err.message : String(err));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const { port } = server.address() as AddressInfo;

  return {
    url: `http://127.0.0.1:${port}`,
    fixtures,
    requests,
    events,
    otlp,
    failNext(path, status, options = {}) {
      const list = failures.get(path) ?? [];
      for (let i = 0; i < (options.times ?? 1); i++) {
        list.push({ status, retryAfter: options.retryAfter === undefined ? undefined : String(options.retryAfter) });
      }
      failures.set(path, list);
    },
    approvals,
    questions,
    said,
    requestsTo(path, method) {
      return requests.filter((r) => r.path === path && (!method || r.method === method));
    },
    stored(type) {
      return store.get(type) ?? new Map();
    },
    reset: resetState,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      }),
  };
}

/** The fake key every test uses. It only works against this mock. */
export const TEST_KEY = "caudals_sk_test_halvia_0000000000000000";
