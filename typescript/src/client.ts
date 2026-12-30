import { resolveCredentials } from "./config.js";
import { CaudalsAPIError, CaudalsError } from "./errors.js";
import { NetworkError, nodeTransport, sendWithRetry, type RetryOptions, type Transport } from "./http.js";
import { isUuid, uuid4 } from "./ids.js";
import { userAgent } from "./version.js";

export interface ClientOptions {
  apiKey?: string;
  baseUrl?: string;
  timeoutMs?: number;
  transport?: Transport;
  retry?: RetryOptions;
}

export interface Page<T> {
  data: T[];
  next_cursor: string | null;
}

type Query = Record<string, string | number | boolean | undefined | null>;

export interface Agent {
  id: string;
  slug: string;
  name: string;
  description?: string | null;
  channel?: string | null;
  status?: string;
  production_version?: number | null;
  pass_rate?: number | null;
  last_evaluation_at?: string | null;
  created_at?: string;
  [key: string]: unknown;
}

export interface Dataset {
  id: string;
  agent_id: string;
  name: string;
  latest_version: number | null;
  case_count: number;
  updated_at?: string;
  [key: string]: unknown;
}

export interface Message {
  role: string;
  content: unknown;
  [key: string]: unknown;
}

export interface Scenario {
  persona?: string;
  goal?: string;
  max_turns?: number;
  stop_when?: string;
  [key: string]: unknown;
}

export interface TestCase {
  id: string;
  key?: string;
  input: { messages?: Message[]; [key: string]: unknown };
  scenario?: Scenario | null;
  expected?: { outcome?: string; facts?: unknown[]; tool_calls?: unknown[]; forbidden_tools?: string[]; max_tool_calls?: number; [key: string]: unknown } | null;
  requirement_ids?: string[];
  tags?: string[];
  source?: Record<string, unknown> | null;
  [key: string]: unknown;
}

export interface Evaluation {
  id: string;
  status: string;
  agent?: { id: string; slug: string };
  dataset?: { id: string; version: number };
  agent_version?: number | null;
  /** How many times each case ran. */
  trials?: number;
  pass_rate?: number | null;
  /** In cases: a case passes only when every one of its runs passes. `runs` is cases times trials. */
  counts?: { passed: number; partial: number; failed: number; errors: number; total: number; runs?: number };
  by_risk?: Record<string, number | null>;
  url?: string;
  cases?: TestCase[];
  created_at?: string;
  started_at?: string | null;
  completed_at?: string | null;
  [key: string]: unknown;
}

export interface Score {
  metric: string;
  score: number | null;
  passed: boolean | null;
  reason?: string | null;
}

/** A tool that the agent called to answer. */
export interface ToolCall {
  name: string;
  arguments?: unknown;
  result?: unknown;
}

export interface ResultUpload {
  case_id: string;
  /** Which run of the case this is, from 0. Leave it out when each case runs once. */
  trial?: number;
  output: { text?: string; messages?: Message[]; tool_calls?: ToolCall[]; context?: string[] } | null;
  trace_id?: string | null;
  latency_ms?: number | null;
  usage?: Record<string, number> | null;
  error?: { type: string; message: string } | null;
  scores?: Score[];
}

export interface EvaluationResult {
  case_id: string;
  case_key?: string | null;
  trial?: number;
  verdict: string;
  scores: Score[];
  output?: unknown;
  latency_ms?: number | null;
  trace_id?: string | null;
  [key: string]: unknown;
}

export interface TraceSummary {
  id: string;
  agent?: string;
  environment?: string;
  session_id?: string | null;
  name?: string | null;
  input?: unknown;
  output?: unknown;
  started_at: string;
  ended_at?: string | null;
  status?: string;
  [key: string]: unknown;
}

/** A thin client for the Caudals REST API. Raises on errors. */
export class CaudalsClient {
  readonly apiKey?: string;
  readonly baseUrl: string;
  private readonly timeoutMs: number;
  private readonly transport: Transport;
  private readonly retry: RetryOptions;

  constructor(options: ClientOptions = {}) {
    const creds = resolveCredentials(options);
    this.apiKey = creds.apiKey;
    this.baseUrl = creds.baseUrl;
    this.timeoutMs = options.timeoutMs ?? 30_000;
    this.transport = options.transport ?? nodeTransport;
    this.retry = options.retry ?? {};
  }

  async request<T = unknown>(
    method: string,
    path: string,
    options: {
      query?: Query;
      /** Sent as JSON. */
      body?: unknown;
      /** Sent as it is, such as a document. */
      content?: Buffer;
      contentType?: string;
      idempotencyKey?: string;
    } = {},
  ): Promise<T> {
    if (!this.apiKey) {
      throw new CaudalsError("No API key: set CAUDALS_API_KEY, pass apiKey, or run `caudals login`.");
    }
    const url = new URL(this.baseUrl + path);
    for (const [k, v] of Object.entries(options.query ?? {})) {
      if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
    }
    const headers: Record<string, string> = {
      Authorization: `Bearer ${this.apiKey}`,
      Accept: "application/json",
      "User-Agent": userAgent(),
    };
    let body: Buffer | string | undefined;
    if (options.body !== undefined) {
      body = JSON.stringify(options.body);
      headers["Content-Type"] = "application/json";
    } else if (options.content) {
      body = options.content;
      headers["Content-Type"] = options.contentType ?? "application/octet-stream";
    }
    if (method !== "GET") headers["Idempotency-Key"] = options.idempotencyKey ?? uuid4();
    let response;
    try {
      response = await sendWithRetry(
        this.transport,
        { method, url: url.toString(), headers, body, timeoutMs: this.timeoutMs },
        this.retry,
      );
    } catch (err) {
      const message = err instanceof NetworkError ? err.message : String(err);
      throw new CaudalsError(`Could not reach ${this.baseUrl}: ${message}`);
    }
    const text = response.body.toString("utf8");
    let parsed: unknown;
    if (text.length > 0) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = undefined;
      }
    }
    if (response.status >= 200 && response.status < 300) {
      // A proxy, or a website at the wrong address, answers 200 with a page. That is not an empty answer.
      if (parsed === undefined && text.trim()) throw new CaudalsError(notTheApi(this.baseUrl));
      return parsed as T;
    }
    const error = (parsed as { error?: { code?: string; message?: string; details?: unknown[] } } | undefined)?.error;
    const code = error?.code ?? statusCode(response.status);
    const message = error?.message ?? (text.slice(0, 200) || `HTTP ${response.status}`);
    throw new CaudalsAPIError(
      `${method} ${path} failed with ${response.status} ${code}: ${message}`,
      response.status,
      code,
      Array.isArray(error?.details) ? error?.details : [],
      response.headers["x-request-id"],
    );
  }

  /** Follows `next_cursor` until the list ends. */
  async *paginate<T>(path: string, query: Query = {}, pageSize = 200): AsyncGenerator<T> {
    let cursor: string | null | undefined;
    do {
      const page = await this.request<Page<T> | T[]>("GET", path, {
        query: { ...query, limit: pageSize, cursor: cursor ?? undefined },
      });
      if (Array.isArray(page)) {
        for (const item of page) yield item;
        return;
      }
      for (const item of page?.data ?? []) yield item;
      cursor = page?.next_cursor;
    } while (cursor);
  }

  async listAll<T>(path: string, query: Query = {}): Promise<T[]> {
    const out: T[] = [];
    for await (const item of this.paginate<T>(path, query)) out.push(item);
    return out;
  }

  me(): Promise<{ organization: { id: string; name: string; slug: string }; key: { id: string; name: string; scopes: string[] } }> {
    return this.request("GET", "/v1/me");
  }

  listAgents(): Promise<Agent[]> {
    return this.listAll<Agent>("/v1/agents");
  }

  getAgent(agent: string): Promise<Agent> {
    return this.request("GET", `/v1/agents/${encodeURIComponent(agent)}`);
  }

  listDatasets(agent?: string): Promise<Dataset[]> {
    return this.listAll<Dataset>("/v1/datasets", { agent });
  }

  getDataset(id: string): Promise<Dataset> {
    return this.request("GET", `/v1/datasets/${encodeURIComponent(id)}`);
  }

  listCases(datasetId: string, version: number | string = "latest"): Promise<TestCase[]> {
    return this.listAll<TestCase>(`/v1/datasets/${encodeURIComponent(datasetId)}/cases`, { version });
  }

  createDataset(body: { agent: string; name: string; description?: string; cases?: unknown[] }): Promise<Dataset> {
    return this.request("POST", "/v1/datasets", { body });
  }

  publishDatasetVersion(datasetId: string, body: { cases: unknown[]; message?: string }): Promise<Record<string, unknown>> {
    return this.request("POST", `/v1/datasets/${encodeURIComponent(datasetId)}/versions`, { body });
  }

  /** Accepts a dataset id, or a dataset name with the agent it belongs to. */
  async resolveDataset(dataset: string, agent?: string): Promise<Dataset> {
    if (isUuid(dataset)) return this.getDataset(dataset);
    if (!agent) {
      throw new CaudalsError(`"${dataset}" is not a dataset id; pass the agent too to find it by name.`);
    }
    const all = await this.listDatasets(agent);
    const found = all.find((d) => d.name === dataset) ?? all.find((d) => d.name.toLowerCase() === dataset.toLowerCase());
    if (!found) throw new CaudalsAPIError(`No dataset named "${dataset}" for agent ${agent}.`, 404, "not_found");
    return found;
  }

  listMetrics(): Promise<Array<{ id: string; key: string; name: string; risk: string; type: string; description?: string }>> {
    return this.listAll("/v1/metrics");
  }

  createEvaluation(body: {
    agent: string;
    dataset: string;
    dataset_version?: number | string;
    agent_version?: number | string;
    metrics?: string[];
    name?: string;
    mode: "local" | "remote";
  }): Promise<Evaluation> {
    return this.request("POST", "/v1/evaluations", { body });
  }

  postResults(evaluationId: string, results: ResultUpload[], idempotencyKey?: string): Promise<unknown> {
    return this.request("POST", `/v1/evaluations/${encodeURIComponent(evaluationId)}/results`, {
      body: { results },
      idempotencyKey,
    });
  }

  completeEvaluation(evaluationId: string): Promise<Evaluation> {
    return this.request("POST", `/v1/evaluations/${encodeURIComponent(evaluationId)}/complete`, { body: {} });
  }

  cancelEvaluation(evaluationId: string): Promise<Evaluation> {
    return this.request("POST", `/v1/evaluations/${encodeURIComponent(evaluationId)}/cancel`, { body: {} });
  }

  getEvaluation(evaluationId: string): Promise<Evaluation> {
    return this.request("GET", `/v1/evaluations/${encodeURIComponent(evaluationId)}`);
  }

  listEvaluations(agent?: string): Promise<Evaluation[]> {
    return this.listAll<Evaluation>("/v1/evaluations", { agent });
  }

  listResults(evaluationId: string): Promise<EvaluationResult[]> {
    return this.listAll<EvaluationResult>(`/v1/evaluations/${encodeURIComponent(evaluationId)}/results`);
  }

  listTraces(query: { agent?: string; environment?: string; since?: string; order?: "asc" | "desc"; limit?: number; cursor?: string }): Promise<Page<TraceSummary>> {
    return this.request("GET", "/v1/traces", { query });
  }

  getTrace(id: string): Promise<Record<string, unknown>> {
    return this.request("GET", `/v1/traces/${encodeURIComponent(id)}`);
  }
}

export function notTheApi(baseUrl: string): string {
  return `${baseUrl} did not answer with JSON, so it is not the Caudals API: check the base URL (--base-url, baseUrl or CAUDALS_BASE_URL).`;
}

function statusCode(status: number): string {
  switch (status) {
    case 400:
      return "invalid_request";
    case 401:
      return "unauthenticated";
    case 403:
      return "forbidden";
    case 404:
      return "not_found";
    case 409:
      return "conflict";
    case 413:
      return "payload_too_large";
    case 429:
      return "rate_limited";
    case 503:
      return "unavailable";
    default:
      return status >= 500 ? "internal" : "error";
  }
}
