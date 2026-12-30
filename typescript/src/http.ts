import * as http from "node:http";
import * as https from "node:https";
import { gunzip, gzip } from "node:zlib";
import { throughProxy } from "./proxy.js";

export interface HttpRequest {
  method: string;
  url: string;
  headers?: Record<string, string>;
  body?: Buffer | string;
  timeoutMs?: number;
}

export interface HttpResponse {
  status: number;
  headers: Record<string, string>;
  body: Buffer;
}

export type Transport = (request: HttpRequest) => Promise<HttpResponse>;

export class NetworkError extends Error {
  constructor(message: string, readonly causeError?: unknown) {
    super(message);
    this.name = "NetworkError";
  }
}

const httpAgent = new http.Agent({ keepAlive: true, keepAliveMsecs: 30_000, maxSockets: 16 });
const httpsAgent = new https.Agent({ keepAlive: true, keepAliveMsecs: 30_000, maxSockets: 16 });

/** One HTTP request over node:http or node:https, through the proxy of the environment when there is one, with keep-alive pooling and gzip response support. */
export const nodeTransport: Transport = (request) =>
  new Promise<HttpResponse>((resolve, reject) => {
    let url: URL;
    try {
      url = new URL(request.url);
    } catch (err) {
      reject(new NetworkError(`invalid URL ${request.url}`, err));
      return;
    }
    const isHttps = url.protocol === "https:";
    let proxied: ReturnType<typeof throughProxy>;
    try {
      proxied = throughProxy(url);
    } catch (err) {
      reject(new NetworkError(err instanceof Error ? err.message : String(err), err));
      return;
    }
    const lib = proxied?.lib ?? (isHttps ? https : http);
    const body = request.body === undefined ? undefined : Buffer.isBuffer(request.body) ? request.body : Buffer.from(request.body, "utf8");
    const headers: Record<string, string> = { "Accept-Encoding": "gzip", ...(request.headers ?? {}) };
    if (body) headers["Content-Length"] = String(body.length);
    const req = lib.request(
      url,
      {
        method: request.method,
        timeout: request.timeoutMs ?? 10_000,
        agent: isHttps ? httpsAgent : httpAgent,
        ...proxied?.options,
        headers: { ...headers, ...proxied?.options.headers },
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => {
          const out: Record<string, string> = {};
          for (const [k, v] of Object.entries(res.headers)) {
            if (v !== undefined) out[k.toLowerCase()] = Array.isArray(v) ? v.join(", ") : v;
          }
          const raw = chunks.length === 1 ? chunks[0] : Buffer.concat(chunks);
          if (out["content-encoding"] === "gzip" && raw.length > 0) {
            gunzip(raw, (err, decoded) => {
              if (err) reject(new NetworkError(err.message, err));
              else resolve({ status: res.statusCode ?? 0, headers: out, body: decoded });
            });
          } else {
            resolve({ status: res.statusCode ?? 0, headers: out, body: raw });
          }
        });
        res.on("error", (err) => reject(new NetworkError(err.message, err)));
      },
    );
    req.on("timeout", () => req.destroy(new NetworkError(`request timed out after ${request.timeoutMs ?? 10_000} ms`)));
    req.on("error", (err: NodeJS.ErrnoException & { errors?: Error[] }) =>
      // A name with several addresses fails with one error per address, and none of its own.
      reject(err instanceof NetworkError ? err : new NetworkError(err.message || err.errors?.[0]?.message || err.code || "no answer", err)),
    );
    if (body) req.write(body);
    req.end();
  });

export function gzipBuffer(data: Buffer): Promise<Buffer> {
  return new Promise((resolve, reject) => gzip(data, { level: 1 }, (err, out) => (err ? reject(err) : resolve(out))));
}

/** Retry after 0.5 s, 1 s, 2 s; at most 3 retries. */
export const RETRY_DELAYS_MS = [500, 1000, 2000];
export const MAX_RETRY_AFTER_MS = 30_000;

export function isRetryableStatus(status: number): boolean {
  return status === 429 || status >= 500;
}

/** Reads `Retry-After` as seconds or an HTTP date. */
export function retryAfterMs(headers: Record<string, string>): number | undefined {
  const raw = headers["retry-after"];
  if (!raw) return undefined;
  const seconds = Number(raw);
  if (Number.isFinite(seconds)) return Math.max(0, seconds * 1000);
  const date = Date.parse(raw);
  if (Number.isFinite(date)) return Math.max(0, date - Date.now());
  return undefined;
}

export interface RetryOptions {
  delaysMs?: number[];
  maxRetryAfterMs?: number;
  /** Retries nothing after this moment, in milliseconds since 1970. */
  until?: number;
  sleep?: (ms: number) => Promise<void>;
  onRetry?: (info: { attempt: number; delayMs: number; status?: number; error?: unknown }) => void;
}

export const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Sends a request and retries 429, 5xx and network errors. Any other status is
 * returned as is; a network error that outlasts the retries is thrown.
 */
export async function sendWithRetry(
  transport: Transport,
  request: HttpRequest,
  options: RetryOptions = {},
): Promise<HttpResponse> {
  const delays = options.delaysMs ?? RETRY_DELAYS_MS;
  const wait = options.sleep ?? sleep;
  const cap = options.maxRetryAfterMs ?? MAX_RETRY_AFTER_MS;
  for (let attempt = 0; ; attempt++) {
    let response: HttpResponse | undefined;
    let failure: unknown;
    try {
      response = await transport(request);
    } catch (err) {
      failure = err;
    }
    if (response && !isRetryableStatus(response.status)) return response;
    let delay = delays[attempt];
    if (response) {
      const asked = retryAfterMs(response.headers);
      if (asked !== undefined) delay = Math.min(Math.max(delay, asked), cap);
    }
    if (attempt >= delays.length || (options.until !== undefined && Date.now() + delay >= options.until)) {
      if (response) return response;
      throw failure instanceof Error ? failure : new NetworkError(String(failure));
    }
    options.onRetry?.({ attempt: attempt + 1, delayMs: delay, status: response?.status, error: failure });
    await wait(delay);
  }
}
