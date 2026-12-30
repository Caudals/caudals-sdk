import { gzipBuffer, isRetryableStatus, nodeTransport, sendWithRetry, type HttpResponse, type RetryOptions, type Transport } from "./http.js";
import { safeLog, warnOnce } from "./logger.js";
import { SDK_NAME, VERSION, userAgent } from "./version.js";

export type CtpEvent = Record<string, unknown> & { type: string };

export interface ExporterOptions {
  apiKey: string;
  baseUrl: string;
  /** Flush at least this often. Default 1,000 ms. */
  flushIntervalMs?: number;
  /** Flush as soon as this many events wait. Default 100. */
  flushAt?: number;
  /** Events held in memory; the oldest is dropped when full. Default 10,000. */
  maxQueueSize?: number;
  /** Events per request. Default 1,000. */
  maxBatchEvents?: number;
  /** Uncompressed bytes per request. Default 4.5 MB, under the 5 MB limit. */
  maxBatchBytes?: number;
  /** Bodies larger than this are gzipped. Default 16 KB. */
  gzipThresholdBytes?: number;
  timeoutMs?: number;
  transport?: Transport;
  retry?: RetryOptions;
}

export interface ExporterStats {
  queued: number;
  dropped: number;
  sent: number;
  rejected: number;
  failed: number;
  requests: number;
}

/** A FIFO queue with O(1) shift, so dropping the oldest event stays cheap. */
class EventQueue {
  private items: Array<CtpEvent | undefined> = [];
  private head = 0;

  get length(): number {
    return this.items.length - this.head;
  }

  push(item: CtpEvent): void {
    this.items.push(item);
  }

  shift(): CtpEvent | undefined {
    if (this.head >= this.items.length) return undefined;
    const item = this.items[this.head];
    this.items[this.head] = undefined;
    this.head++;
    if (this.head > 1024 && this.head * 2 > this.items.length) {
      this.items = this.items.slice(this.head);
      this.head = 0;
    }
    return item;
  }

  peek(): CtpEvent | undefined {
    return this.items[this.head];
  }

  clear(): void {
    this.items = [];
    this.head = 0;
  }
}

/**
 * Batches events and posts them to `/v1/ingest`:
 * every second or every 100 events, at most 1,000 events and 5 MB a request,
 * gzip over 16 KB, retries on 429, 5xx and network errors. Nothing here throws into the caller.
 */
export class Exporter {
  private readonly queue = new EventQueue();
  private readonly opts: Required<Omit<ExporterOptions, "retry">> & { retry: RetryOptions };
  private timer?: NodeJS.Timeout;
  private flushChain: Promise<void> = Promise.resolve();
  private flushScheduled = false;
  private flushing = 0;
  private closed = false;
  private readonly counters = { dropped: 0, sent: 0, rejected: 0, failed: 0, requests: 0 };

  constructor(options: ExporterOptions) {
    this.opts = {
      apiKey: options.apiKey,
      baseUrl: options.baseUrl.replace(/\/+$/, ""),
      flushIntervalMs: options.flushIntervalMs ?? 1000,
      flushAt: options.flushAt ?? 100,
      maxQueueSize: options.maxQueueSize ?? 10_000,
      maxBatchEvents: options.maxBatchEvents ?? 1000,
      maxBatchBytes: options.maxBatchBytes ?? 4_500_000,
      gzipThresholdBytes: options.gzipThresholdBytes ?? 16 * 1024,
      timeoutMs: options.timeoutMs ?? 10_000,
      transport: options.transport ?? nodeTransport,
      retry: options.retry ?? {},
    };
  }

  enqueue(event: CtpEvent): void {
    try {
      if (this.closed) {
        safeLog("debug", "event dropped after shutdown");
        return;
      }
      if (this.queue.length >= this.opts.maxQueueSize) {
        this.queue.shift();
        this.counters.dropped++;
        if (this.counters.dropped === 1 || this.counters.dropped % 1000 === 0) {
          safeLog("warn", `queue full (${this.opts.maxQueueSize} events): dropped ${this.counters.dropped} oldest events so far`);
        }
      }
      this.queue.push(event);
      this.ensureTimer();
      if (this.queue.length >= this.opts.flushAt) this.scheduleFlush();
    } catch (err) {
      safeLog("error", "could not queue an event", err);
    }
  }

  stats(): ExporterStats {
    return { queued: this.queue.length, ...this.counters };
  }

  /**
   * Sends everything queued, in order. Resolves when done; never rejects. When
   * the API does not answer after the retries it stops, and what is still
   * queued waits for the next flush. With `withinMs` it gives up after that time.
   */
  flush(withinMs?: number): Promise<void> {
    const run = async (): Promise<void> => {
      this.flushScheduled = false;
      const deadline = withinMs === undefined ? undefined : Date.now() + withinMs;
      while (this.queue.length > 0) {
        const batch = this.takeBatch();
        if (batch.length === 0) break;
        if (!(await this.sendBatch(batch, deadline))) break;
      }
    };
    this.flushing++;
    this.flushChain = this.flushChain
      .then(run, run)
      .catch((err) => safeLog("error", "flush failed", err))
      .finally(() => this.flushing--);
    return this.flushChain;
  }

  /** Flushes, stops the timer and refuses new events. */
  async shutdown(): Promise<void> {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = undefined;
    }
    await this.flush();
    this.closed = true;
    const left = this.queue.length;
    if (left > 0) {
      this.queue.clear();
      this.counters.failed += left;
      safeLog("warn", `stopped with ${left} more events not sent`);
    }
  }

  get isClosed(): boolean {
    return this.closed;
  }

  private ensureTimer(): void {
    if (this.timer || this.closed) return;
    this.timer = setInterval(() => {
      if (this.queue.length > 0 && this.flushing === 0) void this.flush();
    }, this.opts.flushIntervalMs);
    // The timer must not keep the host process alive.
    this.timer.unref?.();
  }

  private scheduleFlush(): void {
    if (this.flushScheduled) return;
    this.flushScheduled = true;
    setImmediate(() => void this.flush());
  }

  private takeBatch(): string[] {
    const out: string[] = [];
    let bytes = 0;
    while (out.length < this.opts.maxBatchEvents && this.queue.length > 0) {
      const event = this.queue.peek();
      let json: string;
      try {
        json = JSON.stringify(event);
      } catch (err) {
        this.queue.shift();
        this.counters.failed++;
        safeLog("error", "dropped an event that could not be serialized", err);
        continue;
      }
      const size = Buffer.byteLength(json, "utf8") + 1;
      if (out.length > 0 && bytes + size > this.opts.maxBatchBytes) break;
      this.queue.shift();
      out.push(json);
      bytes += size;
    }
    return out;
  }

  /** False when the API did not take them because it is down, so there is no use in sending more now. */
  private async sendBatch(events: string[], deadline?: number): Promise<boolean> {
    const raw = Buffer.from(
      `{"sdk":${JSON.stringify({ name: SDK_NAME, version: VERSION })},"events":[${events.join(",")}]}`,
      "utf8",
    );
    const headers: Record<string, string> = {
      Authorization: `Bearer ${this.opts.apiKey}`,
      "Content-Type": "application/json",
      "User-Agent": userAgent(),
    };
    let body: Buffer = raw;
    if (raw.length > this.opts.gzipThresholdBytes) {
      try {
        body = await gzipBuffer(raw);
        headers["Content-Encoding"] = "gzip";
      } catch (err) {
        safeLog("debug", "gzip failed, sending uncompressed", err);
      }
    }
    let response: HttpResponse;
    try {
      this.counters.requests++;
      response = await sendWithRetry(
        deadline === undefined ? this.opts.transport : (request) => this.opts.transport({ ...request, timeoutMs: Math.max(1, Math.min(this.opts.timeoutMs, deadline - Date.now())) }),
        { method: "POST", url: `${this.opts.baseUrl}/v1/ingest`, headers, body, timeoutMs: this.opts.timeoutMs },
        {
          ...this.opts.retry,
          until: deadline,
          onRetry: (info) => {
            this.counters.requests++;
            safeLog("debug", `ingest retry ${info.attempt} in ${info.delayMs} ms`, info.status ?? info.error);
            this.opts.retry.onRetry?.(info);
          },
        },
      );
    } catch (err) {
      this.counters.failed += events.length;
      safeLog("warn", `could not send ${events.length} events to ${this.opts.baseUrl}:`, err);
      return false;
    }
    return this.handleResponse(response, events, deadline);
  }

  private async handleResponse(response: HttpResponse, events: string[], deadline?: number): Promise<boolean> {
    const { status } = response;
    if (status >= 200 && status < 300) {
      let accepted = events.length;
      try {
        const parsed = JSON.parse(response.body.toString("utf8") || "{}") as {
          accepted?: number;
          rejected?: Array<{ index: number; code?: string; message?: string }>;
        };
        const rejected = Array.isArray(parsed.rejected) ? parsed.rejected : [];
        if (typeof parsed.accepted === "number") accepted = parsed.accepted;
        else accepted = events.length - rejected.length;
        if (rejected.length > 0) {
          this.counters.rejected += rejected.length;
          const first = rejected[0];
          safeLog("warn", `${rejected.length} events rejected; first: #${first.index} ${first.code ?? ""} ${first.message ?? ""}`.trim());
        }
      } catch {
        // A 2xx without a JSON body still means the events were accepted.
      }
      this.counters.sent += accepted;
      return true;
    }
    if (status === 413 && events.length > 1) {
      const half = Math.ceil(events.length / 2);
      const first = await this.sendBatch(events.slice(0, half), deadline);
      return (await this.sendBatch(events.slice(half), deadline)) && first;
    }
    this.counters.failed += events.length;
    const detail = describeError(response);
    if (status === 401 || status === 403) {
      warnOnce(`ingest-${status}`, `the API key was refused (${status}${detail ? ` ${detail}` : ""}); events are not being stored`);
    } else {
      safeLog("warn", `ingest answered ${status}${detail ? ` ${detail}` : ""}; dropped ${events.length} events`);
    }
    return !isRetryableStatus(status);
  }
}

function describeError(response: HttpResponse): string {
  try {
    const parsed = JSON.parse(response.body.toString("utf8")) as { error?: { code?: string; message?: string } };
    if (parsed?.error) return [parsed.error.code, parsed.error.message].filter(Boolean).join(": ");
  } catch {
    // Not JSON.
  }
  return "";
}
