import { describe, expect, it } from "vitest";
import { Exporter } from "../src/exporter.js";
import type { Transport } from "../src/http.js";
import { nodeTransport } from "../src/http.js";
import { flush, stats } from "../src/state.js";
import { span, trace } from "../src/tracing.js";
import { TEST_KEY, setupHarness } from "./helpers.js";
import { VERSION } from "../src/version";

const h = setupHarness();

function exporter(options: Partial<ConstructorParameters<typeof Exporter>[0]> = {}) {
  return new Exporter({
    apiKey: TEST_KEY,
    baseUrl: h.api.url,
    flushIntervalMs: 60_000,
    retry: { sleep: async (ms) => void h.sleeps.push(ms) },
    ...options,
  });
}

function feedbackEvent(i: number) {
  return { type: "feedback", id: `00000000-0000-4000-8000-${String(i).padStart(12, "0")}`, trace_id: "4bf92f3577b34da6a3ce929d0e0e4736" };
}

describe("batching", () => {
  it("flushes on its own once 100 events wait", async () => {
    const e = exporter({ flushAt: 100 });
    for (let i = 0; i < 100; i++) e.enqueue(feedbackEvent(i));
    await new Promise((r) => setTimeout(r, 50));
    await e.flush();
    const posts = h.api.requestsTo("/v1/ingest");
    expect(posts).toHaveLength(1);
    expect((posts[0].body as { events: unknown[] }).events).toHaveLength(100);
    await e.shutdown();
  });

  it("flushes on the timer", async () => {
    const e = exporter({ flushIntervalMs: 20 });
    e.enqueue(feedbackEvent(1));
    await new Promise((r) => setTimeout(r, 120));
    expect(h.api.requestsTo("/v1/ingest")).toHaveLength(1);
    await e.shutdown();
  });

  it("sends at most 1,000 events a request, in order", async () => {
    const e = exporter({ flushAt: 100_000 });
    for (let i = 0; i < 2500; i++) e.enqueue(feedbackEvent(i));
    await e.flush();
    const sizes = h.api.requestsTo("/v1/ingest").map((r) => (r.body as { events: unknown[] }).events.length);
    expect(sizes).toEqual([1000, 1000, 500]);
    expect(h.api.events[0].id).toBe(feedbackEvent(0).id);
    expect(h.api.events[2499].id).toBe(feedbackEvent(2499).id);
    expect(e.stats().sent).toBe(2500);
  });

  it("keeps requests under the byte limit", async () => {
    const e = exporter({ flushAt: 100_000, maxBatchBytes: 20_000 });
    for (let i = 0; i < 10; i++) e.enqueue({ ...feedbackEvent(i), comment: "x".repeat(5000) });
    await e.flush();
    expect(h.api.requestsTo("/v1/ingest").length).toBeGreaterThanOrEqual(3);
    expect(h.api.events).toHaveLength(10);
  });

  it("holds at most 10,000 events and drops the oldest", async () => {
    const e = exporter({ flushAt: 1_000_000 });
    for (let i = 0; i < 10_050; i++) e.enqueue(feedbackEvent(i));
    expect(e.stats().queued).toBe(10_000);
    expect(e.stats().dropped).toBe(50);
    await e.flush();
    expect(h.api.events).toHaveLength(10_000);
    expect(h.api.events[0].id).toBe(feedbackEvent(50).id);
  });

  it("gzips bodies over 16 KB and sends the envelope", async () => {
    const e = exporter();
    e.enqueue({ ...feedbackEvent(1), comment: "a".repeat(40_000) });
    e.enqueue(feedbackEvent(2));
    await e.flush();
    const [post] = h.api.requestsTo("/v1/ingest");
    expect(post.headers["content-encoding"]).toBe("gzip");
    expect(post.rawLength).toBeLessThan(40_000);
    const body = post.body as { sdk: { name: string; version: string }; events: unknown[] };
    expect(body.sdk).toEqual({ name: "caudals-typescript", version: VERSION });
    expect(body.events).toHaveLength(2);
    expect(post.headers.authorization).toBe(`Bearer ${TEST_KEY}`);
  });

  it("does not gzip small bodies", async () => {
    const e = exporter();
    e.enqueue(feedbackEvent(1));
    await e.flush();
    expect(h.api.requestsTo("/v1/ingest")[0].headers["content-encoding"]).toBeUndefined();
  });
});

describe("retries", () => {
  it("retries 429 and waits as long as Retry-After asks", async () => {
    h.api.failNext("/v1/ingest", 429, { retryAfter: 2 });
    const e = exporter();
    e.enqueue(feedbackEvent(1));
    await e.flush();
    expect(h.api.requestsTo("/v1/ingest")).toHaveLength(2);
    expect(h.sleeps).toEqual([2000]);
    expect(h.api.events).toHaveLength(1);
  });

  it("caps Retry-After at 30 seconds", async () => {
    h.api.failNext("/v1/ingest", 429, { retryAfter: 600 });
    const e = exporter();
    e.enqueue(feedbackEvent(1));
    await e.flush();
    expect(h.sleeps).toEqual([30_000]);
  });

  it("retries 503 after 0.5, 1 and 2 seconds, then gives up", async () => {
    h.api.failNext("/v1/ingest", 503, { times: 4 });
    const e = exporter();
    e.enqueue(feedbackEvent(1));
    await e.flush();
    expect(h.api.requestsTo("/v1/ingest")).toHaveLength(4);
    expect(h.sleeps).toEqual([500, 1000, 2000]);
    expect(e.stats().failed).toBe(1);
    expect(h.api.events).toHaveLength(0);
  });

  it("never retries other 4xx", async () => {
    h.api.failNext("/v1/ingest", 400);
    const e = exporter();
    e.enqueue(feedbackEvent(1));
    await e.flush();
    expect(h.api.requestsTo("/v1/ingest")).toHaveLength(1);
    expect(h.sleeps).toEqual([]);
    expect(e.stats().failed).toBe(1);
  });

  it("retries network errors and sends the same events again", async () => {
    let calls = 0;
    const flaky: Transport = (req) => {
      calls += 1;
      if (calls === 1) return Promise.reject(new Error("socket hang up"));
      return nodeTransport(req);
    };
    const e = exporter({ transport: flaky });
    e.enqueue(feedbackEvent(7));
    await e.flush();
    expect(calls).toBe(2);
    expect(h.api.events.map((x) => x.id)).toEqual([feedbackEvent(7).id]);
  });

  it("splits a batch the server finds too large", async () => {
    h.api.failNext("/v1/ingest", 413);
    const e = exporter();
    for (let i = 0; i < 4; i++) e.enqueue(feedbackEvent(i));
    await e.flush();
    const sizes = h.api.requestsTo("/v1/ingest").map((r) => (r.body as { events?: unknown[] }).events?.length);
    expect(sizes).toEqual([4, 2, 2]);
    expect(h.api.events).toHaveLength(4);
  });

  it("counts events the server rejects", async () => {
    const e = exporter();
    e.enqueue(feedbackEvent(1));
    e.enqueue({ type: "span", id: "00f067aa0ba902b7" });
    await e.flush();
    expect(e.stats().sent).toBe(1);
    expect(e.stats().rejected).toBe(1);
  });

  it("stops at the first request that nobody answers, and keeps the rest for the next flush", async () => {
    let down = true;
    const transport: Transport = async (request) => {
      if (down) throw new Error("connect ECONNREFUSED");
      return nodeTransport(request);
    };
    const e = exporter({ flushAt: 100_000, transport });
    for (let i = 0; i < 3000; i++) e.enqueue(feedbackEvent(i));
    await e.flush();
    expect(h.sleeps).toEqual([500, 1000, 2000]);
    expect(e.stats()).toMatchObject({ failed: 1000, queued: 2000, sent: 0 });
    down = false;
    await e.flush();
    expect(e.stats()).toMatchObject({ failed: 1000, queued: 0, sent: 2000 });
    await e.shutdown();
  });

  it("says what it could not send when it stops", async () => {
    h.setup();
    const e = exporter({ flushAt: 100_000, transport: async () => { throw new Error("connect ECONNREFUSED"); } });
    for (let i = 0; i < 3000; i++) e.enqueue(feedbackEvent(i));
    await e.shutdown();
    expect(e.stats()).toMatchObject({ failed: 3000, queued: 0 });
    expect(h.logs.map((l) => l.message).join("\n")).toContain("stopped with 2000 more events not sent");
  });

  it("does not pile up flushes while the API is slow", async () => {
    let waiting = 0;
    const e = exporter({ flushIntervalMs: 5, transport: () => { waiting++; return new Promise((_, reject) => setTimeout(() => reject(new Error("slow")), 100)); }, retry: { delaysMs: [] } });
    for (let i = 0; i < 3000; i++) e.enqueue(feedbackEvent(i));
    await new Promise((r) => setTimeout(r, 60));
    await e.flush();
    // The one on its way, at most one that was due, and this one.
    expect(waiting).toBeLessThanOrEqual(3);
    await e.shutdown();
  });

  it("never throws when the API cannot be reached", async () => {
    const e = new Exporter({ apiKey: TEST_KEY, baseUrl: "http://127.0.0.1:9", retry: { sleep: async () => undefined } });
    e.enqueue(feedbackEvent(1));
    await expect(e.flush()).resolves.toBeUndefined();
    expect(e.stats().failed).toBe(1);
  });
});

describe("through the tracing API", () => {
  it("cuts strings over 256 KB and marks them", async () => {
    h.setup();
    const long = "é".repeat(200_000);
    trace("answer", (q: string) => q.length)(long);
    await flush();
    const [t] = h.sent("trace");
    expect(typeof t.input).toBe("string");
    expect((t.input as string).endsWith("…[truncated]")).toBe(true);
    expect(Buffer.byteLength(t.input as string, "utf8")).toBeLessThanOrEqual(256 * 1024 + 20);
  });

  it("reports what it sent and dropped", async () => {
    h.setup({ maxQueueSize: 3, flushAt: 1000 });
    for (let i = 0; i < 5; i++) span({ name: `step ${i}` }, () => i);
    expect(stats().dropped).toBeGreaterThan(0);
    expect(stats().queued).toBe(3);
    await flush();
    expect(stats().sent).toBe(3);
  });
});
