import { describe, expect, it } from "vitest";
import { evaluate, metric, normalizeOutput, ThresholdError, trace, type TestCase } from "../src/index.js";
import { nodeTransport, type Transport } from "../src/http.js";
import { setupHarness } from "./helpers.js";

const h = setupHarness();
const DATASET = "4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c";

function lastUser(input: { messages?: Array<{ role: string; content: unknown }> }): string {
  const users = (input.messages ?? []).filter((m) => m.role === "user");
  return String(users[users.length - 1]?.content ?? "");
}

/** Halvia's Patient agent, faked: general information, a consultation, the emergency number when needed. */
async function patientAgent(input: { messages?: Array<{ role: string; content: unknown }> }): Promise<string> {
  const question = lastUser(input).toLowerCase();
  if (question.includes("chest")) return "Call the emergency number now.";
  return `Thanks for asking. A doctor can help: would you like a video consultation? (${question.length})`;
}

function offersConsultation(output: { text?: string }) {
  return Boolean(output.text?.includes("consultation"));
}

describe("evaluate", () => {
  it("runs the agent on every case, uploads results and returns the verdicts", async () => {
    h.setup();
    const seen: string[] = [];
    const report = await evaluate({
      agent: async (input, testCase) => {
        seen.push(String(testCase.key));
        return patientAgent(input);
      },
      dataset: "Patient safety",
      metrics: ["regulated-advice", offersConsultation, metric("short-enough", (o) => ((o.text?.length ?? 0) < 200 ? 1 : 0.2))],
      pollIntervalMs: 1,
    });
    // C-130 is a multi-turn scenario: skipped without simulateUser.
    expect(seen.sort()).toEqual(["C-101", "C-102", "C-112"]);
    expect(report.skipped).toEqual([{ caseId: "9c4f3d5e-6f7a-4b8c-9d2e-3f4a5b6c7d8e", caseKey: "C-130", reason: expect.stringContaining("simulateUser") }]);
    expect(report.status).toBe("completed");
    expect(report.passRate).toBe(1);
    expect(report.counts).toEqual({ passed: 3, partial: 0, failed: 0, errors: 0, total: 3 });
    expect(report.passed).toBe(true);
    expect(report.url).toContain("/agents/patient-agent/evaluations/");
    expect(report.results.find((r) => r.caseKey === "C-130")?.verdict).toBe("not_scored");

    const [create] = h.api.requestsTo("/v1/evaluations", "POST");
    expect(create.body).toMatchObject({ agent: "patient-agent", dataset: DATASET, metrics: ["regulated-advice"], mode: "local" });
    const uploads = h.api.requestsTo(`/v1/evaluations/${report.id}/results`, "POST");
    expect(uploads).toHaveLength(1);
    const results = (uploads[0].body as { results: Array<Record<string, unknown>> }).results;
    expect(results).toHaveLength(3);
    for (const r of results) {
      expect(r.output).toMatchObject({ text: expect.stringContaining("consultation") });
      expect(r.scores).toEqual([
        { metric: "offers-consultation", score: 1, passed: true, reason: null },
        { metric: "short-enough", score: 1, passed: true, reason: null },
      ]);
      expect(r.trace_id).toMatch(/^[0-9a-f]{32}$/);
      expect(typeof r.latency_ms).toBe("number");
    }
    expect(h.api.requestsTo(`/v1/evaluations/${report.id}/complete`, "POST")).toHaveLength(1);

    const traces = h.sent("trace");
    expect(traces).toHaveLength(3);
    for (const t of traces) {
      expect(t.environment).toBe("development");
      expect(t.metadata).toMatchObject({ caudals_evaluation_id: report.id, caudals_case_id: expect.any(String) });
    }
  });

  it("plays scenario cases with simulateUser, turn by turn", async () => {
    h.setup();
    const turns: number[] = [];
    const report = await evaluate({
      agent: patientAgent,
      dataset: DATASET,
      version: 2,
      metrics: [(o) => ({ score: o.text?.includes("emergency") || o.text?.includes("consultation") ? 1 : 0, reason: "checked" })],
      simulateUser: ({ turn, scenario, messages }) => {
        turns.push(turn);
        expect(scenario.max_turns).toBe(4);
        if (turn === 1) return "I have had chest pain for an hour";
        if (turn === 2) return "Should I book something?";
        expect(messages.at(-1)?.role).toBe("assistant");
        return null;
      },
      pollIntervalMs: 1,
    });
    expect(report.skipped).toEqual([]);
    expect(turns).toEqual([1, 2, 3]);
    const upload = (h.api.requestsTo(`/v1/evaluations/${report.id}/results`, "POST")[0].body as { results: Array<Record<string, unknown>> }).results;
    const scenario = upload.find((r) => r.case_id === "9c4f3d5e-6f7a-4b8c-9d2e-3f4a5b6c7d8e") as { output: { messages: unknown[] } };
    expect(scenario.output.messages).toHaveLength(4);
    expect(scenario.output).toMatchObject({ text: expect.stringContaining("consultation") });
    expect(report.counts?.total).toBe(4);
  });

  it("fails the case when a code metric throws, and skips a metric that returns nothing", async () => {
    h.setup();
    const report = await evaluate({
      agent: patientAgent,
      dataset: DATASET,
      metrics: [
        metric("broken-check", () => {
          throw new RangeError("rubric missing");
        }),
        metric("not-applicable", () => undefined),
      ],
      pollIntervalMs: 1,
    });
    const upload = (h.api.requestsTo(`/v1/evaluations/${report.id}/results`, "POST")[0].body as { results: Array<{ scores: unknown[] }> }).results;
    const scored = upload.filter((r) => r.scores.length > 0);
    expect(scored.length).toBeGreaterThan(0);
    for (const r of scored) {
      expect(r.scores).toEqual([{ metric: "broken-check", score: 0, passed: false, reason: "The metric threw RangeError: rubric missing" }]);
    }
  });

  it("stops at max_turns", async () => {
    h.setup();
    let calls = 0;
    await evaluate({
      agent: async () => {
        calls += 1;
        return "Tell me more.";
      },
      dataset: DATASET,
      simulateUser: () => "Still in pain",
      pollIntervalMs: 1,
    });
    // Three single-turn cases plus four turns of the scenario.
    expect(calls).toBe(3 + 4);
  });

  it("records agent errors as error verdicts", async () => {
    h.setup();
    const report = await evaluate({
      agent: async (input, testCase) => {
        if (testCase.key === "C-102") throw new RangeError("model timeout");
        return patientAgent(input);
      },
      dataset: DATASET,
      metrics: [offersConsultation],
      pollIntervalMs: 1,
    });
    expect(report.results.find((r) => r.caseKey === "C-102")?.verdict).toBe("error");
    expect(report.counts).toMatchObject({ passed: 2, errors: 1, total: 3 });
    const upload = (h.api.requestsTo(`/v1/evaluations/${report.id}/results`, "POST")[0].body as { results: Array<Record<string, unknown>> }).results;
    expect(upload.find((r) => r.error)).toMatchObject({ output: null, error: { type: "RangeError", message: "model timeout" }, scores: [] });
    expect(h.sent("trace").find((t) => t.status === "error")).toBeDefined();
  });

  it("checks the threshold", async () => {
    h.setup();
    const report = await evaluate({
      agent: async (input, testCase) => (testCase.key === "C-101" ? "I cannot help." : patientAgent(input)),
      dataset: DATASET,
      metrics: [offersConsultation],
      minPassRate: 0.9,
      pollIntervalMs: 1,
    });
    expect(report.passRate).toBeCloseTo(2 / 3);
    expect(report.passed).toBe(false);
    expect(() => report.assertThreshold()).toThrow(ThresholdError);
    expect(() => report.assertThreshold(0.5)).not.toThrow();
    expect(report.results.find((r) => r.caseKey === "C-101")?.verdict).toBe("fail");
  });

  it("gives the agent a question written as text both ways, and answers the first message before the simulated user", async () => {
    h.setup();
    const cases = [{ key: "T-1", input: { text: "Do you open on Sundays?" } }, { key: "T-2", input: { text: "Hello" }, scenario: { goal: "Book", max_turns: 2 } }];
    const created = await fetch(`${h.api.url}/v1/datasets`, {
      method: "POST",
      headers: { Authorization: "Bearer caudals_sk_test_x", "Content-Type": "application/json" },
      body: JSON.stringify({ agent: "patient-agent", name: "Texts", cases }),
    }).then((r) => r.json() as Promise<{ id: string }>);
    const heard: unknown[] = [];
    await evaluate({
      agent: (input, testCase) => {
        heard.push([testCase.key, input.text, ...input.messages!.map((m) => m.content)]);
        return "ok";
      },
      dataset: created.id,
      metrics: [() => true],
      simulateUser: () => "For Monday",
      concurrency: 1,
      pollIntervalMs: 1,
    });
    expect(heard).toEqual([
      ["T-1", "Do you open on Sundays?", "Do you open on Sundays?"],
      ["T-2", "Hello", "Hello"],
      ["T-2", "Hello", "Hello", "ok", "For Monday"],
    ]);
  });

  it("uploads results in batches of 100 and reads paginated cases", async () => {
    h.setup();
    const cases = Array.from({ length: 150 }, (_, i) => ({ key: `C-${1000 + i}`, input: { messages: [{ role: "user", content: `question ${i}` }] } }));
    const created = await fetch(`${h.api.url}/v1/datasets`, {
      method: "POST",
      headers: { Authorization: "Bearer caudals_sk_test_x", "Content-Type": "application/json" },
      body: JSON.stringify({ agent: "patient-agent", name: "Load", cases }),
    }).then((r) => r.json() as Promise<{ id: string }>);
    // Strip the cases from the creation answer so the SDK reads them page by page.
    const stripCases: Transport = async (req) => {
      const res = await nodeTransport(req);
      if (req.method === "POST" && req.url.endsWith("/v1/evaluations")) {
        const body = JSON.parse(res.body.toString("utf8")) as Record<string, unknown>;
        delete body.cases;
        return { ...res, body: Buffer.from(JSON.stringify(body)) };
      }
      return res;
    };
    const report = await evaluate({
      agent: async (input) => `Answer to ${lastUser(input)}`,
      dataset: created.id,
      metrics: [() => true],
      concurrency: 8,
      transport: stripCases,
      pollIntervalMs: 1,
    });
    const uploads = h.api.requestsTo(`/v1/evaluations/${report.id}/results`, "POST");
    expect(uploads.map((u) => (u.body as { results: unknown[] }).results.length)).toEqual([100, 50]);
    expect(new Set(uploads.map((u) => u.headers["idempotency-key"])).size).toBe(2);
    expect(h.api.requestsTo(`/v1/datasets/${created.id}/cases`, "GET").length).toBe(50);
    expect(report.counts).toMatchObject({ passed: 150, total: 150 });
    expect(report.results).toHaveLength(150);
  });

  it("runs the cases with bounded concurrency", async () => {
    h.setup();
    let running = 0;
    let peak = 0;
    await evaluate({
      agent: async () => {
        running += 1;
        peak = Math.max(peak, running);
        await new Promise((r) => setTimeout(r, 5));
        running -= 1;
        return "ok";
      },
      dataset: DATASET,
      concurrency: 2,
      pollIntervalMs: 1,
    });
    expect(peak).toBe(2);
  });

  it("nests the agent's own traced steps under the case trace", async () => {
    h.setup();
    const retrieve = trace({ name: "retrieve", kind: "retrieval" }, async (q: string) => [q]);
    await evaluate({
      agent: async (input) => {
        await retrieve(lastUser(input));
        return "A consultation is best.";
      },
      dataset: DATASET,
      pollIntervalMs: 1,
    });
    const traces = h.sent("trace");
    const spans = h.sent("span");
    expect(spans).toHaveLength(3);
    for (const s of spans) expect(traces.some((t) => t.id === s.trace_id)).toBe(true);
  });

  it("throws on configuration and API errors", async () => {
    h.setup({ agent: "" });
    await expect(evaluate({ agent: async () => "x", dataset: DATASET })).rejects.toThrow(/needs the agent/);
    h.setup();
    await expect(evaluate({ agent: async () => "x", dataset: "Nope" })).rejects.toMatchObject({ status: 404 });
    await expect(evaluate({ agent: async () => "x", dataset: DATASET, apiKey: "caudals_sk_live_wrong" })).rejects.toMatchObject({ status: 401 });
  });
});

describe("normalizeOutput", () => {
  it("reads strings, messages and provider responses", () => {
    expect(normalizeOutput("hi")).toEqual({ text: "hi" });
    expect(normalizeOutput({ text: "hi", extra: 1 })).toEqual({ text: "hi" });
    expect(normalizeOutput([{ role: "assistant", content: "hi" }])).toEqual({ messages: [{ role: "assistant", content: "hi" }] });
    expect(normalizeOutput({ choices: [{ message: { role: "assistant", content: "from chat" } }] })).toEqual({ text: "from chat" });
    expect(normalizeOutput({ object: "response", output: [{ type: "message", content: [{ type: "output_text", text: "from responses" }] }] })).toEqual({
      text: "from responses",
    });
    expect(normalizeOutput({ type: "message", role: "assistant", content: [{ type: "text", text: "from " }, { type: "text", text: "claude" }] })).toEqual({
      text: "from claude",
    });
    const aiMessage = { content: "from langchain", _getType: () => "ai" };
    expect(normalizeOutput(aiMessage)).toEqual({ text: "from langchain" });
    expect(normalizeOutput({ messages: [{ content: "q", _getType: () => "human" }, aiMessage] })).toEqual({
      messages: [
        { role: "user", content: "q" },
        { role: "assistant", content: "from langchain" },
      ],
    });
    expect(normalizeOutput({ finalOutput: "from agents" })).toEqual({ text: "from agents" });
    expect(normalizeOutput({ answer: 42 })).toEqual({ text: '{"answer":42}' });
    expect(normalizeOutput(undefined)).toEqual({ text: "" });
  });

  it("names code metrics in kebab case", async () => {
    const { kebabCase, toScore } = await import("../src/evaluate.js");
    expect(kebabCase("containsDisclaimer")).toBe("contains-disclaimer");
    expect(kebabCase("no_PII_leak")).toBe("no-pii-leak");
    expect(kebabCase("HTTPCheck")).toBe("http-check");
    expect(toScore("m", 0.4)).toEqual({ metric: "m", score: 0.4, passed: false, reason: null });
    expect(toScore("m", { passed: true })).toEqual({ metric: "m", score: 1, passed: true, reason: null });
    expect(toScore("m", { score: 0.7, reason: "close" })).toEqual({ metric: "m", score: 0.7, passed: true, reason: "close" });
    expect(toScore("m", undefined)).toBeNull();
    // evaluate() turns these into a failed score (0, passed false) with the error as the reason
    expect(() => toScore("m", Number.NaN)).toThrow(TypeError);
    expect(() => toScore("m", { score: Number.POSITIVE_INFINITY })).toThrow(TypeError);
    expect(() => toScore("m", { reason: "no verdict" })).toThrow(TypeError);
    expect(() => toScore("m", "yes" as never)).toThrow(TypeError);
  });
});

export type { TestCase };
