import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import caudals, {
  agentConfig,
  agentConfigFingerprint,
  canonicalJson,
  feedback,
  getCurrentSpan,
  getCurrentTraceId,
  session,
  span,
  startSpan,
  trace,
} from "../src/index.js";
import { flush } from "../src/state.js";
import { setupHarness } from "./helpers.js";

const h = setupHarness();
const tick = () => new Promise((r) => setTimeout(r, 1));

describe("traces and spans", () => {
  it("opens a trace for the outermost call and spans inside it", async () => {
    h.setup();
    const lookup = trace({ name: "search_knowledge", kind: "tool" }, async (q: string) => {
      await tick();
      return [`doc about ${q}`];
    });
    const answer = trace("answer", async (question: string) => {
      const docs = await lookup(question);
      return `Answer from ${docs.length} documents`;
    });
    const out = await answer("Can I book a consultation?");
    expect(out).toBe("Answer from 1 documents");
    await flush();
    const traces = h.sent("trace");
    const spans = h.sent("span");
    expect(traces).toHaveLength(1);
    expect(spans).toHaveLength(1);
    const [t] = traces;
    expect(t).toMatchObject({
      agent: "patient-agent",
      environment: "production",
      name: "answer",
      input: "Can I book a consultation?",
      output: "Answer from 1 documents",
      status: "ok",
    });
    expect(t.id).toMatch(/^[0-9a-f]{32}$/);
    expect(t.started_at).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/);
    expect(spans[0]).toMatchObject({ trace_id: t.id, kind: "tool", name: "search_knowledge", output: ["doc about Can I book a consultation?"] });
    expect(spans[0].id).toMatch(/^[0-9a-f]{16}$/);
    expect(spans[0].parent_id).toBeUndefined();
  });

  it("nests trace() calls as function spans under each other", async () => {
    h.setup();
    const inner = trace("inner", (x: number) => x * 2);
    const middle = trace("middle", (x: number) => inner(x) + 1);
    const outer = trace("outer", (x: number) => middle(x));
    expect(outer(2)).toBe(5);
    await flush();
    const spans = h.sent("span");
    const byName = Object.fromEntries(spans.map((s) => [s.name, s]));
    expect(byName.middle.kind).toBe("function");
    expect(byName.middle.parent_id).toBeUndefined();
    expect(byName.inner.parent_id).toBe(byName.middle.id);
    expect(h.sent("trace")).toHaveLength(1);
  });

  it("opens an implicit trace that mirrors a lone span", async () => {
    h.setup();
    const out = span({ name: "rerank", kind: "rerank", input: { query: "dizzy" } }, () => ["a", "b"]);
    expect(out).toEqual(["a", "b"]);
    await flush();
    const [t] = h.sent("trace");
    const [s] = h.sent("span");
    expect(s.trace_id).toBe(t.id);
    expect(t).toMatchObject({ name: "rerank", input: { query: "dizzy" }, output: ["a", "b"], status: "ok" });
    expect(t.started_at).toBe(s.started_at);
    expect(t.ended_at).toBe(s.ended_at);
  });

  it("marks errors and lets them through unchanged", async () => {
    h.setup();
    class BookingError extends Error {
      constructor() {
        super("no slots left");
        this.name = "BookingError";
      }
    }
    const err = new BookingError();
    const book = trace("book", async () => {
      await tick();
      throw err;
    });
    await expect(book()).rejects.toBe(err);
    const syncFail = trace("sync", () => {
      throw err;
    });
    expect(() => syncFail()).toThrow(err);
    await flush();
    const traces = h.sent("trace");
    expect(traces).toHaveLength(2);
    for (const t of traces) {
      expect(t.status).toBe("error");
      expect(t.error).toEqual({ type: "BookingError", message: "no slots left" });
    }
  });

  it("traces sync functions, generators and async generators", async () => {
    h.setup();
    const add = trace("add", (a: number, b: number) => a + b);
    expect(add(1, 2)).toBe(3);
    const words = trace("words", function* () {
      yield "Book ";
      yield "a visit";
    });
    expect([...words()]).toEqual(["Book ", "a visit"]);
    const stream = trace("stream", async function* () {
      await tick();
      yield "Hello";
      yield ", Ana";
    });
    const got: string[] = [];
    for await (const part of stream()) got.push(part);
    expect(got).toEqual(["Hello", ", Ana"]);
    await flush();
    const byName = Object.fromEntries(h.sent("trace").map((t) => [t.name, t]));
    expect(byName.add).toMatchObject({ input: [1, 2], output: 3 });
    expect(byName.words.output).toBe("Book a visit");
    expect(byName.stream.output).toBe("Hello, Ana");
  });

  it("keeps the wrapped function's name and this", async () => {
    h.setup();
    const service = {
      greeting: "Hello",
      greet: trace("greet", function (this: { greeting: string }, name: string) {
        return `${this.greeting}, ${name}`;
      }),
    };
    expect(service.greet("Ana")).toBe("Hello, Ana");
    async function answerPatient() {
      return 1;
    }
    expect(trace(answerPatient).name).toBe("answerPatient");
  });

  it("keeps concurrent traces apart", async () => {
    h.setup();
    const step = trace({ name: "step", kind: "tool" }, async (label: string) => {
      await tick();
      return getCurrentTraceId() + ":" + label;
    });
    const turn = trace("turn", async (label: string) => {
      const id = getCurrentTraceId();
      const results: string[] = [];
      for (let i = 0; i < 3; i++) {
        await tick();
        results.push(await step(`${label}${i}`));
      }
      return results.every((r) => r.startsWith(String(id)));
    });
    const outcomes = await Promise.all(["a", "b", "c", "d"].map((l) => turn(l)));
    expect(outcomes).toEqual([true, true, true, true]);
    await flush();
    const traces = h.sent("trace");
    expect(traces).toHaveLength(4);
    for (const t of traces) {
      const spans = h.sent("span").filter((s) => s.trace_id === t.id);
      expect(spans).toHaveLength(3);
      expect(spans.map((s) => (s.input as string).slice(0, 1))).toEqual(Array(3).fill(String(t.input)));
    }
  });

  it("gives a handle on the current span and trace", async () => {
    h.setup();
    expect(getCurrentSpan()).toBeUndefined();
    expect(getCurrentTraceId()).toBeUndefined();
    const run = trace("answer", async () => {
      const top = getCurrentSpan();
      expect(top?.isTrace).toBe(true);
      top?.setMetadata({ channel: "web" }).setTags(["beta"]).setUserId("patient-88");
      await span({ name: "retrieve", kind: "retrieval" }, async (s) => {
        expect(getCurrentSpan()?.id).toBe(s.id);
        s.setRetrieval({ query: "dizzy", documents: [{ id: "d1", content: "Orthostatic hypotension", score: 0.8 }] });
      });
      span({ name: "chat gpt-5-mini", kind: "llm" }, (s) => {
        s.setModel({ provider: "openai", name: "gpt-5-mini", parameters: { temperature: 0.2 } });
        s.setUsage({ input_tokens: 812, output_tokens: 164 });
        s.setOutput("General information only");
        return "ignored, set by hand";
      });
      span({ name: "lookup_slots", kind: "tool" }, (s) => s.setTool({ name: "lookup_slots", call_id: "call_1", arguments: { day: "monday" }, result: ["09:00"] }));
      span({ name: "triage", kind: "agent" }, (s) => s.setAgent({ name: "triage" }).setHandoff("booking"));
      span({ name: "fails softly", kind: "function" }, (s) => s.setError(new TypeError("bad input")));
      return "ok";
    });
    await run();
    await flush();
    const [t] = h.sent("trace");
    expect(t).toMatchObject({ metadata: { channel: "web" }, tags: ["beta"], user_id: "patient-88" });
    const spans = Object.fromEntries(h.sent("span").map((s) => [s.name, s]));
    expect(spans.retrieve.retrieval).toEqual({ query: "dizzy", documents: [{ id: "d1", content: "Orthostatic hypotension", score: 0.8 }] });
    expect(spans["chat gpt-5-mini"]).toMatchObject({
      model: { provider: "openai", name: "gpt-5-mini", parameters: { temperature: 0.2 } },
      usage: { input_tokens: 812, output_tokens: 164 },
      output: "General information only",
    });
    expect(spans.lookup_slots.tool).toEqual({ name: "lookup_slots", call_id: "call_1", arguments: { day: "monday" }, result: ["09:00"] });
    expect(spans.triage.agent).toEqual({ name: "triage", handoff_to: "booking" });
    expect(spans["fails softly"]).toMatchObject({ status: "error", error: { type: "TypeError", message: "bad input" } });
  });

  it("keeps a startSpan() span open until end()", async () => {
    h.setup();
    const s = startSpan({ name: "background job", kind: "function" });
    await flush();
    expect(h.sent("span")).toHaveLength(0);
    s.end("done");
    await flush();
    expect(h.sent("span")[0]).toMatchObject({ name: "background job", output: "done" });
  });

  it("uses a given trace id", async () => {
    h.setup();
    await trace({ name: "answer", traceId: "4BF92F35-77B3-4DA6-A3CE-929D0E0E4736" }, async () => 1)();
    await flush();
    expect(h.sent("trace")[0].id).toBe("4bf92f3577b34da6a3ce929d0e0e4736");
  });
});

describe("sessions", () => {
  it("sets session_id and user_id and sends the session once", async () => {
    h.setup();
    const answer = trace("answer", async (q: string) => q.length);
    await session({ id: "conv-2041", userId: "patient-88", metadata: { channel: "web" } }, async () => {
      await answer("first");
      await answer("second");
    });
    await session({ id: "conv-2041", userId: "patient-88" }, () => answer("third"));
    await flush();
    const traces = h.sent("trace");
    expect(traces).toHaveLength(3);
    for (const t of traces) expect(t).toMatchObject({ session_id: "conv-2041", user_id: "patient-88" });
    const sessions = h.sent("session");
    expect(sessions).toHaveLength(1);
    expect(sessions[0]).toMatchObject({ id: "conv-2041", agent: "patient-agent", environment: "production", user_id: "patient-88", metadata: { channel: "web" } });
  });
});

describe("configuration", () => {
  it("sends nothing when CAUDALS_ENABLED is false, and keeps working", async () => {
    process.env.CAUDALS_ENABLED = "false";
    try {
      h.setup({ enabled: true });
      expect(trace("answer", (x: number) => x + 1)(1)).toBe(2);
      expect(span({ name: "s" }, () => "v")).toBe("v");
      expect(typeof feedback({ traceId: "4bf92f3577b34da6a3ce929d0e0e4736", score: 1 })).toBe("string");
      expect(caudals.stats().enabled).toBe(false);
      await flush();
      expect(h.api.requestsTo("/v1/ingest")).toHaveLength(0);
    } finally {
      delete process.env.CAUDALS_ENABLED;
    }
  });

  it("sends nothing without a key", async () => {
    h.setup({ apiKey: "" });
    const savedKey = process.env.CAUDALS_API_KEY;
    expect(trace("answer", () => 1)()).toBe(1);
    await flush();
    expect(h.api.requestsTo("/v1/ingest")).toHaveLength(0);
    expect(savedKey).toBeUndefined();
  });

  it("drops traces without an agent, with one warning", async () => {
    h.setup({ agent: "" });
    trace("a", () => 1)();
    trace("b", () => 1)();
    await flush();
    expect(h.sent("trace")).toHaveLength(0);
    expect(h.logs.filter((l) => l.level === "warn" && l.message.includes("no agent"))).toHaveLength(1);
  });

  it("samples whole traces, and always sends feedback and agent configurations", async () => {
    h.setup({ sampleRate: 0 });
    const answer = trace("answer", () => span({ name: "inner" }, () => getCurrentTraceId()));
    const traceId = answer();
    expect(traceId).toMatch(/^[0-9a-f]{32}$/);
    feedback({ traceId: String(traceId), score: 0 });
    agentConfig({ prompts: "You are Halvia's patient assistant." });
    await flush();
    expect(h.sent("trace")).toHaveLength(0);
    expect(h.sent("span")).toHaveLength(0);
    expect(h.sent("feedback")).toHaveLength(1);
    expect(h.sent("agent_config")).toHaveLength(1);
  });

  it("samples about the share asked for", async () => {
    h.setup({ sampleRate: 0.5, flushAt: 10_000 });
    for (let i = 0; i < 400; i++) trace("t", () => span({ name: "s" }, () => i))();
    await flush();
    const traces = h.sent("trace");
    expect(traces.length).toBeGreaterThan(120);
    expect(traces.length).toBeLessThan(280);
    const sampled = new Set(traces.map((t) => t.id));
    expect(h.sent("span").every((s) => sampled.has(s.trace_id as string))).toBe(true);
  });
});

describe("masking", () => {
  const redact = (value: unknown): unknown => JSON.parse(JSON.stringify(value).replace(/\b\d{8}[A-Z]\b/g, "[DNI]"));

  it("masks every field with user content before it is queued", async () => {
    h.setup({ mask: redact });
    await trace({ name: "answer", metadata: { patient: "12345678Z" } }, async (q: string) => {
      span({ name: "lookup", kind: "tool" }, (s) => {
        s.setTool({ name: "lookup", arguments: { dni: "12345678Z" }, result: "12345678Z found" });
        s.setAttributes({ dni: "12345678Z" });
      });
      span({ name: "search", kind: "retrieval" }, (s) =>
        s.setRetrieval({ query: "12345678Z", documents: [{ id: "doc", content: "record 12345678Z", metadata: { owner: "12345678Z" } }] }),
      );
      return `Answer for ${q}`;
    })("my DNI is 12345678Z");
    feedback({ traceId: "4bf92f3577b34da6a3ce929d0e0e4736", comment: "I am 12345678Z", correction: "Use 12345678Z" });
    await flush();
    const everything = JSON.stringify(h.api.events);
    expect(everything).not.toContain("12345678Z");
    expect(everything).toContain("[DNI]");
  });

  it("replaces a value whose mask throws", async () => {
    h.setup({
      mask: () => {
        throw new Error("mask bug");
      },
    });
    trace("answer", (q: string) => q)("secret");
    await flush();
    const [t] = h.sent("trace");
    expect(t.input).toBe("[masking failed]");
    expect(t.output).toBe("[masking failed]");
    expect(JSON.stringify(h.api.events)).not.toContain("secret");
  });
});

describe("feedback", () => {
  it("records ratings on the current trace by default", async () => {
    h.setup();
    let id: string | undefined;
    const traceId = await trace("answer", async () => {
      id = feedback({ score: true, comment: "Clear answer" });
      return getCurrentTraceId();
    })();
    feedback({ traceId: String(traceId), score: false, name: "helpful", source: "member", userId: "nurse-3", value: "unclear" });
    await flush();
    const events = h.sent("feedback");
    expect(events).toHaveLength(2);
    expect(id).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect(events[0]).toMatchObject({ id, trace_id: traceId, score: 1, comment: "Clear answer" });
    expect(events[1]).toMatchObject({ trace_id: traceId, score: 0, name: "helpful", source: "member", user_id: "nurse-3", value: "unclear" });
  });

  it("needs a trace and never throws", () => {
    h.setup();
    expect(feedback({ score: 1 })).toBeUndefined();
    expect(() => feedback(undefined as never)).not.toThrow();
  });
});

describe("agent configurations", () => {
  const vectors = JSON.parse(
    readFileSync(fileURLToPath(new URL("../../testdata/fingerprint-vectors.json", import.meta.url)), "utf8"),
  ) as { vectors: Array<{ config: Record<string, unknown>; canonical: string; fingerprint: string }> };

  it("matches the shared fingerprint vectors", () => {
    expect(vectors.vectors.length).toBeGreaterThan(0);
    for (const v of vectors.vectors) {
      const fields = Object.fromEntries(Object.entries(v.config).filter(([k, val]) => k !== "type" && k !== "fingerprint" && val !== null));
      expect(canonicalJson(fields)).toBe(v.canonical);
      expect(agentConfigFingerprint(v.config)).toBe(v.fingerprint);
    }
  });

  it("sends everything an agent is made of, and nothing it was not told", async () => {
    h.setup();
    const plain = agentConfig({ prompts: "Never diagnose." });
    const whole = agentConfig({
      prompts: "Never diagnose.",
      channels: [{ name: "Web chat", where: "halvia.com" }],
      skills: ["Explain a plan"],
      mcpServers: [{ name: "Calendar", tools: ["find_slots"] }],
      knowledge: ["Price list"],
      memory: [{ name: "Preferences", keptFor: "90 days" }],
      guardrails: [{ name: "No diagnosis", stage: "answer" }],
      network: [],
    });
    expect(whole).not.toBe(plain);
    await flush();
    const { type, fingerprint, ...fields } = h.sent("agent_config")[1];
    void type;
    expect(agentConfigFingerprint(fields)).toBe(fingerprint);
    expect(fields).toMatchObject({
      skills: [{ name: "Explain a plan" }],
      mcp_servers: [{ name: "Calendar", tools: ["find_slots"] }],
      memory: [{ name: "Preferences", kept_for: "90 days" }],
      network: [],
    });
    expect(fields).not.toHaveProperty("automations");
  });

  it("sends a configuration once per fingerprint and stamps later traces", async () => {
    h.setup();
    const config = {
      name: "Patient agent",
      channel: "chat",
      framework: "langgraph",
      prompts: "You are Halvia's patient assistant. Never diagnose.",
      models: ["gpt-5-mini"],
      tools: [{ type: "function", function: { name: "book_consultation", description: "Books a visit", parameters: { type: "object" } } }],
      subAgents: ["booking-agent"],
    };
    const fp = agentConfig(config);
    expect(agentConfig(config)).toBe(fp);
    trace("answer", () => 1)();
    await flush();
    const configs = h.sent("agent_config");
    expect(configs).toHaveLength(1);
    expect(configs[0]).toMatchObject({
      agent: "patient-agent",
      fingerprint: fp,
      prompts: [{ name: "system", content: "You are Halvia's patient assistant. Never diagnose." }],
      models: [{ name: "gpt-5-mini", provider: "openai" }],
      tools: [{ name: "book_consultation", description: "Books a visit", parameters: { type: "object" } }],
      sub_agents: ["booking-agent"],
    });
    const { type, fingerprint, ...fields } = configs[0];
    void type;
    expect(agentConfigFingerprint(fields)).toBe(fingerprint);
    expect(h.sent("trace")[0].agent_fingerprint).toBe(fp);
    const changed = agentConfig({ ...config, models: ["gpt-5"] });
    expect(changed).not.toBe(fp);
    await flush();
    expect(h.sent("agent_config")).toHaveLength(2);
  });
});

describe("never throwing into the application", () => {
  it("survives a logger that throws and odd values", async () => {
    h.setup({
      logger: {
        debug: () => {
          throw new Error("x");
        },
        info: () => {
          throw new Error("x");
        },
        warn: () => {
          throw new Error("x");
        },
        error: () => {
          throw new Error("x");
        },
      },
      agent: "",
    });
    const circular: Record<string, unknown> = { name: "loop" };
    circular.self = circular;
    expect(trace("t", (v: unknown) => v)(circular)).toBe(circular);
    expect(span({ name: "big" }, () => BigInt(10))).toBe(BigInt(10));
    expect(() => session({ id: "" }, () => 1)).not.toThrow();
    await expect(caudals.flush()).resolves.toBeUndefined();
    await expect(caudals.shutdown()).resolves.toBeUndefined();
  });

  it("serializes circular values and class instances", async () => {
    h.setup();
    class Visit {
      constructor(
        readonly day: string,
        readonly at: Date,
      ) {}
    }
    const circular: Record<string, unknown> = { name: "loop" };
    circular.self = circular;
    trace("t", (a: unknown, b: unknown) => 1)(circular, new Visit("monday", new Date("2026-12-21T09:00:00.000Z")));
    await flush();
    expect(h.sent("trace")[0].input).toEqual([{ name: "loop", self: "[circular]" }, { day: "monday", at: "2026-12-21T09:00:00.000Z" }]);
  });
});

describe("a turn", () => {
  // testdata/turn.json. The other languages run the same turn.
  it("becomes the events every language sends", async () => {
    const mask = (value: unknown) => JSON.parse(JSON.stringify(value).replaceAll("ana@halvia.example", "[email]"));
    h.setup({ environment: "staging", release: "2026.12.1", mask });
    const question = "Can I take ibuprofen? I am ana@halvia.example";
    const reply = "It depends on your history. A doctor can tell you today.";
    const answer = trace({ name: "answer", sessionId: "c_81", userId: "p_2209", tags: ["web"], metadata: { plan: "basic" } }, async (_question: string) => {
      await span({ kind: "retrieval", name: "search" }, async (s) => {
        s.setRetrieval({ query: "ibuprofen", documents: [{ id: "leaflet-12", content: "Ibuprofen is not for people with a stomach ulcer.", score: 0.82, source: "leaflets" }] });
      });
      await span({ kind: "llm", name: "chat" }, async (s) => {
        s.setInput([{ role: "user", content: question }]).setModel({ provider: "openai", name: "gpt-5-mini", parameters: { temperature: 0.2 } });
        s.setUsage({ input_tokens: 812, output_tokens: 164 }).setOutput(reply);
      });
      await span({ kind: "agent", name: "booking" }, async (s) => {
        s.setAgent({ name: "booking" }).setAttribute("attempts", 1);
        await span({ kind: "tool", name: "book" }, async (tool) => {
          tool.setTool({ name: "book_consultation", call_id: "call_1", arguments: { slot: "10:00", email: "ana@halvia.example" } });
          tool.setError({ type: "SlotTaken", message: "That slot is taken" });
        });
      });
      feedback({ traceId: getCurrentTraceId()!, score: 1, comment: "Thanks, ana@halvia.example", userId: "p_2209" });
      return reply;
    });
    await answer(question);
    await flush();
    const all = h.sent() as Array<Record<string, any>>;
    // Ids become names and times go, so that two runs can be compared. Here the feedback leaves before the turn ends.
    const names = new Map(all.map((e) => [e.id, e.type === "trace" ? "T" : e.type === "feedback" ? "F" : e.name]));
    const got = all.map(({ started_at, ended_at, ...e }) => {
      for (const field of ["id", "trace_id", "parent_id"]) if (e[field]) e[field] = names.get(e[field]);
      return e;
    });
    const want = JSON.parse(readFileSync(fileURLToPath(new URL("../../testdata/turn.json", import.meta.url)), "utf8")).events;
    const order = (events: any[]) => [...events].sort((a, b) => (a.id < b.id ? -1 : 1));
    expect(order(got)).toEqual(order(want));
  });
});
