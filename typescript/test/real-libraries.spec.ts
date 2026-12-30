/**
 * Smoke tests against the real libraries in `.real/` (not part of the package;
 * install them with `npm install --prefix .real`). They are skipped when the
 * folder is missing. Every call goes to a local fake server with fake keys:
 * nothing reaches a real model or API.
 */
import { existsSync } from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { createRequire } from "node:module";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  CaudalsCallbackHandler,
  CaudalsTracingProcessor,
  caudalsTelemetry,
  evaluate,
  init,
  instrumentAnthropic,
  instrumentOpenAI,
  ready,
  span,
  trace,
} from "../src/index.js";
import { esmEntry, findPackage } from "../src/integrations/index.js";
import { flush } from "../src/state.js";
import { ANTHROPIC_EVENTS, ANTHROPIC_MESSAGE, CHAT_CHUNKS, CHAT_COMPLETION } from "./fakes.js";
import { captureLogger, TEST_KEY, setupHarness } from "./helpers.js";

type Loose = any;
type Event = Record<string, unknown>;

const REAL = fileURLToPath(new URL("../.real/", import.meta.url));
const available = existsSync(join(REAL, "node_modules", "openai"));
const realRequire = createRequire(join(REAL, "package.json"));

/** Imports a package (or one of its subpaths) from `.real` as an ES module. */
async function load(name: string, subpath = "."): Promise<Loose> {
  const pkg = findPackage(name, realRequire);
  if (!pkg) throw new Error(`${name} is not installed in .real`);
  let file: string | undefined;
  if (subpath === ".") file = esmEntry(pkg);
  else {
    const target = (pkg.manifest.exports as Record<string, Loose>)[subpath];
    const rel = typeof target === "string" ? target : (target?.import?.default ?? target?.import ?? target?.default);
    file = join(pkg.dir, String(rel));
  }
  return import(pathToFileURL(String(file)).href);
}

const h = setupHarness();
let fake: { url: string; server: Server; requests: Array<{ path: string; body: Event }> };

function sse(res: ServerResponse, events: unknown[], named = false): void {
  res.writeHead(200, { "Content-Type": "text/event-stream" });
  for (const e of events) {
    if (named) res.write(`event: ${(e as Event).type as string}\n`);
    res.write(`data: ${JSON.stringify(e)}\n\n`);
  }
  if (!named) res.write("data: [DONE]\n\n");
  res.end();
}

function responsesReply(body: Event): Event {
  const input = Array.isArray(body.input) ? (body.input as Event[]) : [];
  const toolDone = input.some((item) => item.type === "function_call_output");
  const output = toolDone
    ? [{ type: "message", id: "msg_2", role: "assistant", status: "completed", content: [{ type: "output_text", text: "Monday at 09:00 is free. Shall I book it?", annotations: [] }] }]
    : [{ type: "function_call", id: "fc_1", call_id: "call_1", name: "lookup_slots", arguments: '{"day":"monday"}', status: "completed" }];
  return {
    id: toolDone ? "resp_2" : "resp_1",
    object: "response",
    created_at: 1766135523,
    status: "completed",
    model: "gpt-5-mini-2026-08-07",
    output,
    usage: { input_tokens: 120, output_tokens: 18, total_tokens: 138, input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 0 } },
  };
}

async function handleFake(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const chunks: Buffer[] = [];
  for await (const c of req) chunks.push(c as Buffer);
  const body = (chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {}) as Event;
  const path = new URL(req.url ?? "/", "http://fake").pathname;
  fake.requests.push({ path, body });
  const json = (value: unknown) => {
    res.writeHead(200, { "Content-Type": "application/json", "x-request-id": "req_fake" });
    res.end(JSON.stringify(value));
  };
  if (path === "/v1/chat/completions") return body.stream ? sse(res, CHAT_CHUNKS) : json(CHAT_COMPLETION);
  if (path === "/v1/responses") return json(responsesReply(body));
  if (path === "/v1/embeddings") return json({ object: "list", data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }], model: "text-embedding-3-small", usage: { prompt_tokens: 3, total_tokens: 3 } });
  if (path === "/v1/messages") {
    if (body.stream) return sse(res, ANTHROPIC_EVENTS, true);
    return json(ANTHROPIC_MESSAGE);
  }
  res.writeHead(404, { "Content-Type": "application/json" });
  res.end(JSON.stringify({ error: { message: "not found" } }));
}

beforeAll(async () => {
  if (!available) return;
  const server = createServer((req, res) => void handleFake(req, res));
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  fake = { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, server, requests: [] };
});

afterAll(async () => {
  if (available) await new Promise<void>((resolve) => fake.server.close(() => resolve()));
});

function names(events: Event[]): string[] {
  return events.map((e) => String(e.name)).sort();
}

describe.skipIf(!available)("with the real libraries", () => {
  it("openai: chat, streams, embeddings, and asResponse()/withResponse() still work", async () => {
    h.setup();
    const mod = await load("openai");
    instrumentOpenAI(mod);
    const client = new mod.OpenAI({ apiKey: "sk-test-fake", baseURL: `${fake.url}/v1`, maxRetries: 0 });
    await trace("answer", async () => {
      await client.chat.completions.create({ model: "gpt-5-mini", messages: [{ role: "user", content: "dizzy" }] });
      const stream = await client.chat.completions.create({ model: "gpt-5-mini", messages: [{ role: "user", content: "dizzy" }], stream: true });
      let text = "";
      for await (const chunk of stream) text += chunk.choices[0]?.delta?.content ?? "";
      expect(text).toBe("Feeling dizzy is common.");
      await client.embeddings.create({ model: "text-embedding-3-small", input: "dizzy" });
      const raw = await client.chat.completions.create({ model: "gpt-5-mini", messages: [] }).asResponse();
      expect(raw.status).toBe(200);
      const { data, response } = await client.chat.completions.create({ model: "gpt-5-mini", messages: [] }).withResponse();
      expect(data.choices[0].message.content).toContain("dizzy");
      expect(response.status).toBe(200);
    })();
    await flush();
    const spans = h.sent("span");
    expect(spans.filter((s) => s.kind === "llm").length).toBeGreaterThanOrEqual(3);
    const streamed = spans.find((s) => (s.attributes as Event | undefined)?.stream === true) as Event;
    expect(streamed).toMatchObject({ usage: { input_tokens: 40, output_tokens: 12 }, output: { content: "Feeling dizzy is common." } });
    expect(spans.find((s) => s.kind === "embedding")).toMatchObject({ model: { provider: "openai-compatible", name: "text-embedding-3-small" }, usage: { input_tokens: 3 } });
  });

  it("@anthropic-ai/sdk: messages.create and messages.stream()", async () => {
    h.setup();
    const mod = await load("@anthropic-ai/sdk");
    instrumentAnthropic(mod);
    const client = new mod.Anthropic({ apiKey: "sk-ant-test-fake", baseURL: fake.url, maxRetries: 0 });
    await trace("triage", async () => {
      const message = await client.messages.create({ model: "claude-sonnet-5-5", max_tokens: 100, messages: [{ role: "user", content: "Chest pain" }] });
      expect(message.content[0].text).toContain("emergency");
      const final = await client.messages.stream({ model: "claude-sonnet-5-5", max_tokens: 100, messages: [{ role: "user", content: "Chest pain" }] }).finalMessage();
      expect(final.stop_reason).toBe("tool_use");
    })();
    await flush();
    const spans = h.sent("span");
    expect(spans).toHaveLength(2);
    expect(spans[0]).toMatchObject({ usage: { input_tokens: 550, output_tokens: 20, cached_input_tokens: 400 } });
    expect(spans[1]).toMatchObject({ attributes: { stream: true, stop_reason: "tool_use" }, usage: { output_tokens: 25 } });
  });

  it("LangGraph: nodes, the model and code inside a node, with thread_id as the session", async () => {
    h.setup();
    const { StateGraph, MessagesAnnotation, START, END } = await load("@langchain/langgraph");
    const { FakeListChatModel } = await load("@langchain/core", "./utils/testing");
    const model = new FakeListChatModel({ responses: ["A doctor can see you on Monday at 09:00."] });
    const graph = new StateGraph(MessagesAnnotation)
      .addNode("retrieve", async () => {
        span({ name: "search policies", kind: "retrieval" }, (s) => s.setRetrieval({ query: "booking", documents: [{ id: "p1", content: "Book up to 14 days ahead." }] }));
        return {};
      })
      .addNode("agent", async (state: Loose) => ({ messages: [await model.invoke(state.messages)] }))
      .addEdge(START, "retrieve")
      .addEdge("retrieve", "agent")
      .addEdge("agent", END)
      .compile();
    const result = await graph.invoke(
      { messages: [{ role: "user", content: "Can I book for Monday?" }] },
      { configurable: { thread_id: "conv-2041" }, callbacks: [new CaudalsCallbackHandler()] },
    );
    expect(result.messages.at(-1).content).toContain("Monday");
    await flush();
    const traces = h.sent("trace");
    expect(traces).toHaveLength(1);
    expect(traces[0].session_id).toBe("conv-2041");
    const spans = h.sent("span");
    const byName = Object.fromEntries(spans.map((s) => [String(s.name), s]));
    expect(byName.retrieve).toBeDefined();
    expect(byName.agent).toBeDefined();
    expect(byName["search policies"].parent_id).toBe(byName.retrieve.id);
    const llm = spans.find((s) => s.kind === "llm") as Event;
    expect(llm.parent_id).toBe(byName.agent.id);
    expect(llm.output).toEqual({ role: "assistant", content: "A doctor can see you on Monday at 09:00." });
    expect(spans.every((s) => s.trace_id === traces[0].id)).toBe(true);
  });

  it("OpenAI Agents SDK: agent, tool, model calls and code inside a tool, with no duplicate model spans", async () => {
    h.setup();
    const agents = await load("@openai/agents");
    const openai = await load("openai");
    instrumentOpenAI(openai);
    const processor = new CaudalsTracingProcessor();
    agents.setTraceProcessors([processor]);
    agents.setTracingDisabled(false);
    const client = new openai.OpenAI({ apiKey: "sk-test-fake", baseURL: `${fake.url}/v1`, maxRetries: 0 });
    const lookupSlots = agents.tool({
      name: "lookup_slots",
      description: "Free consultation slots for a day",
      parameters: { type: "object", properties: { day: { type: "string" } }, required: ["day"], additionalProperties: false },
      strict: true,
      execute: async (input: { day: string }) => span({ name: "calendar query", kind: "retrieval" }, () => [`${input.day} 09:00`]),
    });
    const agent = new agents.Agent({
      name: "Patient agent",
      instructions: "You help Halvia patients book consultations.",
      model: new agents.OpenAIResponsesModel(client, "gpt-5-mini"),
      tools: [lookupSlots],
    });
    const runner = new agents.Runner({ groupId: "conv-2041", workflowName: "Patient workflow" });
    const result = await runner.run(agent, "Can I book for Monday?");
    expect(result.finalOutput).toContain("Monday");
    await processor.forceFlush();
    await flush();
    const traces = h.sent("trace");
    expect(traces).toHaveLength(1);
    expect(traces[0].session_id).toBe("conv-2041");
    const spans = h.sent("span");
    const byName = Object.fromEntries(spans.map((s) => [String(s.name), s]));
    expect(byName["Patient agent"]).toMatchObject({ kind: "agent" });
    expect(byName.lookup_slots).toMatchObject({ kind: "tool", tool: { name: "lookup_slots", arguments: { day: "monday" }, call_id: "call_1" } });
    expect(byName["calendar query"].parent_id).toBe(byName.lookup_slots.id);
    const llm = spans.filter((s) => s.kind === "llm");
    // Two model calls, each one span: the Agents SDK's response span, filled by the openai patch.
    expect(llm).toHaveLength(2);
    for (const s of llm) expect(s).toMatchObject({ model: { name: "gpt-5-mini-2026-08-07" }, usage: { input_tokens: 120, output_tokens: 18 } });
    expect(fake.requests.filter((r) => r.path === "/v1/responses")).toHaveLength(2);
    await processor.shutdown();
  });

  it("AI SDK 7: generateText with a tool, through the telemetry integration", async () => {
    h.setup();
    const ai = await load("ai");
    const { MockLanguageModelV4 } = await load("ai", "./test");
    let calls = 0;
    const usage = { inputTokens: { total: 30, noCache: 30, cacheRead: 0, cacheWrite: 0 }, outputTokens: { total: 6, text: 6, reasoning: 0 } };
    const model = new MockLanguageModelV4({
      modelId: "gpt-5-mini",
      doGenerate: async () => {
        calls += 1;
        if (calls === 1) {
          return { content: [{ type: "tool-call", toolCallId: "t1", toolName: "lookup_slots", input: '{"day":"monday"}' }], finishReason: { unified: "tool-calls", raw: "tool_calls" }, usage, warnings: [] };
        }
        return { content: [{ type: "text", text: "Monday at 09:00 is free." }], finishReason: { unified: "stop", raw: "stop" }, usage, warnings: [] };
      },
    });
    const result = await trace("answer", () =>
      ai.generateText({
        model,
        prompt: "Can I book for Monday?",
        tools: {
          lookup_slots: ai.tool({
            description: "Free slots",
            inputSchema: ai.jsonSchema({ type: "object", properties: { day: { type: "string" } }, required: ["day"] }),
            execute: async ({ day }: { day: string }) => span({ name: "calendar query" }, () => [`${day} 09:00`]),
          }),
        },
        stopWhen: ai.stepCountIs(3),
        telemetry: { functionId: "patient-answer", integrations: [caudalsTelemetry()] },
      }),
    )();
    expect(result.text).toBe("Monday at 09:00 is free.");
    await flush();
    const spans = h.sent("span");
    const byName = Object.fromEntries(spans.map((s) => [String(s.name), s]));
    expect(byName["patient-answer"]).toMatchObject({ kind: "chain", output: "Monday at 09:00 is free." });
    const llm = spans.filter((s) => s.kind === "llm");
    expect(llm).toHaveLength(2);
    for (const s of llm) expect(s).toMatchObject({ parent_id: byName["patient-answer"].id, usage: { input_tokens: 30, output_tokens: 6 } });
    expect(byName.lookup_slots).toMatchObject({ kind: "tool", tool: { name: "lookup_slots", call_id: "t1", arguments: { day: "monday" }, result: ["monday 09:00"] } });
    expect(byName["calendar query"].parent_id).toBe(byName.lookup_slots.id);
    expect(names(spans)).toEqual(["calendar query", "chat gpt-5-mini", "chat gpt-5-mini", "lookup_slots", "patient-answer"]);
  });

  describe("AI SDK 7: what streamText returns, traced", () => {
    const usage = { inputTokens: { total: 30, noCache: 30, cacheRead: 0, cacheWrite: 0 }, outputTokens: { total: 6, text: 6, reasoning: 0 } };
    const finish = (reason = "stop") => ({ type: "finish", finishReason: { unified: reason, raw: reason }, usage });
    const say = (...deltas: string[]) => [{ type: "stream-start", warnings: [] }, { type: "text-start", id: "1" }, ...deltas.map((delta) => ({ type: "text-delta", id: "1", delta })), { type: "text-end", id: "1" }, finish()];

    async function streaming(steps: unknown[][]) {
      const ai = await load("ai");
      const { MockLanguageModelV4 } = await load("ai", "./test");
      let call = 0;
      const model = new MockLanguageModelV4({ modelId: "gpt-5-mini", doStream: async () => ({ stream: ai.simulateReadableStream({ chunks: steps[call++], initialDelayInMs: null, chunkDelayInMs: null }) }) });
      return { ai, model, options: { model, prompt: "Do you open on Mondays?", onError: () => undefined, telemetry: { isEnabled: false } } };
    }

    async function read(stream: AsyncIterable<unknown>): Promise<unknown[]> {
      const out: unknown[] = [];
      for await (const chunk of stream) out.push(chunk);
      return out;
    }

    const readers: Record<string, (result: Loose) => Promise<unknown>> = {
      textStream: async (r) => expect((await read(r.textStream)).join("")).toBe("Yes, from 09:00."),
      stream: async (r) => expect((await read(r.stream)).length).toBeGreaterThan(4),
      text: async (r) => expect(await r.text).toBe("Yes, from 09:00."),
      toUIMessageStreamResponse: async (r) => expect(await r.toUIMessageStreamResponse().text()).toContain("text-delta"),
      toTextStreamResponse: async (r) => expect(await r.toTextStreamResponse().text()).toBe("Yes, from 09:00."),
      "the text and the stream": async (r) => {
        const [text, chunks] = await Promise.all([r.text, read(r.textStream)]);
        expect(chunks.join("")).toBe(text);
      },
    };
    for (const [name, consume] of Object.entries(readers)) {
      it(`records the text once the application reads ${name}`, async () => {
        h.setup();
        const { ai, options } = await streaming([say("Yes, ", "from 09:00.")]);
        let made: unknown;
        const result = trace("answer", () => (made = ai.streamText(options)))() as Loose;
        expect(result).toBe(made);
        await flush();
        expect(h.sent("trace")).toHaveLength(0);
        await consume(result);
        await flush();
        expect(h.sent("trace")).toMatchObject([{ name: "answer", status: "ok", output: "Yes, from 09:00." }]);
      });
    }

    it("records the response of a route handler, and an object", async () => {
      h.setup();
      const route = await streaming([say("Yes, ", "from 09:00.")]);
      const response = await trace("route", async () => route.ai.streamText(route.options).toUIMessageStreamResponse())();
      expect(response).toBeInstanceOf(Response);
      await response.text();
      const shape = await streaming([say('{"open":', "true}")]);
      const schema = shape.ai.jsonSchema({ type: "object", properties: { open: { type: "boolean" } } });
      const object = trace("object", () => shape.ai.streamObject({ ...shape.options, schema }))() as Loose;
      await read(object.partialObjectStream);
      await flush();
      expect(h.sent("trace").map((t) => t.output)).toEqual(["Yes, from 09:00.", { open: true }]);
    });

    it("records the tool calls when the answer has no text, and the answer of the last step when it has", async () => {
      h.setup();
      const call = [{ type: "stream-start", warnings: [] }, { type: "tool-call", toolCallId: "t1", toolName: "lookup_slots", input: '{"day":"monday"}' }, finish("tool-calls")];
      const tool = (ai: Loose, execute?: () => unknown) => ({ lookup_slots: ai.tool({ inputSchema: ai.jsonSchema({ type: "object", properties: { day: { type: "string" } } }), ...(execute ? { execute } : {}) }) });
      const one = await streaming([call]);
      await read((trace("asks", () => one.ai.streamText({ ...one.options, tools: tool(one.ai) }))() as Loose).textStream);
      const two = await streaming([call, say("Monday at 09:00.")]);
      await read((trace("answers", () => two.ai.streamText({ ...two.options, tools: tool(two.ai, () => ["09:00"]), stopWhen: two.ai.stepCountIs(3) }))() as Loose).textStream);
      await flush();
      expect(h.sent("trace").map((t) => t.output)).toEqual([
        { role: "assistant", content: null, tool_calls: [{ id: "t1", name: "lookup_slots", arguments: { day: "monday" } }] },
        "Monday at 09:00.",
      ]);
    });

    it("marks a failed answer, and leaves no unhandled rejection when it fails or nobody reads it", async () => {
      const unhandled: unknown[] = [];
      const note = (err: unknown) => void unhandled.push(err);
      process.on("unhandledRejection", note);
      try {
        h.setup();
        const failing = await streaming([[{ type: "stream-start", warnings: [] }, { type: "text-start", id: "1" }, { type: "text-delta", id: "1", delta: "Yes" }, { type: "error", error: new RangeError("model overloaded") }]]);
        await read((trace("fails", () => failing.ai.streamText(failing.options))() as Loose).textStream).catch(() => undefined);
        const unread = await streaming([say("Yes")]);
        trace("unread", () => unread.ai.streamText(unread.options))();
        const broken = await streaming([[{ type: "error", error: new RangeError("model overloaded") }]]);
        trace("broken and unread", () => broken.ai.streamText(broken.options))();
        await new Promise((r) => setTimeout(r, 30));
        await flush();
        expect(h.sent("trace")).toMatchObject([{ name: "fails", status: "error", output: "Yes", error: { type: "RangeError", message: "model overloaded" } }]);
        expect(unhandled).toEqual([]);
      } finally {
        process.removeListener("unhandledRejection", note);
      }
    });

    it("is the answer of evaluate, with its tools", async () => {
      h.setup();
      const report = await evaluate({
        agent: async () => {
          const call = [{ type: "stream-start", warnings: [] }, { type: "tool-call", toolCallId: "t1", toolName: "lookup_slots", input: '{"day":"monday"}' }, finish("tool-calls")];
          const { ai, options } = await streaming([call, say("Monday at 09:00.")]);
          const tools = { lookup_slots: ai.tool({ inputSchema: ai.jsonSchema({ type: "object", properties: { day: { type: "string" } } }), execute: () => ["09:00"] }) };
          return ai.streamText({ ...options, tools, stopWhen: ai.stepCountIs(3) });
        },
        dataset: "4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c",
        pollIntervalMs: 1,
      });
      const { results } = h.api.requestsTo(`/v1/evaluations/${report.id}/results`, "POST")[0].body as { results: Event[] };
      for (const r of results) {
        expect(r.output).toEqual({ text: "Monday at 09:00.", tool_calls: [{ name: "lookup_slots", arguments: { day: "monday" }, result: ["09:00"] }] });
        expect(r.usage).toMatchObject({ input_tokens: 60, output_tokens: 12 });
      }
    });
  });

  it("init() finds the installed libraries and patches both their CommonJS and ES module copies", async () => {
    const cwd = process.cwd();
    process.chdir(REAL);
    try {
      init({ apiKey: TEST_KEY, baseUrl: h.api.url, agent: "patient-agent", flushIntervalMs: 60_000, logger: captureLogger([]) });
      await ready();
    } finally {
      process.chdir(cwd);
    }
    const esm = await load("openai");
    const cjs = realRequire("openai") as Loose;
    expect(esm.OpenAI).not.toBe(cjs.OpenAI);
    for (const mod of [esm, cjs]) {
      const client = new mod.OpenAI({ apiKey: "sk-test-fake", baseURL: `${fake.url}/v1`, maxRetries: 0 });
      await client.chat.completions.create({ model: "gpt-5-mini", messages: [] });
    }
    await flush();
    expect(h.sent("span").filter((s) => s.kind === "llm")).toHaveLength(2);
    expect((globalThis as Record<string, unknown>).AI_SDK_TELEMETRY_INTEGRATIONS).toHaveLength(1);
  });
});
