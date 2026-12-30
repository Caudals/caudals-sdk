import { AsyncLocalStorage } from "node:async_hooks";
import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  CaudalsCallbackHandler,
  CaudalsSpanExporter,
  CaudalsTelemetryIntegration,
  CaudalsTracingProcessor,
  caudalsTracer,
  init,
  instrumentOpenAI,
  instrumentOpenAIAgents,
  ready,
  registerVercelAITelemetry,
  span,
  trace,
  type ReadableSpanLike,
} from "../src/index.js";
import { normalizeSpanId, normalizeTraceId } from "../src/ids.js";
import { loadEsmNow } from "../src/integrations/index.js";
import type { CaudalsOtelSpan } from "../src/integrations/vercel-ai.js";
import { flush } from "../src/state.js";
import { CHAT_COMPLETION, fakeOpenAIModule } from "./fakes.js";
import { captureLogger, TEST_KEY, setupHarness } from "./helpers.js";

const h = setupHarness();
type Event = Record<string, unknown>;

function byName(events: Event[]): Record<string, Event> {
  return Object.fromEntries(events.map((e) => [String(e.name), e]));
}

/** Runs `fn` as if inside a LangChain run, the way LangChain's own AsyncLocalStorage marks it. */
function insideLangChainRun<T>(parentRunId: string, fn: () => T): T {
  const key = Symbol.for("ls:tracing_async_local_storage");
  const g = globalThis as Record<symbol, unknown>;
  const als = (g[key] as AsyncLocalStorage<unknown> | undefined) ?? new AsyncLocalStorage<unknown>();
  g[key] = als;
  const config = { callbacks: { getParentRunId: () => parentRunId } };
  return als.run({ extra: { [Symbol.for("lc:child_config")]: config } }, fn);
}

describe("LangChain callback handler", () => {
  it("builds the tree from run ids, with the LangGraph thread as the session", async () => {
    h.setup();
    const handler = new CaudalsCallbackHandler();
    const graph = randomUUID();
    const node = randomUUID();
    const model = randomUUID();
    const tool = randomUUID();
    const retriever = randomUUID();
    const hidden = randomUUID();
    const human = { content: "Can I book a consultation for Monday?", _getType: () => "human" };
    // The argument order LangChain's CallbackManager uses at run time.
    handler.handleChainStart({ id: ["langgraph", "CompiledStateGraph"] }, { messages: [human] }, graph, undefined, [], { thread_id: "conv-2041" }, undefined, "LangGraph");
    handler.handleChainStart({ id: ["langgraph", "RunnableCallable"] }, { messages: [human] }, node, graph, ["graph:step:1"], { thread_id: "conv-2041", langgraph_node: "agent", langgraph_step: 1 }, undefined, "agent");
    handler.handleChainStart({ id: ["langgraph", "ChannelWrite"] }, {}, hidden, node, ["langsmith:hidden"], {}, undefined, "ChannelWrite<agent>");
    handler.handleRetrieverStart({ id: ["retrievers", "HalviaPolicies"] }, "booking policy", retriever, node, [], {}, "policies");
    handler.handleRetrieverEnd([{ pageContent: "Consultations can be booked up to 14 days ahead.", metadata: { source: "policy.pdf", score: 0.82 }, id: "doc-1" }], retriever);
    handler.handleChatModelStart(
      { id: ["langchain", "chat_models", "openai", "ChatOpenAI"] },
      [[human]],
      model,
      node,
      { invocation_params: { model: "gpt-5-mini", temperature: 0.2 } },
      [],
      { ls_provider: "openai", ls_model_name: "gpt-5-mini" },
    );
    handler.handleLLMEnd(
      {
        generations: [[{ text: "", message: { content: "", tool_calls: [{ id: "call_1", name: "book_consultation", args: { day: "monday" } }], _getType: () => "ai", usage_metadata: { input_tokens: 80, output_tokens: 12 } } }]],
        llmOutput: { model_name: "gpt-5-mini-2026-08-07" },
      },
      model,
    );
    handler.handleToolStart({ id: ["tools", "book_consultation"] }, '{"day":"monday"}', tool, node, [], {}, "book_consultation", "call_1");
    handler.handleToolEnd({ content: "Booked for Monday 09:00", tool_call_id: "call_1", _getType: () => "tool" }, tool);
    handler.handleChainEnd({}, hidden);
    handler.handleChainEnd({ messages: [human, { content: "Booked for Monday at 09:00.", _getType: () => "ai" }] }, node);
    handler.handleChainEnd({ messages: [human, { content: "Booked for Monday at 09:00.", _getType: () => "ai" }] }, graph);
    await flush();

    const traces = h.sent("trace");
    expect(traces).toHaveLength(1);
    expect(traces[0]).toMatchObject({ name: "LangGraph", session_id: "conv-2041" });
    expect(h.sent("session")).toMatchObject([{ id: "conv-2041", agent: "patient-agent" }]);
    const spans = byName(h.sent("span"));
    expect(Object.keys(spans).sort()).toEqual(["LangGraph", "agent", "book_consultation", "chat gpt-5-mini", "policies"]);
    expect(spans.agent).toMatchObject({ kind: "chain", parent_id: spans.LangGraph.id, attributes: { langgraph_node: "agent", langgraph_step: 1 } });
    expect(spans.policies).toMatchObject({
      kind: "retrieval",
      parent_id: spans.agent.id,
      retrieval: { query: "booking policy", documents: [{ id: "doc-1", content: "Consultations can be booked up to 14 days ahead.", score: 0.82, source: "policy.pdf" }] },
    });
    expect(spans["chat gpt-5-mini"]).toMatchObject({
      kind: "llm",
      parent_id: spans.agent.id,
      input: [{ role: "user", content: "Can I book a consultation for Monday?" }],
      model: { provider: "openai", name: "gpt-5-mini", parameters: { temperature: 0.2 } },
      usage: { input_tokens: 80, output_tokens: 12 },
    });
    expect(spans.book_consultation).toMatchObject({
      kind: "tool",
      parent_id: spans.agent.id,
      tool: { name: "book_consultation", call_id: "call_1", arguments: { day: "monday" }, result: "Booked for Monday 09:00" },
    });
    expect(spans.LangGraph.output).toEqual({
      messages: [
        { role: "user", content: "Can I book a consultation for Monday?" },
        { role: "assistant", content: "Booked for Monday at 09:00." },
      ],
    });
  });

  it("nests under the current trace and lets a provider call fill the model span", async () => {
    h.setup();
    const { module, OpenAI } = fakeOpenAIModule({ chat: { value: CHAT_COMPLETION } });
    instrumentOpenAI(module);
    const client = new OpenAI();
    const handler = new CaudalsCallbackHandler();
    await trace("answer", async () => {
      const chain = randomUUID();
      const model = randomUUID();
      handler.handleChainStart({ id: ["RunnableSequence"] }, { question: "dizzy" }, chain, undefined, [], {});
      handler.handleChatModelStart({ id: ["ChatOpenAI"] }, [[{ role: "user", content: "dizzy" }]], model, chain, { invocation_params: { model: "gpt-5-mini" } }, [], {});
      // ChatOpenAI calls the openai package inside the chain's run.
      await insideLangChainRun(chain, () => client.chat.completions.create({ model: "gpt-5-mini", messages: [{ role: "user", content: "dizzy" }] }));
      handler.handleLLMEnd({ generations: [[{ text: "Common and often harmless." }]] }, model);
      handler.handleChainEnd({ answer: "Common and often harmless." }, chain);
    })();
    await flush();
    const traces = h.sent("trace");
    expect(traces).toHaveLength(1);
    const spans = h.sent("span");
    expect(spans.map((s) => s.name).sort()).toEqual(["RunnableSequence", "chat gpt-5-mini"]);
    const llm = spans.find((s) => s.kind === "llm") as Event;
    expect(llm).toMatchObject({ output: "Common and often harmless.", usage: { input_tokens: 812, output_tokens: 164 }, model: { name: "gpt-5-mini", provider: "openai" } });
    expect(spans.every((s) => s.trace_id === traces[0].id)).toBe(true);
  });

  it("puts code that runs inside a LangChain run under its span", async () => {
    h.setup();
    const handler = new CaudalsCallbackHandler();
    const run = randomUUID();
    handler.handleChainStart({ id: ["RunnableLambda"] }, {}, run, undefined, [], {}, undefined, "lookup");
    insideLangChainRun(run, () => span({ name: "inner step" }, () => 1));
    handler.handleChainEnd({}, run);
    await flush();
    const spans = byName(h.sent("span"));
    expect(spans["inner step"].parent_id).toBe(spans.lookup.id);
  });

  it("records errors and accepts the declared argument order", async () => {
    h.setup();
    const handler = new CaudalsCallbackHandler();
    const root = randomUUID();
    const child = randomUUID();
    handler.handleChainStart({ id: ["Root"] }, {}, root, undefined, [], {}, undefined, "root");
    // (chain, inputs, runId, runType, tags, metadata, runName, parentRunId)
    handler.handleChainStart({ id: ["Child"] }, {}, child, "chain", [], {}, "child", root);
    handler.handleChainError(new Error("graph recursion limit"), child);
    handler.handleChainEnd({}, root);
    await flush();
    const spans = byName(h.sent("span"));
    expect(spans.child).toMatchObject({ parent_id: spans.root.id, status: "error", error: { message: "graph recursion limit" } });
  });

  it("is usable as a plain LangChain handler", () => {
    const handler = new CaudalsCallbackHandler();
    expect(handler.name).toBe("caudals");
    expect(handler.awaitHandlers).toBe(true);
    expect(Object.prototype.hasOwnProperty.call(handler, "handleChainStart")).toBe(true);
    expect(handler.copy()).toBe(handler);
    expect(() => handler.handleChainEnd({}, "unknown-run")).not.toThrow();
  });
});

describe("OpenAI Agents tracing processor", () => {
  const TRACE = "trace_" + "4bf92f3577b34da6a3ce929d0e0e4736";
  const ids = { agent: "span_a1a1a1a1a1a1a1a1a1a1a1a1", gen: "span_b2b2b2b2b2b2b2b2b2b2b2b2", tool: "span_c3c3c3c3c3c3c3c3c3c3c3c3", hand: "span_d4d4d4d4d4d4d4d4d4d4d4d4", guard: "span_e5e5e5e5e5e5e5e5e5e5e5e5" };

  function agentsSpan(spanId: string, parentId: string | null, spanData: Event, extra: Event = {}) {
    return { traceId: TRACE, spanId, parentId, spanData: spanData as Event & { type: string }, startedAt: "2026-12-19T09:12:03.120Z", endedAt: "2026-12-19T09:12:04.720Z", error: null, ...extra };
  }

  it("turns agents, model calls, tools, handoffs and guardrails into spans", async () => {
    h.setup();
    const processor = new CaudalsTracingProcessor();
    const t = { traceId: TRACE, name: "Patient workflow", groupId: "conv-2041", metadata: { channel: "web" } };
    await processor.onTraceStart(t);
    const agent = agentsSpan(ids.agent, null, { type: "agent", name: "Patient agent", tools: ["lookup_slots"], handoffs: ["Booking agent"] });
    const generation = agentsSpan(ids.gen, ids.agent, {
      type: "generation",
      model: "gpt-5-mini",
      model_config: { temperature: 0.2 },
      input: [{ role: "user", content: "Book me for Monday" }],
      output: [{ role: "assistant", content: null, tool_calls: [{ name: "lookup_slots" }] }],
      usage: { input_tokens: 90, output_tokens: 14 },
    });
    const tool = agentsSpan(ids.tool, ids.agent, { type: "function", name: "lookup_slots", input: '{"day":"monday"}', output: '["09:00","11:30"]' });
    const guard = agentsSpan(ids.guard, ids.agent, { type: "guardrail", name: "no_diagnosis", triggered: false });
    const handoff = agentsSpan(ids.hand, ids.agent, { type: "handoff", from_agent: "Patient agent", to_agent: "Booking agent" });
    for (const s of [agent, generation, tool, guard, handoff]) await processor.onSpanStart(s);
    await processor.onFunctionToolCallId(tool, "call_42");
    for (const s of [generation, tool, guard, handoff, agent]) await processor.onSpanEnd(s);
    await processor.onTraceEnd(t);
    await flush();

    const [tr] = h.sent("trace");
    expect(tr).toMatchObject({
      id: "4bf92f3577b34da6a3ce929d0e0e4736",
      name: "Patient workflow",
      session_id: "conv-2041",
      metadata: { channel: "web" },
      input: [{ role: "user", content: "Book me for Monday" }],
      output: [{ role: "assistant", content: null, tool_calls: [{ name: "lookup_slots" }] }],
    });
    expect(h.sent("session")).toHaveLength(1);
    const spans = byName(h.sent("span"));
    expect(spans["Patient agent"]).toMatchObject({
      id: normalizeSpanId(ids.agent),
      kind: "agent",
      agent: { name: "Patient agent", handoff_to: "Booking agent" },
      attributes: { tools: ["lookup_slots"], handoffs: ["Booking agent"] },
    });
    expect(spans["Patient agent"].parent_id).toBeUndefined();
    expect(spans["chat gpt-5-mini"]).toMatchObject({
      kind: "llm",
      parent_id: normalizeSpanId(ids.agent),
      model: { provider: "openai", name: "gpt-5-mini", parameters: { temperature: 0.2 } },
      usage: { input_tokens: 90, output_tokens: 14 },
    });
    expect(spans.lookup_slots).toMatchObject({ kind: "tool", tool: { name: "lookup_slots", call_id: "call_42", arguments: { day: "monday" }, result: ["09:00", "11:30"] } });
    expect(spans.no_diagnosis).toMatchObject({ kind: "guardrail", attributes: { triggered: false } });
    expect(spans["handoff to Booking agent"]).toMatchObject({ kind: "handoff", agent: { name: "Patient agent", handoff_to: "Booking agent" } });
    expect(spans.lookup_slots.started_at).toBe("2026-12-19T09:12:03.120Z");
    await processor.shutdown();
  });

  it("records span errors", async () => {
    h.setup();
    const processor = new CaudalsTracingProcessor();
    const t = { traceId: TRACE, name: "Agent workflow" };
    await processor.onTraceStart(t);
    const tool = agentsSpan(ids.tool, null, { type: "function", name: "lookup_slots", input: "{}" }, { error: { message: "Tool timed out", data: { name: "TimeoutError" } } });
    await processor.onSpanStart(tool);
    await processor.onSpanEnd(tool);
    await processor.onTraceEnd(t);
    await flush();
    expect(h.sent("span")[0]).toMatchObject({ status: "error", error: { type: "TimeoutError", message: "Tool timed out" } });
    await processor.shutdown();
  });

  it("becomes a span of the current trace when a run starts inside one", async () => {
    h.setup();
    const processor = new CaudalsTracingProcessor();
    await trace("handle message", async () => {
      const t = { traceId: TRACE, name: "Agent workflow" };
      await processor.onTraceStart(t);
      const agent = agentsSpan(ids.agent, null, { type: "agent", name: "Patient agent" });
      await processor.onSpanStart(agent);
      await processor.onSpanEnd(agent);
      await processor.onTraceEnd(t);
    })();
    await flush();
    const traces = h.sent("trace");
    expect(traces).toHaveLength(1);
    const spans = byName(h.sent("span"));
    expect(spans["Agent workflow"]).toMatchObject({ kind: "chain", id: normalizeSpanId(TRACE), trace_id: traces[0].id });
    expect(spans["Patient agent"].parent_id).toBe(spans["Agent workflow"].id);
    await processor.shutdown();
  });

  it("puts tool code under the Agents span that runs it, even before the processor hears of it", async () => {
    h.setup();
    const processor = new CaudalsTracingProcessor();
    const key = Symbol.for("openai.agents.core.asyncLocalStorage");
    const als = new AsyncLocalStorage<unknown>();
    (globalThis as Record<symbol, unknown>)[key] = als;
    try {
      const t = { traceId: TRACE, name: "Agent workflow" };
      const tool = agentsSpan(ids.tool, null, { type: "function", name: "lookup_slots" });
      await als.run({ active: true, trace: t, span: tool }, async () => {
        span({ name: "query calendar", kind: "retrieval" }, () => ["09:00"]);
        await processor.onTraceStart(t);
        await processor.onSpanStart(tool);
        await processor.onSpanEnd(tool);
        await processor.onTraceEnd(t);
      });
    } finally {
      delete (globalThis as Record<symbol, unknown>)[key];
    }
    await flush();
    const spans = byName(h.sent("span"));
    expect(spans["query calendar"].parent_id).toBe(normalizeSpanId(ids.tool));
    expect(h.sent("trace")).toHaveLength(1);
    expect(h.sent("trace")[0].id).toBe(normalizeTraceId(TRACE));
    await processor.shutdown();
  });

  it("registers itself once with addTraceProcessor", () => {
    const registered: unknown[] = [];
    const mod = { addTraceProcessor: (p: unknown) => registered.push(p) };
    expect(instrumentOpenAIAgents(mod)).toBe(true);
    expect(instrumentOpenAIAgents({ default: mod })).toBe(true);
    expect(registered).toHaveLength(1);
    expect(registered[0]).toBeInstanceOf(CaudalsTracingProcessor);
    expect(instrumentOpenAIAgents({})).toBe(false);
  });
});

describe("AI SDK", () => {
  it("records AI SDK 7 telemetry events as a call, model and tool spans", async () => {
    h.setup();
    const t = new CaudalsTelemetryIntegration();
    const messages = [{ role: "user", content: "Can I see a doctor today?" }];
    let toolParent: string | undefined;
    await trace("answer", async () => {
      t.onStart({ callId: "c1", operationId: "ai.generateText", functionId: "patient-answer", instructions: "You are Halvia's patient assistant.", messages, metadata: { channel: "web" } });
      t.onLanguageModelCallStart({ callId: "c1", provider: "openai.responses", modelId: "gpt-5-mini", messages });
      await t.executeLanguageModelCall({ callId: "c1", execute: async () => "model output" });
      t.onLanguageModelCallEnd({
        callId: "c1",
        modelId: "gpt-5-mini",
        finishReason: "tool-calls",
        usage: { inputTokens: 50, inputTokenDetails: { noCacheTokens: 40, cacheReadTokens: 10 }, outputTokens: 8, outputTokenDetails: { reasoningTokens: 2 }, totalTokens: 58 },
        content: [{ type: "tool-call", toolCallId: "t1", toolName: "lookup_slots", input: { day: "today" } }],
      });
      t.onToolExecutionStart({ callId: "c1", toolCall: { toolCallId: "t1", toolName: "lookup_slots", input: { day: "today" } } });
      await t.executeTool({
        callId: "c1",
        toolCall: { toolCallId: "t1" },
        execute: async () => span({ name: "calendar query" }, (s) => (toolParent = s.id)),
      });
      t.onToolExecutionEnd({ callId: "c1", toolCall: { toolCallId: "t1", toolName: "lookup_slots" }, toolOutput: { type: "tool-result", output: ["16:30"] } });
      t.onEnd({ callId: "c1", text: "Yes, at 16:30.", totalUsage: { inputTokens: 90, outputTokens: 20 }, finishReason: "stop" });
    })();
    await flush();
    const spans = byName(h.sent("span"));
    expect(spans["patient-answer"]).toMatchObject({
      kind: "chain",
      input: [{ role: "system", content: "You are Halvia's patient assistant." }, ...messages],
      output: "Yes, at 16:30.",
      attributes: { channel: "web", finish_reason: "stop", total_usage: { input_tokens: 90, output_tokens: 20 } },
    });
    expect(spans["chat gpt-5-mini"]).toMatchObject({
      kind: "llm",
      parent_id: spans["patient-answer"].id,
      model: { provider: "openai", name: "gpt-5-mini" },
      usage: { input_tokens: 50, output_tokens: 8, cached_input_tokens: 10, reasoning_tokens: 2 },
      attributes: { finish_reason: "tool-calls" },
      output: { role: "assistant", content: null, tool_calls: [{ id: "t1", name: "lookup_slots", arguments: { day: "today" } }] },
    });
    expect(spans.lookup_slots).toMatchObject({ kind: "tool", parent_id: spans["patient-answer"].id, tool: { name: "lookup_slots", call_id: "t1", arguments: { day: "today" }, result: ["16:30"] } });
    expect(spans["calendar query"].parent_id).toBe(spans.lookup_slots.id);
    expect(toolParent).toBe(spans["calendar query"].id);
  });

  it("keeps no more than 10,000 calls that never said they ended", async () => {
    h.setup();
    const t = new CaudalsTelemetryIntegration();
    for (let i = 0; i <= 10_000; i++) t.onStart({ callId: `c${i}`, operationId: "ai.streamText", functionId: `call ${i}` });
    t.onEnd({ callId: "c0", text: "late" });
    await flush();
    // The oldest made room: it was sent as it was, without waiting for its end.
    expect(h.sent("span").map((s) => s.name)).toEqual(["call 0"]);
    expect(h.sent("span")[0]).not.toHaveProperty("output");
  });

  it("respects recordInputs and recordOutputs and records failures", async () => {
    h.setup();
    const t = new CaudalsTelemetryIntegration();
    t.onStart({ callId: "c2", operationId: "ai.streamText", messages: [{ role: "user", content: "secret" }], recordInputs: false, recordOutputs: false });
    t.onError({ callId: "c2", error: Object.assign(new Error("No output generated"), { name: "NoOutputGeneratedError" }) });
    await flush();
    const [s] = h.sent("span");
    expect(s.input).toBeUndefined();
    expect(s).toMatchObject({ name: "ai.streamText", status: "error", error: { type: "NoOutputGeneratedError" } });
  });

  it("registers in the AI SDK 7 global registry once", () => {
    const g = globalThis as Record<string, unknown>;
    delete g.AI_SDK_TELEMETRY_INTEGRATIONS;
    registerVercelAITelemetry();
    registerVercelAITelemetry();
    expect(g.AI_SDK_TELEMETRY_INTEGRATIONS).toHaveLength(1);
  });

  it("works as an OpenTelemetry tracer for AI SDK 4 to 6", async () => {
    h.setup();
    const tracer = caudalsTracer();
    await trace("answer", async () => {
      await tracer.startActiveSpan("ai.generateText", { attributes: { "operation.name": "ai.generateText", "ai.telemetry.functionId": "patient-answer" } }, async (outer: CaudalsOtelSpan) => {
        outer.setAttributes({ "ai.prompt": '{"prompt":"Can I see a doctor today?"}', "ai.telemetry.metadata.channel": "web" });
        await tracer.startActiveSpan("ai.generateText.doGenerate", async (inner: CaudalsOtelSpan) => {
          inner.setAttributes({
            "ai.model.id": "gpt-5-mini",
            "ai.model.provider": "openai.chat",
            "ai.settings.temperature": 0.2,
            "ai.settings.maxRetries": 2,
            "ai.prompt.messages": JSON.stringify([{ role: "user", content: "Can I see a doctor today?" }]),
            "ai.response.text": "Yes, at 16:30.",
            "ai.response.finishReason": "stop",
            "ai.usage.promptTokens": 40,
            "ai.usage.completionTokens": 9,
          });
          inner.end();
        });
        const tool = tracer.startSpan("ai.toolCall", { attributes: { "ai.toolCall.name": "lookup_slots", "ai.toolCall.id": "t1", "ai.toolCall.args": '{"day":"today"}' } });
        tool.setStatus({ code: 2, message: "calendar offline" });
        tool.end();
        outer.setAttribute("ai.response.text", "Yes, at 16:30.");
        outer.end();
      });
    })();
    await flush();
    const spans = byName(h.sent("span"));
    expect(spans["patient-answer"]).toMatchObject({ kind: "chain", input: { prompt: "Can I see a doctor today?" }, output: "Yes, at 16:30.", attributes: { channel: "web", operation: "ai.generateText" } });
    expect(spans["chat gpt-5-mini"]).toMatchObject({
      kind: "llm",
      parent_id: spans["patient-answer"].id,
      model: { provider: "openai", name: "gpt-5-mini", parameters: { temperature: 0.2 } },
      usage: { input_tokens: 40, output_tokens: 9 },
      input: [{ role: "user", content: "Can I see a doctor today?" }],
      output: { role: "assistant", content: "Yes, at 16:30." },
    });
    expect(spans.lookup_slots).toMatchObject({ kind: "tool", status: "error", error: { message: "calendar offline" }, tool: { name: "lookup_slots", call_id: "t1", arguments: { day: "today" } } });
  });
});

describe("OpenTelemetry exporter", () => {
  function otelSpan(name: string, spanId: string, parent?: string, attributes: Record<string, unknown> = {}): ReadableSpanLike {
    return {
      name,
      kind: 2,
      spanContext: () => ({ traceId: "4bf92f3577b34da6a3ce929d0e0e4736", spanId }),
      parentSpanContext: parent ? { spanId: parent } : undefined,
      startTime: [1_766_135_523, 120_000_000],
      endTime: [1_766_135_524, 720_000_000],
      status: { code: 1 },
      attributes,
      events: [{ name: "gen_ai.choice", time: [1_766_135_524, 0], attributes: { index: 0 } }],
      resource: { attributes: { "service.name": "halvia-api" } },
      instrumentationScope: { name: "@mastra/otel-bridge", version: "1.0.0" },
    };
  }

  it("posts OTLP JSON with the agent and environment resource attributes", async () => {
    h.setup({ environment: "staging" });
    const exporter = new CaudalsSpanExporter({ agent: "patient-agent" });
    const result = await new Promise<{ code: number }>((resolve) =>
      exporter.export(
        [otelSpan("agent run", "00f067aa0ba902b7"), otelSpan("chat gpt-5-mini", "00f067aa0ba902b8", "00f067aa0ba902b7", { "gen_ai.request.model": "gpt-5-mini", "gen_ai.usage.input_tokens": 812, "gen_ai.request.temperature": 0.2 })],
        resolve,
      ),
    );
    expect(result.code).toBe(0);
    const [post] = h.api.requestsTo("/otlp/v1/traces");
    expect(post.headers.authorization).toBe(`Bearer ${TEST_KEY}`);
    const body = post.body as { resourceSpans: Array<{ resource: { attributes: Array<{ key: string; value: Record<string, unknown> }> }; scopeSpans: Array<{ scope: unknown; spans: Array<Record<string, unknown>> }> }> };
    const resource = Object.fromEntries(body.resourceSpans[0].resource.attributes.map((a) => [a.key, a.value]));
    expect(resource).toEqual({
      "service.name": { stringValue: "halvia-api" },
      "caudals.agent": { stringValue: "patient-agent" },
      "deployment.environment.name": { stringValue: "staging" },
    });
    const [scope] = body.resourceSpans[0].scopeSpans;
    expect(scope.scope).toEqual({ name: "@mastra/otel-bridge", version: "1.0.0" });
    expect(scope.spans[1]).toMatchObject({
      traceId: "4bf92f3577b34da6a3ce929d0e0e4736",
      spanId: "00f067aa0ba902b8",
      parentSpanId: "00f067aa0ba902b7",
      kind: 3,
      startTimeUnixNano: "1766135523120000000",
      endTimeUnixNano: "1766135524720000000",
      status: { code: 1 },
    });
    expect(scope.spans[1].attributes).toEqual([
      { key: "gen_ai.request.model", value: { stringValue: "gpt-5-mini" } },
      { key: "gen_ai.usage.input_tokens", value: { intValue: "812" } },
      { key: "gen_ai.request.temperature", value: { doubleValue: 0.2 } },
    ]);
    await exporter.shutdown();
  });

  it("reports a failure to the callback and stops after shutdown", async () => {
    h.setup();
    h.api.failNext("/otlp/v1/traces", 400);
    const exporter = new CaudalsSpanExporter({ agent: "patient-agent" });
    const failed = await new Promise<{ code: number }>((resolve) => exporter.export([otelSpan("x", "00f067aa0ba902b7")], resolve));
    expect(failed.code).toBe(1);
    await exporter.shutdown();
    const after = await new Promise<{ code: number }>((resolve) => exporter.export([otelSpan("x", "00f067aa0ba902b7")], resolve));
    expect(after.code).toBe(1);
  });
});

describe("init", () => {
  it("instruments the modules it is given, and never throws", async () => {
    const { module, OpenAI } = fakeOpenAIModule({ chat: { value: CHAT_COMPLETION } });
    const logs: Array<{ level: string; message: string }> = [];
    init({
      apiKey: TEST_KEY,
      baseUrl: h.api.url,
      agent: "patient-agent",
      flushIntervalMs: 60_000,
      logger: captureLogger(logs),
      autoInstrument: false,
      instrumentModules: { openai: module, anthropic: { nothing: true }, openaiAgents: 42 },
    });
    await ready();
    await new OpenAI().chat.completions.create({ model: "gpt-5-mini", messages: [] });
    await flush();
    expect(h.sent("span")).toHaveLength(1);
    expect(() => init({ sampleRate: Number.NaN, mask: 3 as never, logger: captureLogger(logs) })).not.toThrow();
  });

  it("records the first call after init() in an app with ES modules, without waiting", async () => {
    // Only a newer Node can load an ES module at once; the others wait for ready().
    if (!(process.features as { require_module?: boolean }).require_module) return;
    const app = mkdtempSync(join(tmpdir(), "caudals-esm-")), cwd = process.cwd();
    const dir = join(app, "node_modules", "openai"), slow = join(app, "node_modules", "slow");
    for (const d of [dir, slow]) mkdirSync(d, { recursive: true });
    writeFileSync(join(app, "package.json"), "{}");
    writeFileSync(join(dir, "package.json"), JSON.stringify({ name: "openai", version: "6.0.0", type: "module", exports: { ".": { import: "./index.mjs" } } }));
    writeFileSync(join(dir, "index.mjs"), `
      class Completions { async create() { return ${JSON.stringify(CHAT_COMPLETION)}; } }
      class OpenAI { constructor() { this.chat = { completions: new Completions() }; } }
      OpenAI.Chat = { Completions }; OpenAI.Completions = Completions;
      export { OpenAI, OpenAI as default };`);
    writeFileSync(join(slow, "index.mjs"), "await new Promise((r) => setTimeout(r, 1)); export const late = true;");
    try {
      process.chdir(app);
      init({ apiKey: TEST_KEY, baseUrl: h.api.url, agent: "patient-agent", flushIntervalMs: 60_000, logger: captureLogger([]) });
      const { OpenAI } = createRequire(join(dir, "package.json"))(join(dir, "index.mjs")) as ReturnType<typeof fakeOpenAIModule>;
      await new OpenAI().chat.completions.create({ model: "gpt-5-mini", messages: [] });
      expect(loadEsmNow({ dir: slow, manifest: { exports: "./index.mjs" } })).toBeUndefined();
    } finally {
      process.chdir(cwd);
      rmSync(app, { recursive: true, force: true });
    }
    await flush();
    expect(h.sent("span").filter((s) => s.kind === "llm")).toHaveLength(1);
  });

  it("finds nothing to auto-instrument outside an app and still resolves ready()", async () => {
    init({ apiKey: TEST_KEY, baseUrl: h.api.url, agent: "patient-agent", flushIntervalMs: 60_000, logger: captureLogger([]) });
    await expect(ready()).resolves.toBeUndefined();
  });
});
