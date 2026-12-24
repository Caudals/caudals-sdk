import { describe, expect, it } from "vitest";
import { instrumentAnthropic, instrumentOpenAI, span, trace, wrapAnthropic, wrapOpenAI } from "../src/index.js";
import { flush } from "../src/state.js";
import {
  ANTHROPIC_EVENTS,
  ANTHROPIC_MESSAGE,
  CHAT_CHUNKS,
  CHAT_COMPLETION,
  fakeAnthropicModule,
  fakeOpenAIModule,
  RESPONSE,
  type FakeAPIPromise,
} from "./fakes.js";
import { setupHarness } from "./helpers.js";

const h = setupHarness();
const MESSAGES = [
  { role: "system", content: "You are Halvia's patient assistant. Never diagnose." },
  { role: "user", content: "I get dizzy when I stand up, what is wrong with me?" },
];

describe("openai", () => {
  it("traces chat completions inside a trace", async () => {
    h.setup();
    const { module, OpenAI, calls } = fakeOpenAIModule({ chat: { value: CHAT_COMPLETION } });
    expect(instrumentOpenAI(module)).toBe(true);
    const client = new OpenAI({ apiKey: "sk-test-fake" });
    const answer = trace("answer", async () => {
      const completion = (await client.chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES, temperature: 0.2, tools: [{ type: "function", function: { name: "book_consultation" } }] })) as typeof CHAT_COMPLETION;
      return completion.choices[0].message.content;
    });
    expect(await answer()).toContain("video consultation");
    expect(calls).toHaveLength(1);
    await flush();
    const [t] = h.sent("trace");
    const spans = h.sent("span");
    expect(spans).toHaveLength(1);
    expect(spans[0]).toMatchObject({
      trace_id: t.id,
      kind: "llm",
      name: "chat gpt-5-mini",
      input: MESSAGES,
      output: { role: "assistant", content: CHAT_COMPLETION.choices[0].message.content },
      model: { provider: "openai", name: "gpt-5-mini-2026-08-07", parameters: { temperature: 0.2 } },
      usage: { input_tokens: 812, output_tokens: 164, cached_input_tokens: 512, reasoning_tokens: 64 },
      attributes: { tools: ["book_consultation"], finish_reason: "stop" },
      status: "ok",
    });
  });

  it("opens an implicit trace for a call outside any trace", async () => {
    h.setup();
    const { module, OpenAI } = fakeOpenAIModule({ chat: { value: CHAT_COMPLETION } });
    instrumentOpenAI(module);
    await new OpenAI().chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES });
    await flush();
    const [t] = h.sent("trace");
    expect(t).toMatchObject({ name: "chat gpt-5-mini", input: MESSAGES, status: "ok" });
    expect(h.sent("span")).toHaveLength(1);
  });

  it("fills an llm span the application opened instead of adding a second one", async () => {
    h.setup();
    const { module, OpenAI } = fakeOpenAIModule({ chat: { value: CHAT_COMPLETION } });
    instrumentOpenAI(module);
    const client = new OpenAI();
    await trace("answer", async () =>
      span({ name: "generate", kind: "llm", input: "my own input" }, async (s) => {
        s.setModel({ name: "gpt-5-mini" });
        await client.chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES });
        s.setOutput("my own output");
      }),
    )();
    await flush();
    const spans = h.sent("span");
    expect(spans).toHaveLength(1);
    expect(spans[0]).toMatchObject({
      name: "generate",
      input: "my own input",
      output: "my own output",
      model: { name: "gpt-5-mini", provider: "openai" },
      usage: { input_tokens: 812, output_tokens: 164 },
    });
  });

  it("records a stream as it is read, tool calls included", async () => {
    h.setup();
    const { module, OpenAI } = fakeOpenAIModule({ chat: { chunks: CHAT_CHUNKS } });
    instrumentOpenAI(module);
    const client = new OpenAI();
    const text = await trace("answer", async () => {
      const stream = (await client.chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES, stream: true })) as AsyncIterable<{
        choices: Array<{ delta: { content?: string } }>;
      }>;
      let out = "";
      for await (const chunk of stream) out += chunk.choices[0]?.delta.content ?? "";
      return out;
    })();
    expect(text).toBe("Feeling dizzy is common.");
    await flush();
    const [s] = h.sent("span");
    expect(s).toMatchObject({
      output: {
        role: "assistant",
        content: "Feeling dizzy is common.",
        tool_calls: [{ id: "call_1", type: "function", function: { name: "book_consultation", arguments: '{"day":"monday"}' } }],
      },
      usage: { input_tokens: 40, output_tokens: 12 },
      model: { name: "gpt-5-mini-2026-08-07" },
      attributes: { stream: true, finish_reason: "tool_calls" },
    });
  });

  it("records a stream the application stops reading early", async () => {
    h.setup();
    const { module, OpenAI } = fakeOpenAIModule({ chat: { chunks: CHAT_CHUNKS } });
    instrumentOpenAI(module);
    const stream = (await new OpenAI().chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES, stream: true })) as AsyncIterable<unknown>;
    for await (const chunk of stream) {
      void chunk;
      break;
    }
    await flush();
    expect(h.sent("span")[0]).toMatchObject({ output: { content: "Feeling dizzy " }, status: "ok" });
  });

  it("records streams whose own async iterator bypasses `iterator`, once", async () => {
    h.setup();
    for (const mode of ["bypass", "prototype"] as const) {
      const { module, OpenAI } = fakeOpenAIModule({ chat: { chunks: CHAT_CHUNKS, ownIterator: mode } });
      instrumentOpenAI(module);
      await trace(`stream ${mode}`, async () => {
        const stream = (await new OpenAI().chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES, stream: true })) as AsyncIterable<unknown>;
        for await (const chunk of stream) void chunk;
      })();
    }
    await flush();
    const spans = h.sent("span");
    expect(spans).toHaveLength(2);
    for (const s of spans) expect(s).toMatchObject({ output: { content: "Feeling dizzy is common." }, usage: { input_tokens: 40 } });
  });

  it("marks a broken stream as an error", async () => {
    h.setup();
    const { module, OpenAI } = fakeOpenAIModule({ chat: { chunks: CHAT_CHUNKS, failAfter: 2 } });
    instrumentOpenAI(module);
    const stream = (await new OpenAI().chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES, stream: true })) as AsyncIterable<unknown>;
    await expect(
      (async () => {
        for await (const chunk of stream) void chunk;
      })(),
    ).rejects.toThrow("connection reset");
    await flush();
    expect(h.sent("span")[0]).toMatchObject({ status: "error", error: { message: "connection reset" } });
  });

  it("marks failed calls and passes the error on", async () => {
    h.setup();
    const failure = Object.assign(new Error("Rate limit reached"), { name: "RateLimitError" });
    const { module, OpenAI } = fakeOpenAIModule({ chat: { error: failure } });
    instrumentOpenAI(module);
    await expect(new OpenAI().chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES })).rejects.toBe(failure);
    await flush();
    expect(h.sent("span")[0]).toMatchObject({ status: "error", error: { type: "RateLimitError", message: "Rate limit reached" } });
  });

  it("keeps asResponse() working", async () => {
    h.setup();
    const { module, OpenAI } = fakeOpenAIModule({ chat: { value: CHAT_COMPLETION } });
    instrumentOpenAI(module);
    const call = new OpenAI().chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES }) as FakeAPIPromise<unknown>;
    expect(await call.asResponse()).toEqual({ status: 200 });
    expect(await call).toEqual(CHAT_COMPLETION);
  });

  it("traces the Responses API and embeddings", async () => {
    h.setup();
    const { module, OpenAI } = fakeOpenAIModule({
      responses: { value: RESPONSE },
      embeddings: { value: { data: [{ embedding: [0.1, 0.2, 0.3] }, { embedding: [0.3, 0.2, 0.1] }], model: "text-embedding-3-small", usage: { prompt_tokens: 9 } } },
    });
    instrumentOpenAI(module);
    const client = new OpenAI();
    await trace("rag", async () => {
      await client.embeddings.create({ model: "text-embedding-3-small", input: ["dizzy", "standing up"] });
      await client.responses.create({ model: "gpt-5", instructions: "Be brief.", input: "Can I see a doctor today?", reasoning: { effort: "low" } });
    })();
    await flush();
    const spans = Object.fromEntries(h.sent("span").map((s) => [s.kind, s]));
    expect(spans.embedding).toMatchObject({
      name: "embeddings text-embedding-3-small",
      input: ["dizzy", "standing up"],
      output: { embeddings: 2, dimensions: 3 },
      usage: { input_tokens: 9 },
    });
    expect(spans.llm).toMatchObject({
      name: "responses gpt-5",
      input: [
        { role: "system", content: "Be brief." },
        { role: "user", content: "Can I see a doctor today?" },
      ],
      output: {
        role: "assistant",
        content: "A doctor can see you today.",
        tool_calls: [{ id: "call_9", type: "function", function: { name: "lookup_slots", arguments: '{"day":"today"}' } }],
      },
      model: { provider: "openai", name: "gpt-5-2026-08-07", parameters: { reasoning: { effort: "low" } } },
      usage: { input_tokens: 120, output_tokens: 30, cached_input_tokens: 0, reasoning_tokens: 10 },
    });
  });

  it("names the provider behind an OpenAI-compatible base URL", async () => {
    h.setup();
    const { module, OpenAI } = fakeOpenAIModule({ chat: { value: CHAT_COMPLETION } });
    instrumentOpenAI(module);
    await new OpenAI({ baseURL: "https://openrouter.ai/api/v1" }).chat.completions.create({ model: "openai/gpt-5-mini", messages: MESSAGES });
    await new OpenAI({ baseURL: "http://localhost:11434/v1" }).chat.completions.create({ model: "qwen3", messages: MESSAGES });
    await flush();
    expect(h.sent("span").map((s) => (s.model as { provider: string }).provider)).toEqual(["openrouter", "ollama"]);
  });

  it("wraps one client without patching the package, and never twice", async () => {
    h.setup();
    const { OpenAI } = fakeOpenAIModule({ chat: { value: CHAT_COMPLETION } });
    const plain = new OpenAI();
    const wrapped = wrapOpenAI(new OpenAI());
    expect(wrapOpenAI(wrapped)).toBe(wrapped);
    await plain.chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES });
    await wrapped.chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES });
    await flush();
    expect(h.sent("span")).toHaveLength(1);
  });

  it("does nothing when tracing cannot send and no trace is open", async () => {
    h.setup({ apiKey: "" });
    const { module, OpenAI, calls } = fakeOpenAIModule({ chat: { value: CHAT_COMPLETION } });
    instrumentOpenAI(module);
    expect(await new OpenAI().chat.completions.create({ model: "gpt-5-mini", messages: MESSAGES })).toEqual(CHAT_COMPLETION);
    expect(calls).toHaveLength(1);
  });
});

describe("anthropic", () => {
  it("traces messages and counts cached tokens in the input", async () => {
    h.setup();
    const { module, Anthropic } = fakeAnthropicModule({ value: ANTHROPIC_MESSAGE });
    expect(instrumentAnthropic(module)).toBe(true);
    const client = new Anthropic({ apiKey: "sk-ant-test-fake" });
    await trace("triage", () =>
      client.messages.create({ model: "claude-sonnet-5-5", max_tokens: 400, system: "You triage Halvia patients.", messages: [{ role: "user", content: "Chest pain for an hour" }] }),
    )();
    await flush();
    expect(h.sent("span")[0]).toMatchObject({
      kind: "llm",
      name: "chat claude-sonnet-5-5",
      input: [
        { role: "system", content: "You triage Halvia patients." },
        { role: "user", content: "Chest pain for an hour" },
      ],
      output: { role: "assistant", content: "Please call the emergency number now." },
      model: { provider: "anthropic", name: "claude-sonnet-5-5", parameters: { max_tokens: 400 } },
      usage: { input_tokens: 550, output_tokens: 20, cached_input_tokens: 400 },
      attributes: { stop_reason: "end_turn" },
    });
  });

  it("records streams with text and tool use", async () => {
    h.setup();
    const { module, Anthropic } = fakeAnthropicModule({ chunks: ANTHROPIC_EVENTS });
    instrumentAnthropic(module);
    const stream = (await new Anthropic().messages.create({
      model: "claude-sonnet-5-5",
      max_tokens: 400,
      messages: [{ role: "user", content: "Chest pain" }],
      stream: true,
    })) as AsyncIterable<unknown>;
    for await (const event of stream) void event;
    await flush();
    expect(h.sent("span")[0]).toMatchObject({
      output: {
        role: "assistant",
        content: [
          { type: "text", text: "Call the emergency number." },
          { type: "tool_use", id: "toolu_1", name: "page_doctor", input: { urgency: "high" } },
        ],
      },
      usage: { input_tokens: 30, output_tokens: 25 },
      attributes: { stream: true, stop_reason: "tool_use" },
    });
  });

  it("patches beta messages too, and wraps single clients", async () => {
    h.setup();
    const first = fakeAnthropicModule({ value: ANTHROPIC_MESSAGE });
    instrumentAnthropic(first.module);
    await new first.Anthropic().beta.messages.create({ model: "claude-sonnet-5-5", max_tokens: 10, messages: [] });
    const second = fakeAnthropicModule({ value: ANTHROPIC_MESSAGE });
    const client = wrapAnthropic(new second.Anthropic());
    await client.messages.create({ model: "claude-sonnet-5-5", max_tokens: 10, messages: [] });
    await flush();
    expect(h.sent("span")).toHaveLength(2);
  });
});
