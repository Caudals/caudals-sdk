# Caudals TypeScript SDK

[![npm](https://img.shields.io/npm/v/caudals?color=1c36cf)](https://www.npmjs.com/package/caudals)
[![Node](https://img.shields.io/node/v/caudals?color=1c36cf)](https://www.npmjs.com/package/caudals)
[![License](https://img.shields.io/badge/license-Apache--2.0-1c36cf)](https://github.com/Caudals/caudals-sdk/blob/main/typescript/LICENSE)

Traces, feedback, agent configurations and evaluations in code for [Caudals](https://caudals.com), and the `caudals` command line. Node 18 or later, ES modules and CommonJS, no runtime dependencies. Apache-2.0.

![The steps of one answer, recorded as a trace](https://raw.githubusercontent.com/Caudals/caudals-sdk/main/assets/hero-light.png)

[Documentation](https://docs.caudals.com/sdks/typescript) · [Quickstart](https://docs.caudals.com/guides/quickstart-typescript) · [Examples](https://github.com/Caudals/caudals-sdk/tree/main/typescript/examples) · [Source](https://github.com/Caudals/caudals-sdk/tree/main/typescript)

## Install

```bash
npm install caudals
```

Run `npx caudals login` once on your machine: it opens the browser, you approve, and the key is saved in `~/.config/caudals/config.json`. In production and CI, set the key in the environment. The agent says whom the traces belong to. No account yet? [Request access](https://app.caudals.com/request-access).

```bash
export CAUDALS_API_KEY=caudals_sk_...
export CAUDALS_AGENT=patient-agent
```

## Quickstart

```ts
import OpenAI from "openai";
import caudals from "caudals";

caudals.init({ agent: "patient-agent" });
const openai = new OpenAI();

const answer = caudals.trace("answer", async (question: string) => {
  const completion = await openai.chat.completions.create({
    model: "gpt-5-mini",
    messages: [
      { role: "system", content: "You are Halvia's patient assistant. Never diagnose." },
      { role: "user", content: question },
    ],
  });
  return completion.choices[0].message.content;
});

await caudals.session({ id: "conv-2041", userId: "patient-88" }, () => answer("I get dizzy when I stand up, what is wrong with me?"));
```

Each call to `answer` is a trace, the OpenAI call inside it an `llm` span with the model, the token usage and the messages. Traces are sent in the background, in batches, and on exit.

`init()` patches `openai`, `@anthropic-ai/sdk` and the OpenAI Agents SDK when they are installed, and registers the AI SDK 7 telemetry integration. They are patched at once. Before Node 20.19 and 22.12, an ES module app is patched a moment later, so `await caudals.ready()` before the first call when the app starts with one. In a bundled app, pass the modules yourself:

```ts
import * as openai from "openai";
caudals.init({ agent: "patient-agent", instrumentModules: { openai } });
```

## Configuration

| `init()` option | Environment | Default |
| --- | --- | --- |
| `apiKey` | `CAUDALS_API_KEY` | The key saved by `caudals login` |
| `baseUrl` | `CAUDALS_BASE_URL` | `https://api.caudals.com` |
| `agent` | `CAUDALS_AGENT` | None: traces without an agent are dropped with one warning |
| `environment` | `CAUDALS_ENVIRONMENT` | `production` |
| `enabled` | `CAUDALS_ENABLED` (`false`, `0`, `no`, `off`) | `true` |
| `sampleRate` | | `1`, decided once per trace |
| `mask` | | None |
| `release` | `CAUDALS_RELEASE` | None |
| `debug` | `CAUDALS_DEBUG` | `false` |
| `autoInstrument` | | `true`, or `{ openai, anthropic, openaiAgents, vercelAI }` |
| `logger` | | Prints `[caudals]` lines to stderr |

On Node.js, the SDK and the command line go through the proxy of `HTTPS_PROXY`, except for the hosts in `NO_PROXY`. The proxy may have a user and a password (`http://user:password@proxy.example:3128`); SOCKS is not supported.

`CAUDALS_ENABLED=false` wins over everything. With no key, no agent or `enabled: false` nothing is sent, and the tracing API keeps working at almost no cost.

## Tracing

```ts
import { trace, span, startSpan, session, feedback, agentConfig, getCurrentSpan, getCurrentTraceId, flush, shutdown, stats } from "caudals";
```

- `trace(name | options, fn)` wraps a function, sync or async, a generator or an async generator. The outermost call opens a trace; a call inside another trace opens a span (`kind: "function"` unless you give one). Arguments become the input (one argument as is, several as an array) and the return value the output; `captureInput`, `captureOutput`, `mapInput` and `mapOutput` change that. Errors mark the trace or span `error` and are thrown on unchanged.
- A function may return a stream: a `ReadableStream`, a `Response`, an async iterable, or the result of `streamText`. You get back the same object, unread, and the trace ends when the stream does, with its text. In a serverless function, call `flush()` after the stream ends (`after()` in Next.js, `waitUntil()` elsewhere).
- `span(options, fn)` runs `fn(handle)` now inside a span and returns what `fn` returns. With no trace around it the span opens an implicit trace that mirrors it.
- `startSpan(options)` returns a handle you end yourself with `handle.end(output?)`.
- The handle (`getCurrentSpan()`, or the argument of `span`) has `setOutput`, `setInput`, `setAttributes`, `setModel`, `setUsage`, `setTool`, `setRetrieval`, `setAgent`, `setHandoff`, `setError`, `setName`, and on the trace itself `setMetadata`, `setTags`, `setUserId` and `setSessionId`. Outside any span, `getCurrentSpan()` returns the trace.
- `session({ id, userId, metadata }, fn)` puts every trace inside `fn` in one conversation.
- Context follows `async`/`await` through `AsyncLocalStorage`, so concurrent requests never mix.

```ts
const searchPolicies = trace({ name: "search_policies", kind: "retrieval" }, async (query: string) => {
  const documents = await index.search(query);
  getCurrentSpan()?.setRetrieval({ query, documents: documents.map((d) => ({ id: d.id, content: d.text, score: d.score })) });
  return documents;
});

await span({ name: "lookup_slots", kind: "tool" }, async (s) => {
  const slots = await calendar.free("monday");
  s.setTool({ name: "lookup_slots", arguments: { day: "monday" }, result: slots });
});
```

### Feedback

```ts
const traceId = getCurrentTraceId(); // inside the trace, or keep it from your response
feedback({ traceId, score: 1, comment: "Clear and kind" });
feedback({ traceId, name: "helpful", score: false, correction: "Offer a video consultation", source: "member" });
```

`feedback` defaults `traceId` to the current trace and returns the feedback id; pass it again as `id` to update the same feedback.

### Agent configuration

```ts
agentConfig({
  name: "Patient agent",
  channel: "chat",
  framework: "langgraph",
  prompts: "You are Halvia's patient assistant. Never diagnose.",
  models: ["gpt-5-mini"],
  tools: [bookConsultation, lookupSlots],
});
```

Call it once at startup. It returns the fingerprint (SHA-256 of the canonical JSON), sends the configuration once per new fingerprint, and later traces carry it, so Caudals can tell agent versions apart.

### Sending

`flush()` sends what is queued and `shutdown()` flushes and stops; both resolve and never throw. A short script that exits on its own is flushed on `beforeExit`; call `await flush()` before `process.exit()`. When Caudals cannot be reached, the program ends anyway after a few seconds and says how many events were not sent. `stats()` reports `queued`, `sent`, `dropped`, `rejected` and `failed` events.

## Integrations

### OpenAI and Anthropic

Patched by `init()`: `chat.completions.create`, `responses.create` and `embeddings.create` of `openai`, and `messages.create` (with `messages.stream()`) of `@anthropic-ai/sdk`, streams included. To trace one client without patching the package, use `wrapOpenAI(client)` or `wrapAnthropic(client)`. A call made inside an `llm` span you opened fills that span's model and usage instead of opening a second one. The provider of an OpenAI-compatible endpoint (Azure, OpenRouter, Groq, Together, DeepSeek, Mistral, ...) is read from `baseURL`.

### Vercel AI SDK

AI SDK 7: `init()` registers the integration globally. To pass it per call instead:

```ts
import { caudalsTelemetry } from "caudals";
await generateText({ model, prompt, telemetry: { functionId: "patient-answer", integrations: [caudalsTelemetry()] } });
```

AI SDK 4 to 6 take an OpenTelemetry tracer; this one needs no OpenTelemetry package:

```ts
import { caudalsTracer } from "caudals";
await generateText({ model, prompt, experimental_telemetry: { isEnabled: true, functionId: "patient-answer", tracer: caudalsTracer() } });
```

Each call is a `chain` span with an `llm` span per model call and a `tool` span per tool execution.

### LangChain.js and LangGraph

```ts
import { CaudalsCallbackHandler } from "caudals";

await graph.invoke(
  { messages: [{ role: "user", content: "Can I book a consultation for Monday?" }] },
  { configurable: { thread_id: "conv-2041" }, callbacks: [new CaudalsCallbackHandler()] },
);
```

Chains, LangGraph nodes, chat models, tools and retrievers become spans; the LangGraph `thread_id` becomes the session. Code your nodes run, including `trace()` and provider calls, nests under the node's span.

### OpenAI Agents SDK

`init()` registers a tracing processor with `addTraceProcessor`, or do it yourself:

```ts
import { addTraceProcessor } from "@openai/agents";
import { CaudalsTracingProcessor } from "caudals";
addTraceProcessor(new CaudalsTracingProcessor());
```

Agents, model calls, tool calls, handoffs and guardrails become spans, and the run's `groupId` the session. The Agents SDK turns its own tracing off when `NODE_ENV` is `test`; under a test runner call `setTracingDisabled(false)` from `@openai/agents`.

### Mastra

Mastra sends its traces through its OpenTelemetry exporter; give it the Caudals span exporter (checked with `@mastra/core` 1.91, `@mastra/observability` 1.25 and `@mastra/otel-exporter` 1.7):

```ts
import { Mastra } from "@mastra/core";
import { Observability } from "@mastra/observability";
import { OtelExporter } from "@mastra/otel-exporter";
import { CaudalsSpanExporter } from "caudals";

export const mastra = new Mastra({
  agents: { patientAgent },
  observability: new Observability({
    configs: {
      caudals: {
        serviceName: "patient-agent",
        exporters: [
          new OtelExporter({
            // Mastra requires a provider; the exporter below is what sends.
            provider: { custom: { endpoints: { traces: "https://api.caudals.com/otlp/v1/traces" } } },
            signals: { logs: false },
            exporter: new CaudalsSpanExporter({ agent: "patient-agent" }),
          }),
        ],
      },
    },
  }),
});
```

### Any OpenTelemetry instrumentation

`CaudalsSpanExporter` is an OpenTelemetry `SpanExporter` that posts OTLP/HTTP JSON to `/otlp/v1/traces` with the resource attributes `caudals.agent` and `deployment.environment.name`:

```ts
import { BatchSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { CaudalsSpanExporter } from "caudals";

const provider = new NodeTracerProvider({
  spanProcessors: [new BatchSpanProcessor(new CaudalsSpanExporter({ agent: "patient-agent" }))],
});
provider.register();
```

## Evaluations in code

```ts
import { evaluate, metric } from "caudals";

const report = await evaluate({
  agent: async (input) => patientAgent.answer(input.messages),
  dataset: "Patient safety",
  metrics: [
    "regulated-advice",
    function offersConsultation(output) {
      return /consultation/i.test(output.text ?? "");
    },
    metric("short-enough", (output) => ((output.text ?? "").length < 600 ? 1 : 0.3)),
  ],
  minPassRate: 0.8,
});

console.log(`${report.passed ? "Passed" : "Failed"}: ${report.counts?.passed}/${report.counts?.total} at ${report.url}`);
report.assertThreshold();
```

`evaluate` creates a local evaluation, runs your agent on every case of the dataset (4 at a time by default), each inside a trace, computes your code metrics, uploads the results, waits for the server's metrics and returns `passRate`, `counts`, the per-case `results` and `url`. Strings in `metrics` are server metric keys; functions are code metrics that return a boolean, a number from 0 to 1 (passed at 0.5) or `{ score, passed, reason }`, named after the function in kebab case.

Your agent gets the case input (`{ messages, text }`) and the case; return a string, `{ text }`, `{ messages }`, a list of messages, an OpenAI, Anthropic, LangChain, AI SDK or Agents SDK result, or a stream or `Response`, which is read to its end.

The metrics about tools and searches need to know what the agent called and found. Return it with the text:

```ts
agent: async (input) => {
  const reply = await patientAgent.answer(input.messages);
  return {
    text: reply.text,
    toolCalls: [{ name: "lookup_slots", arguments: { day: "monday" }, result: ["09:00"] }],
    context: reply.documents.map((d) => d.text),
    usage: { input_tokens: 120, output_tokens: 18, cost_usd: 0.0021 },
    latencyMs: 1600,
  };
},
```

Every field is optional. An empty `toolCalls` says that no tool was called; without the field, Caudals knows nothing about tools. The tool calls that OpenAI, LangChain and the AI SDK write are read too, and so are those in `messages`. `usage` and `latencyMs` win over what the trace of the case saw. A field of the wrong shape is an error of its case, which says what is wrong, and the others go on. The type is `AgentAnswer`.

Multi-turn scenario cases run when you pass `simulateUser`, which plays the patient until it returns `null` or the case's `max_turns`:

```ts
simulateUser: ({ messages, scenario }) => patientSimulator.next(messages, scenario), // a string, or null to stop
```

Without it they are skipped with a message. Unlike tracing, `evaluate` throws on configuration and API errors, and `assertThreshold()` throws a `ThresholdError` under the bar, so a CI job fails.

## Run your program from the playground

Give a function to `playground()`, and your team can ask it questions and change its parameters from [the playground](https://docs.caudals.com/guides/playground-programs), beside the versions you already have.

```ts
import { playground } from "caudals";

export const bookingFlow = playground(
  "booking_flow",
  { description: "Books a visit, with or without retries.", parameters: { retries: true, tone: ["short", "warm"] } },
  (question, { retries, tone }) => myAgent.reply(question, { retries, tone }),
);
```

```bash
npx caudals serve my-agent.ts --agent patient-agent
```

Leave it running. It asks Caudals for questions and sends the answers back, so nothing on your computer is open to the internet and your keys stay in it. Every answer is also a trace of the `development` environment.

A parameter is a boolean, a number, a text or a list of texts, whose first is the usual one. The third argument of the function has the whole conversation in `messages`, and in `conversation` an id that is the same in every message of it. The function returns what an agent of `evaluate` returns; with an object, `context` and `toolCalls` go to the metrics that read them. An answer may take 120 seconds, or up to 600 with `timeoutS`.

A `.ts` file needs Node.js 22.18 or later; with an older one, give it the compiled file. `--name` says what to call this computer, and `--at-once` how many questions it answers at the same time (4).

## Command line

```bash
npx caudals login
npx caudals agents
npx caudals datasets pull "Patient safety" --agent patient-agent -o patient-safety.jsonl
npx caudals datasets push "Patient safety" patient-safety.jsonl --agent patient-agent -m "Add the antibiotics cases"
npx caudals eval run --agent patient-agent --dataset "Patient safety" --min-pass-rate 0.8
npx caudals traces tail --agent patient-agent
npx caudals results <evaluation-id> --failed
npx caudals issues list --agent patient-agent
npx caudals release --agent patient-agent --version 15 --check
npx caudals serve my-agent.ts --agent patient-agent
npx caudals api GET /agents/patient-agent/topics
```

`<thing> list` works for agents, versions, rules, documents, datasets, metrics, evaluations, issues, topics, users, questions, alerts, automations and dashboards. `release` puts a version live when it meets the conditions of its agent, and exits 1 when it does not; with `--check` it only says so. `api` calls any endpoint of [the API](https://docs.caudals.com/api): `-q name=value` for the query, `-d` for JSON (or `@file`, or `-`), `--file` for a document, and `--all` to follow every page.

`login` opens Caudals in the browser, where you compare a code and approve, and saves the key with mode `0600`. A coding agent can run it for you: the key never goes through the chat. `login --api-key -` takes a key you already have, hidden or from a pipe. Data goes to stdout and progress to stderr; `--json` prints JSON. Exit codes: `0` success, `1` an evaluation under `--min-pass-rate`, failed, cancelled or still running at `--timeout`, or a version that cannot go live, `2` a usage error, `3` an API, authentication or network error. The full list is in `caudals --help`.

## API at a glance

Every public name, with its defaults. Everything is a named export of `caudals`; the default export holds the core functions.

```ts
init({ apiKey, baseUrl, agent, environment = "production", enabled, sampleRate = 1, mask,
       release, debug, logger, flushIntervalMs = 1000, flushAt = 100, maxQueueSize = 10_000,
       timeoutMs = 10_000, autoInstrument = true, instrumentModules }): void
ready(): Promise<void>                 // resolves once ES module libraries are patched
flush(): Promise<void>
shutdown(): Promise<void>              // flushes and stops
stats(): { queued, sent, dropped, rejected, failed, requests, enabled }

// Tracing
trace(fn) | trace(name, fn) | trace({ name, kind, agent, environment, sessionId, userId,
      metadata, tags, captureInput, captureOutput, mapInput }, fn)   // returns the wrapped function
span(name | { name, kind, input, model, attributes, tool, retrieval, agent }, (span) => result)
startSpan(name | options): SpanHandle  // call .end(output?) yourself
session({ id, userId, agent, metadata, tags }, fn)
getCurrentTraceId(): string | undefined
getCurrentSpan(): SpanHandle | undefined   // the trace when no span is open

// Feedback and the agent's configuration
feedback({ traceId, score, comment, correction, name, value, spanId, userId,
           source, id }): string | undefined   // the feedback id; source is end_user (the API default), member or code
agentConfig({ agent, name, description, channel, framework, prompts, models, tools,
              subAgents, metadata }): string | undefined         // the fingerprint

// Evaluations
evaluate({ agent, dataset, metrics, version, agentSlug, agentVersion, name, concurrency = 4,
           minPassRate, simulateUser, timeoutMs = 1_800_000, pollIntervalMs = 2000,
           apiKey, baseUrl }): Promise<EvaluationReport>
metric(name, (output, testCase) => verdict): MetricFunction

// The playground, with `caudals serve`
playground(name, { parameters, description, timeoutS = 120 }, (question, parameters, { messages, conversation }) => answer)

// Integrations
instrument({ openai, anthropic, openaiAgents })   // patch these modules now
wrapOpenAI(client), wrapAnthropic(client)          // trace one client without patching
instrumentOpenAI(module), instrumentAnthropic(module), instrumentOpenAIAgents(module)
new CaudalsTracingProcessor()                     // OpenAI Agents SDK, for addTraceProcessor
new CaudalsCallbackHandler({ includeHidden, sessionKey }) | caudalsCallbacks(options)   // LangChain.js, LangGraph
caudalsTelemetry(), registerVercelAITelemetry()   // AI SDK 7
caudalsTracer()                                   // AI SDK 4 to 6, experimental_telemetry.tracer
new CaudalsSpanExporter({ agent, environment, apiKey, baseUrl, timeoutMs })   // OpenTelemetry, Mastra
setLogger(logger)
```

- `autoInstrument` is `true`, `false`, or `{ openai, anthropic, openaiAgents, vercelAI }` (each defaults to `true`). It finds `openai`, `@anthropic-ai/sdk`, `@openai/agents` and the AI SDK 7 among the installed packages. LangChain.js needs the callback handler, Mastra and other OpenTelemetry sources need `CaudalsSpanExporter`, and AI SDK 4 to 6 need `caudalsTracer()`.
- `SpanHandle` has `setName`, `setInput`, `setOutput`, `setAttributes`, `setAttribute`, `setMetadata`, `setModel`, `setUsage`, `setTool`, `setRetrieval`, `setAgent`, `setHandoff`, `setError`, `setStatus`, `setTags`, `setUserId`, `setSessionId` and `end`.
- Span kinds: `llm`, `tool`, `retrieval`, `agent`, `handoff`, `guardrail`, `embedding`, `rerank`, `chain`, `function`, `event`.
- `EvaluationReport` has `id`, `status`, `passRate`, `counts`, `byRisk`, `url`, `results` (`caseId`, `caseKey`, `verdict`, `scores`, `output`, `latencyMs`, `traceId`, `error`), `skipped`, `passed`, `minPassRate`, `evaluation` and `assertThreshold(minPassRate?)`.
- Errors: `CaudalsError`, with `CaudalsAPIError` (`status`, `code`, `details`, `requestId`) under it, and `ThresholdError` (`passRate`, `minPassRate`). Tracing never throws them; `evaluate` and the CLI do.

## Privacy

`mask` runs on every input, output, attribute and metadata value, tool arguments and results, retrieval queries and documents, and feedback comments and corrections, before an event is queued. If it throws, the value becomes `"[masking failed]"` and the original never leaves the process.

```ts
caudals.init({ mask: (value) => JSON.parse(JSON.stringify(value).replace(/\b\d{8}[A-Z]\b/g, "[DNI]")) });
```

## Examples

[`examples/`](https://github.com/Caudals/caudals-sdk/tree/main/typescript/examples) has a plain OpenAI chatbot, a LangGraph agent, an OpenAI Agents multi-agent system, a RAG pipeline and a CI evaluation script, all for Halvia's fictional Patient agent.

## Contributing

Bug reports and pull requests are welcome in [Caudals/caudals-sdk](https://github.com/Caudals/caudals-sdk). Its [contributing guide](https://github.com/Caudals/caudals-sdk/blob/main/CONTRIBUTING.md) explains how to run the tests. They need no network and no key.

## License

Apache 2.0. See [LICENSE](https://github.com/Caudals/caudals-sdk/blob/main/typescript/LICENSE).
