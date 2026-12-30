# Changelog

All notable changes to the `caudals` npm package. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the package
follows [Semantic Versioning](https://semver.org/).

## 0.3.1 (2026-12-30)

- The first model call of an app written with ES modules is recorded. `init()`
  now patches those copies of the libraries at once, as it did with CommonJS,
  in Node 20.19, 22.12 and later. An older Node still needs `await ready()`
  before the first call.
- `evaluate` gives your agent every question both as `messages` and as `text`,
  however the dataset holds it. A question written as a text came without
  `messages`, so an agent that read them failed on it.
- With `simulateUser`, your agent answers the first message that the question
  brings before the simulated user writes another.
- "Could not reach" says why when a name has several addresses.
- `caudals datasets push` says when nothing changed and there is no new
  version.

## 0.3.0 (2026-12-27)

- `playground()` offers a function to the playground of Caudals, and
  `caudals serve` leaves it running: people ask it questions and change its
  parameters from there, and nothing on your computer is open to the internet.
- The command line reaches the whole API. `caudals issues`, `versions`, `rules`,
  `documents`, `metrics`, `evaluations`, `topics`, `users`, `questions`,
  `alerts`, `automations` and `dashboards` have a `list`, and issues can be
  read, closed and opened again.
- `caudals release` puts a version live when it meets the conditions of its
  agent. With `--check` it only says whether it can, for CI.
- `caudals api GET /agents/patient-agent/topics` calls any endpoint and prints
  its answer, with JSON, files and pages.
- `caudals run` is the same as `caudals eval run`.
- `CaudalsClient.request` can send a file with `content` and `contentType`.

## 0.2.0 (2026-12-24)

- `caudals login` signs in through the browser: it opens a page, you compare a
  code and approve, and the key is saved without anybody seeing or copying it.
  If the command is stopped while it waits, running it again continues the same
  request.
- `caudals login --api-key -` asks for a key you already have, hidden, or reads
  it from a pipe. Before, `caudals login` did this without the option.

## 0.1.1 (2026-12-24)

- Published from GitHub Actions with a provenance statement, so npm shows the
  commit and the workflow each file was built from. No change in the code.

## 0.1.0 (2026-12-24)

First release.

- `init()`, `trace()`, `span()`, `startSpan()`, `session()`, `feedback()`,
  `agentConfig()`, `getCurrentSpan()`, `getCurrentTraceId()`, `flush()`,
  `shutdown()` and `stats()` over the Caudals Trace Protocol, with
  `AsyncLocalStorage` context, batching, retries, gzip, a 10,000-event buffer,
  `mask`, `sampleRate` and `CAUDALS_ENABLED`.
- Integrations: `openai` (chat completions, responses, embeddings, streams),
  `@anthropic-ai/sdk` (messages and streams), the AI SDK 7 telemetry
  integration and an OpenTelemetry-compatible tracer for AI SDK 4 to 6, a
  LangChain.js and LangGraph callback handler, an OpenAI Agents SDK tracing
  processor, and `CaudalsSpanExporter` for OpenTelemetry and Mastra.
- `evaluate()` and `metric()` for evaluations in code and CI, with code
  metrics, multi-turn scenarios through `simulateUser`, and `assertThreshold()`.
  A code metric that throws or returns something that is not a verdict fails
  the case.
- The `caudals` command line: `login`, `logout`, `agents`, `datasets`,
  `eval run`, `traces tail` and `results`.
- ES modules and CommonJS builds with type declarations, Node 18 or later, no
  runtime dependencies.
