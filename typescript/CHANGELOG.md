# Changelog

All notable changes to the `caudals` npm package. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the package
follows [Semantic Versioning](https://semver.org/).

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
