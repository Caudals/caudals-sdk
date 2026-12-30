# Changelog

All notable changes to the `caudals` npm package. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the package
follows [Semantic Versioning](https://semver.org/).

## 0.3.2 (2026-12-30)

- `evaluate` sends what your function returns beside the text: `toolCalls`
  (`[{ name, arguments, result }]`), `context` (the text of each passage),
  `usage` (`input_tokens`, `output_tokens`, `cost_usd`) and `latencyMs`. The
  metrics about tools and searches could not be scored from code. The tool
  calls of OpenAI, LangChain and the AI SDK, and those in `messages`, are read
  too. A field of the wrong shape is an error of its case that says what is
  wrong. New types: `AgentAnswer` and `ToolCall`.
- `trace()` around a function that returns a stream records its text once it
  ends: what `streamText` of the AI SDK returns, a `ReadableStream`, a
  `Response`, a Node.js stream or an async iterable. You get back the same
  object, and nothing is read before you read it. The trace held the insides of
  the object.
- `evaluate` and `playground()` read an answer that comes as a stream or a
  `Response`.
- The SDK and the command line use `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY`.
- A program ends a few seconds after its work when Caudals cannot be reached,
  and says how many events were not sent. It could wait for minutes.
- A flush stops at the first request that nobody answers and keeps the rest for
  the next one. It dropped them all, one request after another.
- Results with long passages go in several calls when one would be too large,
  and the evaluation is cancelled when its results cannot be sent.
- `caudals agents` and `caudals datasets list` show dates, not whole
  timestamps, and rates have one decimal, as in the Python command. `--json`
  has not changed.
- `caudals … | head` ends without an error. Ctrl-C while a command waits ends
  with 130, not 0; `traces tail` still ends with 0.
- The command line says so when the base URL is not the API. It said that
  there was nothing yet, with exit code 0.
- `--agent --json` says that the agent is missing. It looked for an agent
  called `--json`.
- `caudals results` shows why a case could not be judged, `traces tail` no
  longer repeats traces after 50,000, and `datasets push` reads files that
  start with a byte order mark.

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
