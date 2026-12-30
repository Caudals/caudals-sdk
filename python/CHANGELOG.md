# Changelog

All notable changes to the `caudals` Python package. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the package
follows [Semantic Versioning](https://semver.org/).

## 0.3.2 (2026-12-30)

- `evaluate` sends what your function returns beside the text: `tool_calls`
  (`[{"name", "arguments", "result"}]`), `context` (the text of each passage),
  `usage` (`input_tokens`, `output_tokens`, `cost_usd`) and `latency_ms`. The
  metrics about tools and searches could not be scored from code. The tool
  calls of OpenAI and LangChain, and those in `messages`, are read too. A key
  of the wrong shape is an error of its case that says what is wrong.
- `evaluate` and `@caudals.playground` read an answer that comes as a
  generator, a stream or an HTTP response. The text was the name of the object.
- `trace` follows a generator, a coroutine or a future that a function returns
  until it ends. It ended the trace at once and recorded the object's name.
- A trace never holds the insides of a stream, or the headers of an HTTP
  request or response.
- The whole text of a long stream is recorded. It was cut after 1,000 pieces.
- Half an emoji, as a text cut in the wrong place has, lost every event sent
  with it and stopped `evaluate`.
- Results with long passages go in several calls when one would be too large,
  and requests with text that is not Latin stay under the limit.
- The SDK says how many events were not sent when a program ends without
  reaching Caudals.
- `caudals … | head` ends without an error, and with the exit code of the
  command.
- The command line says so when the base URL is not the API. It said that
  there was nothing yet, with exit code 0.
- `caudals results` shows why a case could not be judged. It failed on it.
- `caudals datasets push` reads files that start with a byte order mark, and a
  file that cannot be read or written is a usage error.
- A broken answer from a proxy is retried and explained.
- Lists show `-` where there is nothing.

## 0.3.1 (2026-12-30)

- `evaluate` gives your agent every question both as `messages` and as `text`,
  however the dataset holds it. A question written as a text reached a function
  with a `question` or `messages` parameter empty.
- With `simulate_user`, your agent answers the first message that the question
  brings before the simulated user writes another.
- `caudals datasets push` says when nothing changed and there is no new
  version.

## 0.3.0 (2026-12-27)

- `@caudals.playground` offers a function to the playground of Caudals, and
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
- `Client.request` can send a file with `content` and `content_type`.

## 0.2.0 (2026-12-24)

- `caudals login` signs in through the browser: it opens a page, you compare a
  code and approve, and the key is saved without anybody seeing or copying it.
  If the command is stopped while it waits, running it again continues the same
  request.
- `caudals login --api-key -` asks for a key you already have, hidden, or reads
  it from a pipe. Before, `caudals login` did this without the option.

## 0.1.0 (2026-12-24)

First release.

- `caudals.init()`, `@caudals.trace`, `caudals.span()`, `caudals.session()`,
  `caudals.feedback()`, `caudals.agent_config()`, `flush()` and `shutdown()`
  over the Caudals Trace Protocol, with batching, retries, gzip, a 10,000-event
  buffer, `mask`, `sample_rate` and `CAUDALS_ENABLED`.
- Auto-instrumentation for OpenAI, Anthropic, Google GenAI, Amazon Bedrock,
  Mistral, Cohere, LiteLLM, LangChain and LangGraph, LlamaIndex, the OpenAI
  Agents SDK, CrewAI, Pydantic AI, DSPy and Haystack.
- `caudals.otel.add_caudals_exporter()` to send OpenTelemetry spans from
  libraries that only speak OpenTelemetry (the `otel` extra).
- `caudals.evaluate()` and `caudals.aevaluate()` for evaluations in code and
  CI, with code metrics (`@caudals.metric`) and simulated users for
  multi-turn scenario cases. A code metric that raises or returns something
  that is not a verdict fails the case.
- The `caudals` command line: `login`, `logout`, `agents`, `datasets`,
  `eval run`, `traces tail` and `results`.
