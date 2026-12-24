# Changelog

All notable changes to the `caudals` Python package. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the package
follows [Semantic Versioning](https://semver.org/).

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
