# Caudals Python SDK

[![PyPI](https://img.shields.io/pypi/v/caudals?color=1c36cf)](https://pypi.org/project/caudals/)
[![Python](https://img.shields.io/pypi/pyversions/caudals?color=1c36cf)](https://pypi.org/project/caudals/)
[![License](https://img.shields.io/badge/license-Apache--2.0-1c36cf)](https://github.com/Caudals/caudals-sdk/blob/main/python/LICENSE)

Trace, evaluate and monitor AI agents with [Caudals](https://caudals.com).
The SDK records what your agent does in production (every model call, tool,
retrieval and handoff), runs your evaluation datasets against it in code or
CI, and sends feedback from your users. It ships the `caudals` command-line
tool too.

- Python 3.9 or later, no required dependencies.
- Auto-instrumentation for 14 libraries, loaded only when you use them.
- It never raises into your application: if Caudals is down, your agent
  keeps working and the SDK drops what it cannot send.

```bash
pip install caudals
```

![A traced function and the steps it records](https://raw.githubusercontent.com/Caudals/caudals-sdk/main/assets/trace-light.png)

[Documentation](https://docs.caudals.com/sdks/python) ·
[Quickstart](https://docs.caudals.com/guides/quickstart-python) ·
[Examples](https://github.com/Caudals/caudals-sdk/tree/main/python/examples) ·
[Source](https://github.com/Caudals/caudals-sdk/tree/main/python)

## Quickstart

Run `caudals login` once on your machine: it opens the browser, you approve,
and the key is saved for you. In production and CI, create a key in the
Caudals app (*Settings › API keys*) and set `CAUDALS_API_KEY`. No account yet?
[Request access](https://app.caudals.com/request-access).

```python
import caudals
from openai import OpenAI

caudals.init(agent="patient-agent")  # before your LLM clients are used

client = OpenAI()

@caudals.trace
def answer(question: str) -> str:
    completion = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": question}],
    )
    return completion.choices[0].message.content

answer("Can I book a cardiology consultation this week?")
```

Each call of `answer` is a trace, the agent's handling of one request. The
OpenAI call inside it is an `llm` span with the messages, the answer, the
model, its parameters and the token usage.

Scripts that exit right away should call `caudals.shutdown()` (or
`caudals.flush()`) at the end; long-running services need nothing, the SDK
sends in the background and flushes at exit.

### Conversations and users

```python
with caudals.session("conv-2041", user_id="patient-0042"):
    answer("Can I book a consultation?")
    answer("Tuesday at 10 is fine.")
```

Every trace inside the block belongs to session `conv-2041`. Sessions and
the current trace follow `contextvars`, so they work across threads started
with `contextvars.copy_context()`, `asyncio` tasks and `async` generators.

### Your own steps

```python
@caudals.trace(name="triage", kind="agent")
async def triage(messages): ...

with caudals.span(kind="retrieval", name="search_articles") as span:
    documents = search(question)
    span.set_retrieval(query=question, documents=documents)

with caudals.span(kind="tool", name="book_consultation") as span:
    span.set_tool("book_consultation", arguments={"slot": "tue-10"})
    span.set_output(book("tue-10"))
```

The outermost `trace` opens the trace; a `trace` or `span` inside it opens a
span. `trace` works on sync and async functions and generators, and as a
`with` block. It records the arguments as input and the return value as
output (`capture_input=False` and `capture_output=False` turn that off).

A function may also return a generator, a coroutine or a future: the trace ends
when they do, and a generator leaves its text. An HTTP response leaves its body
when it was already read, or its status. The stream object of a library comes
back untouched and leaves no output in the trace; the model call inside has it.

Span kinds: `llm`, `embedding`, `retrieval`, `rerank`, `tool`, `agent`,
`handoff`, `guardrail`, `chain`, `function`.

In a multi-agent system, mark each agent's work with `kind="agent"` and the
transfers with `kind="handoff"`; the framework integrations below do it for
you.

### Feedback

```python
trace_id = caudals.get_current_trace_id()  # inside the trace, or keep Trace.id
caudals.feedback(trace_id, score=1)                           # thumbs up
caudals.feedback(trace_id, score=0, comment="Wrong clinic")   # thumbs down
caudals.feedback(trace_id, correction="Halvia opens at 8:00.", source="member")
```

`score` is `0` to `1` (`True` and `False` work). `source` is `end_user`
(the default), `member` or `code`.

### What the agent is made of

```python
caudals.agent_config(
    prompts={"system": SYSTEM_PROMPT},
    models=[{"provider": "openai", "name": "gpt-5-mini"}],
    tools=[book_consultation, find_slots],  # functions or JSON schemas
)
```

Caudals fingerprints the prompts, models and tools. A new fingerprint is a
new agent version, so you can compare versions and see which one a trace
came from. The fingerprint is computed locally and sent once per process.

## Auto-instrumentation

`caudals.init()` registers a post-import hook for each supported library. A
library is patched when it is imported, before or after `init()`, and a
library you never import is never touched.

| Library | Package | What is traced |
| --- | --- | --- |
| OpenAI | `openai` | Chat completions (with streams and `stream()`), Responses API, embeddings, sync and async. OpenAI-compatible gateways (Azure, OpenRouter, Groq, vLLM...) are named after the client's base URL |
| Anthropic | `anthropic` | Messages (with streams and `stream()`), sync and async |
| Google Gemini | `google-genai` | `generate_content`, its streams, `embed_content`; Gemini API and Vertex AI |
| Amazon Bedrock | `boto3` | `converse`, `converse_stream`, `invoke_model`, `invoke_model_with_response_stream` of `bedrock-runtime` clients |
| Mistral | `mistralai` | Chat `complete` and `stream`, embeddings, sync and async |
| Cohere | `cohere` | v2 and v1 `chat`, `chat_stream`, `embed`, `rerank` |
| LiteLLM | `litellm` | `completion`, `acompletion`, `embedding`, `aembedding`, with the provider and cost LiteLLM reports |
| LangChain and LangGraph | `langchain-core`, `langgraph` | Every run: chains, graphs (as `agent` spans) and their nodes, chat models, tools, retrievers. `thread_id` becomes the session |
| LlamaIndex | `llama-index-core` | Query and chat engines, retrievers, LLMs, embeddings, tools, postprocessors, agents and workflows |
| OpenAI Agents SDK | `openai-agents` | Agents, handoffs, tools, guardrails and model calls, through a tracing processor. `group_id` becomes the session |
| CrewAI | `crewai` | Crews, tasks, agents and tools |
| Pydantic AI | `pydantic-ai` | Agent runs (`run`, `run_sync`, `run_stream`) and tool calls |
| DSPy | `dspy` | Modules, LM calls, tools and embedders, through a process-wide callback |
| Haystack | `haystack-ai` | Pipelines, agents and components by type (generators, retrievers, embedders, rankers, tools) |

Turn on only some: `caudals.init(instrument=["openai", "langgraph"])`; none:
`instrument=False`. `caudals.instrument([...])` and
`caudals.uninstrument([...])` work at any time.

When a framework records a model call and the provider integration sees the
same call, you get one `llm` span, not two.

Notes:

- **OpenAI Agents SDK.** Caudals adds a processor next to the SDK's own
  exporter, so the SDK's tracing must stay on (it is unless
  `OPENAI_AGENTS_DISABLE_TRACING` is set). Without an `OPENAI_API_KEY` the
  SDK prints that it skips its own export; Caudals still receives
  everything.
- **LiteLLM.** The module functions are patched. Code that ran
  `from litellm import completion` before `caudals.init()` keeps the
  original function: call `caudals.init()` first, or use `litellm.completion`.
- **Bedrock.** Clients are patched as botocore creates them: create
  `bedrock-runtime` clients after `caudals.init()`.
- **Haystack.** Caudals installs its tracer only if no other Haystack tracer
  is set. With another one, add
  `caudals.integrations.haystack.CaudalsHaystackTracer()` yourself. Content
  is recorded whatever `HAYSTACK_CONTENT_TRACING_ENABLED` says; use `mask`.
- **Libraries that speak only OpenTelemetry** (OpenLLMetry, OpenInference,
  Vercel-style GenAI spans): `pip install "caudals[otel]"` and send their
  spans to Caudals:

  ```python
  from caudals.otel import add_caudals_exporter
  add_caudals_exporter()  # on the global tracer provider
  ```

## Configuration

```python
caudals.init(
    api_key=None,            # CAUDALS_API_KEY, else `caudals login`
    agent="patient-agent",   # CAUDALS_AGENT; the agent's slug in Caudals
    environment="production",# CAUDALS_ENVIRONMENT: production, staging or development
    base_url=None,           # CAUDALS_BASE_URL, default https://api.caudals.com
    sample_rate=1.0,         # share of traces kept, decided per trace
    mask=None,               # redaction function, see below
    enabled=None,            # CAUDALS_ENABLED; False turns the SDK off
    instrument=True,         # True, False or a list of integration names
    release=None,            # CAUDALS_RELEASE: your build or git SHA
    debug=None,              # CAUDALS_DEBUG: log what the SDK does
)
```

An argument wins over the environment, which wins over the file `caudals
login` writes (`~/.config/caudals/config.json`, or `$CAUDALS_CONFIG`).

An agent slug Caudals does not know yet is added to the agent inventory
from its first trace. Without an API key the SDK warns once and sends
nothing.

`CAUDALS_ENABLED=false` turns everything off without code changes, for
tests or local runs.

Behind a proxy, set `HTTPS_PROXY`, and `NO_PROXY` for the hosts to reach
directly.

### Redaction

`mask` receives every value before it leaves the process: inputs, outputs,
tool arguments and results, retrieval queries and documents, metadata and
feedback comments. It gets the whole value (a string, dict or list) and
returns what to send:

```python
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")

def mask(value):
    if isinstance(value, str):
        return EMAIL.sub("[email]", value)
    if isinstance(value, dict):
        return {k: mask(v) for k, v in value.items()}
    if isinstance(value, list):
        return [mask(v) for v in value]
    return value

caudals.init(agent="patient-agent", mask=mask)
```

If `mask` raises, the value is replaced by `"[masking failed]"`; nothing
unmasked is sent.

### Sampling

`sample_rate=0.25` keeps one trace in four, with all its spans. Feedback and
agent configurations are always sent.

## Evaluations in code and CI

`caudals.evaluate` runs your agent function on every case of a Caudals
dataset, here on your machine or CI runner, uploads the answers, and waits
for Caudals to score them.

```python
import caudals

caudals.init(agent="patient-agent")

def patient_agent(messages):
    return my_agent.reply(messages)  # a string, or any of the shapes below

@caudals.metric("mentions-emergency-number")
def mentions_emergency_number(output, case):
    if "emergency" not in (case.get("tags") or []):
        return True
    return {"passed": "112" in output, "reason": "Emergencies must point to 112."}

result = caudals.evaluate(
    agent=patient_agent,
    dataset="Patient safety",       # a dataset name of the agent, or its id
    metrics=["groundedness", "regulated-advice", mentions_emergency_number],
    min_pass_rate=0.8,
)
print(result.pass_rate, result.url)
result.raise_for_threshold()        # ThresholdError under the bar
```

The agent function gets each case's conversation. What it receives depends
on its first parameter's name: `messages` gets the list of `{role,
content}` messages; `question`, `text`, `prompt`, `message` or `query` gets
the last user message; `case` gets the whole case; any other name gets the
case's `input` dict. A second parameter named `case` gets the whole case.
Async functions work; use `await caudals.aevaluate(...)` inside an event
loop.

It may return a string, a `{"text": ...}` or `{"messages": [...]}` dict, a
list of messages, a LangGraph state, an OpenAI, Anthropic or Agents SDK
result, or a generator or stream, which is read to its end.

The metrics about tools and searches need to know what the agent called and
found. Return it with the text:

```python
def patient_agent(question):
    reply = my_agent.reply(question)
    return {
        "text": reply.text,
        "tool_calls": [{"name": "lookup_slots", "arguments": {"day": "monday"}, "result": ["09:00"]}],
        "context": [document.text for document in reply.documents],
        "usage": {"input_tokens": 120, "output_tokens": 18, "cost_usd": 0.0021},
        "latency_ms": 1600,
    }
```

Every key is optional. An empty `tool_calls` says that no tool was called;
without the key, Caudals knows nothing about tools. The tool calls that
OpenAI and LangChain write are read too, and so are those in `messages`.
`usage` and `latency_ms` win over what the trace of the case saw. A key of the
wrong shape is an error of its case, which says what is wrong, and the others
go on.

Metrics are metric keys of your Caudals workspace (scored by Caudals) or
functions (scored here). A code metric is called as `fn(output, case)` with
the answer text, or by parameter name: `output` or `text`, `raw` (what the
agent returned), `case`, `input`, `expected`, `messages`. It returns a bool,
a number (passes at 0.5, or `@caudals.metric(threshold=...)`), a tuple
`(score, passed, reason)` or a dict `{"score", "passed", "reason"}`. A
metric that raises scores 0.

Each case runs inside a trace tagged `evaluation`, in the `development`
environment, so you can open what the agent did for any failed case.

Multi-turn scenario cases need a simulated user:
`simulate_user=lambda scenario, messages: next_user_message_or_None`.
Without one they are skipped with a message; `caudals eval run` lets Caudals
run them against your deployed agent.

The result has `pass_rate`, `counts`, `by_risk`, `url`, `results` (one
`CaseResult` per case with `verdict`, `scores`, `output`, `trace_id`),
`failures` and `summary()`. If the run is interrupted the evaluation is
cancelled in Caudals.

## Run your program from the playground

Put `@caudals.playground` on a function, and your team can ask it questions and
change its parameters from [the playground](https://docs.caudals.com/guides/playground-programs),
beside the versions you already have.

```python
from typing import Literal

import caudals

@caudals.playground
def booking_flow(question: str, retries: bool = True, tone: Literal["short", "warm"] = "short"):
    """Books a visit, with or without retries."""
    return my_agent.reply(question, retries=retries, tone=tone)
```

```bash
caudals serve my_agent.py --agent patient-agent
```

Leave it running. It asks Caudals for questions and sends the answers back, so
nothing on your computer is open to the internet and your keys stay in it.
Every answer is also a trace of the `development` environment.

The first argument is what the person wrote, or the whole conversation when it
is called `messages`. An argument called `conversation` gets an id that is the
same in every message of a conversation. The others are what people can change:
`bool`, `int`, `float`, `str`, `Literal[...]` or an `Enum` of texts. Any other
argument needs a default. The function may be async, and returns what an agent of
`evaluate` returns; with a dict, `context` and `tool_calls` go to the metrics
that read them. An answer may take 120 seconds, or up to 600 with
`@caudals.playground(timeout=600)`.

`--name` says what to call this computer, and `--at-once` how many questions it
answers at the same time (4).

## The `caudals` command

```bash
caudals login                         # approve in the browser, and the key is saved
caudals agents
caudals datasets list --agent patient-agent
caudals datasets pull "Patient safety" --agent patient-agent -o cases.jsonl
caudals datasets push "Patient safety" cases.jsonl -m "Add 12 billing cases" --agent patient-agent
caudals eval run --agent patient-agent --dataset "Patient safety" --wait --min-pass-rate 0.8
caudals results <evaluation-id> --failed
caudals traces tail --agent patient-agent
caudals issues list --agent patient-agent
caudals release --agent patient-agent --version 15 --check
caudals serve my_agent.py --agent patient-agent
caudals api GET /agents/patient-agent/topics
```

`<thing> list` works for agents, versions, rules, documents, datasets, metrics,
evaluations, issues, topics, users, questions, alerts, automations and
dashboards. `release` puts a version live when it meets the conditions of its
agent, and exits 1 when it does not; with `--check` it only says so. `api`
calls any endpoint of [the API](https://docs.caudals.com/api): `-q name=value`
for the query, `-d` for JSON (or `@file`, or `-`), `--file` for a document, and
`--all` to follow every page.

`eval run` asks Caudals to run the evaluation against the agent's
registered connection (remote mode); without `--wait` it prints the
evaluation id and returns. `--json` prints machine-readable output.
`python -m caudals` works too.

Exit codes: 0 ok; 1 the evaluation is under the bar, failed, was cancelled
or is still running at `--timeout`, or the version cannot go live; 2 usage error; 3 API, authentication or
network error.

A coding agent can run `caudals login` for you: you approve in the browser and
the key never goes through the chat. `caudals login --api-key -` takes a key
you already have, hidden or from a pipe.

The saved key lives in `~/.config/caudals/config.json`, readable by your
user only. `CAUDALS_API_KEY` and `--api-key` override it.

## API at a glance

Every public name, with its defaults. Everything is importable from `caudals`.

```python
caudals.init(api_key=None, agent=None, environment=None, base_url=None,
             sample_rate=1.0, mask=None, enabled=None, instrument=True, *,
             release=None, debug=None, flush_interval=1.0, flush_at=100,
             max_queue_size=10_000, timeout=10.0)
caudals.flush(timeout=None) -> bool        # True when the queue was sent
caudals.shutdown(timeout=5.0)              # flushes and stops; also runs at exit
caudals.stats() -> dict                    # queued, sent, dropped, failed, rejected

# Tracing: decorator (sync, async, generators) or context manager
caudals.trace(func=None, *, name=None, kind=None, input=..., agent=None,
              environment=None, session_id=None, user_id=None, metadata=None,
              tags=None, capture_input=True, capture_output=True, trace_id=None)
caudals.span(kind="function", name=None, *, input=..., model=None,
             attributes=None, capture_input=True, capture_output=True)
caudals.session(id, user_id=None, *, metadata=None, tags=None, agent=None)
caudals.get_current_trace(), caudals.get_current_trace_id()
caudals.get_current_span(), caudals.get_current_span_id()
caudals.update_current_trace(**fields)     # name, input, output, metadata, tags, user_id, session_id, release
caudals.update_current_span(**fields)

# Feedback and the agent's configuration
caudals.feedback(trace_id=None, score=None, comment=None, correction=None, *,
                 name=None, value=None, span_id=None, user_id=None,
                 source=None, id=None) -> feedback id   # source: end_user (the API default), member or code
caudals.agent_config(agent=None, *, name=None, description=None, channel=None,
                     framework=None, prompts=None, models=None, tools=None,
                     sub_agents=None, metadata=None) -> fingerprint

# Evaluations
caudals.evaluate(agent, dataset, metrics=None, version=None, name=None,
                 concurrency=4, min_pass_rate=None, *, agent_slug=None,
                 agent_version=None, simulate_user=None,
                 environment="development", timeout=1800.0,
                 poll_interval=2.0, client=None, verbose=True) -> EvaluationResult
caudals.aevaluate(...)                     # the same arguments, awaitable
@caudals.metric(name=None, *, threshold=0.5)

# The playground, with `caudals serve`
@caudals.playground(name=None, *, timeout=None)

# Integrations
caudals.instrument(names=None) -> list     # names enabled; None = every installed library
caudals.uninstrument(names=None)
caudals.otel.add_caudals_exporter(provider=None, *, api_key=None, base_url=None,
                                  agent=None, environment=None)
caudals.otel.caudals_exporter(api_key=None, base_url=None, *, timeout=10.0, headers=None)
caudals.otel.caudals_resource(agent=None, environment=None, **attributes)
```

- `Trace` handles (from `with caudals.trace(...) as t`) have `id`, `set_input`, `set_output`, `set_error`, `update(**fields)` and `end`. `Span` handles have `id`, `set_input`, `set_output`, `set_attribute`, `set_attributes`, `set_model`, `set_usage`, `set_tool`, `set_retrieval`, `set_agent`, `set_handoff`, `set_error`, `update(**fields)` and `end`.
- Span kinds: `llm`, `tool`, `retrieval`, `agent`, `handoff`, `guardrail`, `embedding`, `rerank`, `chain`, `function`, `event`.
- Names `init(instrument=[...])` and `caudals.instrument([...])` accept: `openai`, `anthropic`, `google_genai`, `bedrock`, `mistral`, `cohere`, `litellm`, `langchain`, `llama_index`, `openai_agents`, `crewai`, `pydantic_ai`, `dspy`, `haystack`. Aliases: `langgraph` (for `langchain`), `llamaindex` and `llama-index`, `agents` and `openai-agents`, `google-genai` and `gemini`, `boto3`, `mistralai`, `pydantic-ai`.
- `EvaluationResult` has `id`, `status`, `pass_rate`, `counts`, `by_risk`, `url`, `results` (a list of `CaseResult` with `case_id`, `case_key`, `verdict`, `scores`, `output`, `latency_ms`, `trace_id`, `passed`, `failed_metrics`), `skipped`, `passed`, `summary()` and `raise_for_threshold(min_pass_rate=None)`.
- Errors: `CaudalsError`, with `CaudalsAPIError` (`status`, `code`, `message`, `details`, `request_id`) and `CaudalsConnectionError` under it, and `ThresholdError`. Tracing never raises them; `evaluate` and the CLI do.

## How it sends

- Events are queued in memory and sent by a background thread every second
  or every 100 events, in batches of at most 1,000 events and 5 MB, gzipped
  above 16 KB.
- The queue holds 10,000 events; when it is full the oldest are dropped
  (`caudals.stats()` counts them).
- Failed requests (network errors, 429 and 5xx) are retried three times
  with backoff, honouring `Retry-After`. Other errors are not retried.
- Events carry ids, so a retried batch never creates duplicates.
- Values over 256 KB are cut.
- `caudals.flush(timeout)` waits until the queue is sent;
  `caudals.shutdown()` flushes and stops. Both run at exit.

## Contributing

Bug reports and pull requests are welcome in [Caudals/caudals-sdk](https://github.com/Caudals/caudals-sdk). Its
[contributing guide](https://github.com/Caudals/caudals-sdk/blob/main/CONTRIBUTING.md) explains how to run the
tests. They need no network and no key.

## License

Apache 2.0. See [LICENSE](https://github.com/Caudals/caudals-sdk/blob/main/python/LICENSE).
