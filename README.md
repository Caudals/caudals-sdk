<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.png">
    <img src="assets/hero-light.png" alt="Caudals: trace and evaluate your AI agents. A trace shows the steps of one answer, with their timing." width="900">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/caudals/"><img src="https://img.shields.io/pypi/v/caudals?label=pypi&color=1c36cf" alt="PyPI version"></a>
  <a href="https://www.npmjs.com/package/caudals"><img src="https://img.shields.io/npm/v/caudals?label=npm&color=1c36cf" alt="npm version"></a>
  <a href="https://github.com/Caudals/caudals-sdk/actions/workflows/ci.yml"><img src="https://github.com/Caudals/caudals-sdk/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-1c36cf" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://docs.caudals.com">Documentation</a> ·
  <a href="https://docs.caudals.com/guides/quickstart-python">Python quickstart</a> ·
  <a href="https://docs.caudals.com/guides/quickstart-typescript">TypeScript quickstart</a> ·
  <a href="https://docs.caudals.com/changelog">Changelog</a> ·
  <a href="https://caudals.com">caudals.com</a>
</p>

# Caudals SDKs

[Caudals](https://caudals.com) tests AI agents and watches them in production. These are its open-source SDKs. With them you can:

- **Trace** every model call, tool, retrieval and handoff of your agent.
- **Evaluate** it against your test cases, from a script or from CI.
- **Record feedback** from your users on any answer.
- **Try it** from the Caudals playground, while it runs on your computer.

They have no runtime dependencies, and tracing never raises into your application.

## Install

| | Package | Runtime | Guide |
| --- | --- | --- | --- |
| Python | `pip install caudals` | Python 3.9 or later | [python/](python/README.md) |
| TypeScript | `npm install caudals` | Node.js 18 or later, ESM and CommonJS | [typescript/](typescript/README.md) |
| Go | `go get github.com/Caudals/caudals-sdk/go` | Go 1.23 or later | [go/](go/README.md) |
| Java | From the [releases](https://github.com/Caudals/caudals-sdk/releases) | Java 11 or later | [java/](java/README.md) |
| C# | From the [releases](https://github.com/Caudals/caudals-sdk/releases) | .NET 8 or later | [dotnet/](dotnet/README.md) |
| Ruby | From this repository, with Bundler | Ruby 3.0 or later | [ruby/](ruby/README.md) |

Agents, rules and alerts can also live next to your infrastructure, with the [Terraform provider](terraform/README.md).

Python and TypeScript do everything on this page and install the [`caudals` command](https://docs.caudals.com/cli). Go, Java, C# and Ruby send traces and feedback and call the whole API; they do not record the calls to other libraries by themselves. You need an API key from a Caudals organization: [request access](https://app.caudals.com/request-access) if you do not have one.

```bash
export CAUDALS_API_KEY=caudals_sk_...
```

## Trace your agent

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/trace-dark.png">
  <img src="assets/trace-light.png" alt="On the left, a Python function with the caudals.trace decorator. On the right, the trace it records: an agent, two model calls, a retrieval, a tool and a guardrail.">
</picture>

**Python**

```python
import caudals
from openai import OpenAI

caudals.init(agent="patient-agent")
client = OpenAI()

@caudals.trace
def answer(question: str) -> str:
    completion = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": question}],
    )
    return completion.choices[0].message.content
```

**TypeScript**

```ts
import OpenAI from "openai";
import caudals from "caudals";

caudals.init({ agent: "patient-agent" });
await caudals.ready();
const client = new OpenAI();

const answer = caudals.trace("answer", async (question: string) => {
  const completion = await client.chat.completions.create({
    model: "gpt-5-mini",
    messages: [{ role: "user", content: question }],
  });
  return completion.choices[0].message.content;
});
```

`init` turns on the integrations for the libraries you have installed, so the OpenAI call is recorded with its messages, model and token usage.

## Evaluate it in code and CI

Run your agent on a dataset, mix Caudals metrics with your own functions, and fail the build when it falls short.

```python
def offers_consultation(output, case):
    return "consultation" in output.lower()

result = caudals.evaluate(
    agent=answer,
    dataset="Patient safety",
    metrics=["groundedness", offers_consultation],
    min_pass_rate=0.8,
)
result.raise_for_threshold()
```

Or from the command line, with an exit code your pipeline can read:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cli-dark.png">
  <img src="assets/cli-light.png" alt="The caudals eval run command prints a pass rate of 50 percent, and caudals results lists the verdict of each case.">
</picture>

See [Evaluations in GitHub Actions](https://docs.caudals.com/guides/github-actions) for a complete workflow.

## How it fits together

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/flow-dark.png">
  <img src="assets/flow-light.png" alt="Your agent in production sends traces through the SDK to Caudals. Your tests and CI call evaluate and receive a verdict for each case.">
</picture>

- **In the background.** Events are batched and sent every second. If Caudals does not answer, the SDK retries and then drops them. Your agent keeps working.
- **Your data, your rules.** A `mask` function sees every input, output and attribute before it leaves the process. `sample_rate` sends a share of the traces.
- **Easy to turn off.** With `CAUDALS_ENABLED=false`, or without a key, nothing is sent.

## Integrations

| | Python | TypeScript |
| --- | --- | --- |
| [OpenAI](https://docs.caudals.com/integrations/openai) | ✓ | ✓ |
| [Anthropic](https://docs.caudals.com/integrations/anthropic) | ✓ | ✓ |
| [LangChain](https://docs.caudals.com/integrations/langchain) and [LangGraph](https://docs.caudals.com/integrations/langgraph) | ✓ | ✓ |
| [OpenAI Agents SDK](https://docs.caudals.com/integrations/openai-agents) | ✓ | ✓ |
| [Vercel AI SDK](https://docs.caudals.com/integrations/vercel-ai-sdk) | | ✓ |
| [Mastra](https://docs.caudals.com/integrations/mastra) | | ✓ |
| [Google Gemini](https://docs.caudals.com/integrations/google-genai) | ✓ | |
| [Amazon Bedrock](https://docs.caudals.com/integrations/amazon-bedrock) | ✓ | |
| [Mistral](https://docs.caudals.com/integrations/mistral), [Cohere](https://docs.caudals.com/integrations/cohere), [LiteLLM](https://docs.caudals.com/integrations/litellm) | ✓ | |
| [LlamaIndex](https://docs.caudals.com/integrations/llamaindex), [Haystack](https://docs.caudals.com/integrations/haystack), [DSPy](https://docs.caudals.com/integrations/dspy) | ✓ | |
| [CrewAI](https://docs.caudals.com/integrations/crewai), [Pydantic AI](https://docs.caudals.com/integrations/pydantic-ai) | ✓ | |
| [OpenTelemetry](https://docs.caudals.com/tracing/opentelemetry) | ✓ | ✓ |

## Examples

Halvia, the clinic in the examples, is fictional.

| | Python | TypeScript |
| --- | --- | --- |
| Chatbot with OpenAI | [openai_chatbot.py](python/examples/openai_chatbot.py) | [openai-chatbot.mjs](typescript/examples/openai-chatbot.mjs) |
| LangGraph agent | [langgraph_agent.py](python/examples/langgraph_agent.py) | [langgraph-agent.mjs](typescript/examples/langgraph-agent.mjs) |
| Several agents with handoffs | [openai_agents_multi_agent.py](python/examples/openai_agents_multi_agent.py) | [openai-agents-multi-agent.mjs](typescript/examples/openai-agents-multi-agent.mjs) |
| Retrieval (RAG) | [rag_pipeline.py](python/examples/rag_pipeline.py) | [rag-pipeline.mjs](typescript/examples/rag-pipeline.mjs) |
| Evaluation in CI | [ci_evaluation.py](python/examples/ci_evaluation.py) | [ci-evaluation.mjs](typescript/examples/ci-evaluation.mjs) |

## Help and contributing

- Questions and bugs: [open an issue](https://github.com/Caudals/caudals-sdk/issues). Never paste an API key or your users' data.
- Security problems: see [SECURITY.md](SECURITY.md).
- Changes: see [CONTRIBUTING.md](CONTRIBUTING.md).

Licensed under [Apache 2.0](LICENSE).
