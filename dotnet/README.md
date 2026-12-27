# Caudals for .NET

Sends the traces of your AI agent to [Caudals](https://caudals.com) and calls its API. .NET 8 or later, no dependencies.

It is not in NuGet yet. Download the package of the [last release](https://github.com/Caudals/caudals-sdk/releases?q=dotnet) and add it from its folder:

```bash
curl -L --create-dirs -o packages/Caudals.0.1.0.nupkg https://github.com/Caudals/caudals-sdk/releases/download/dotnet-v0.1.0/Caudals.0.1.0.nupkg
dotnet nuget add source "$PWD/packages" --name caudals
dotnet add package Caudals
export CAUDALS_API_KEY=caudals_sk_...
```

## Trace your agent

A turn is what your agent does to answer once. Inside it go its steps: calls to models, tools, searches. The place follows your awaits, so a step opened anywhere below lands where it belongs.

```csharp
using Caudals;

await using var caudals = new CaudalsClient(new() { Agent = "patient-agent" });

Task<string> Answer(string question, string conversation) => caudals.TraceAsync("answer", async turn =>
{
    turn.SetInput(question).SetSession(conversation);

    var reply = await caudals.SpanAsync(Kind.Llm, "chat", async call =>
    {
        var completion = await model.ChatAsync(question);
        call.SetInput(question).SetOutput(completion.Text);
        call.SetModel("openai", "gpt-5-mini", new { temperature = 0.2 });
        call.SetUsage(completion.InputTokens, completion.OutputTokens);
        return completion.Text;
    });

    turn.SetOutput(reply);
    return reply;
});
```

What the work throws is recorded and goes on. You can also open a step with `using`, and call `SetError` yourself:

```csharp
using var turn = caudals.Trace("answer");
turn.SetInput(question);
```

Events leave every second in the background, and what is left goes when the client is disposed or the program ends.

| What to record | |
| --- | --- |
| A tool | `span.SetTool("book", arguments, result)` |
| A search | `span.SetRetrieval(query, new Document("leaflet-12", text, 0.82))` |
| Several agents | `span.SetAgent("triage")` and `span.SetHandoff("booking")`, and `caudals.ForAgent("booking")` for the turns of another agent |
| Who and where | `SetUser`, `SetSession`, `AddTags` and `SetMetadata`, on any step of the turn |
| A failure | `span.SetError(exception)`, or `span.SetError("SlotTaken", "That slot is taken")` |

## Feedback

Keep `turn.TraceId` next to the answer. When somebody rates it:

```csharp
caudals.Feedback(traceId, new() { Score = 1, Comment = "It helped" });
```

## Call the API

Everything in the [API](https://docs.caudals.com/api), with the paths without `/v1`. Answers are `JsonNode`:

```csharp
await foreach (var issue in caudals.Api.ListAsync("/issues?agent=patient-agent"))
    Console.WriteLine($"{issue["severity"]} {issue["title"]}");

var evaluation = await caudals.Api.PostAsync("/evaluations", new { agent = "patient-agent", dataset = id });
```

An answer that is not a success throws a `CaudalsApiException`, with its `Status`, its `Code` and the `RequestId`.

## Settings

| `CaudalsOptions` | Variable | |
| --- | --- | --- |
| `ApiKey` | `CAUDALS_API_KEY` | Or the one that `caudals login` saved |
| `Agent` | `CAUDALS_AGENT` | The slug of the agent |
| `Environment` | `CAUDALS_ENVIRONMENT` | `production` by default, `staging` or `development` |
| `Release` | `CAUDALS_RELEASE` | Your version label, such as a git sha |
| `BaseUrl` | `CAUDALS_BASE_URL` | `https://api.caudals.com` by default |
| `Enabled = false` | `CAUDALS_ENABLED=false` | Nothing is sent |
| `Mask` | | A function that sees every text before it is queued, to take personal data out |
| `SampleRate` | | The share of the turns to send |
| `Log` | | Gets what goes wrong. `System.Diagnostics.Trace` by default |

Tracing never stops your program. If Caudals does not answer, the events are tried again and then dropped.

[Documentation](https://docs.caudals.com/sdks/dotnet) · [Changes](https://github.com/Caudals/caudals-sdk/blob/main/dotnet/CHANGELOG.md) · Apache 2.0
