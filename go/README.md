# Caudals for Go

Sends the traces of your AI agent to [Caudals](https://caudals.com) and calls its API. Go 1.23 or later, no dependencies.

```bash
go get github.com/Caudals/caudals-sdk/go
export CAUDALS_API_KEY=caudals_sk_...
```

## Trace your agent

A turn is what your agent does to answer once. Inside it go its steps: calls to models, tools, searches. The context carries the place, so a step opened anywhere below lands where it belongs.

```go
import caudals "github.com/Caudals/caudals-sdk/go"

var c = caudals.New(caudals.Options{Agent: "patient-agent"})

func answer(ctx context.Context, question, conversation string) (reply string, err error) {
	ctx, turn := c.Trace(ctx, "answer")
	defer turn.EndWith(&err) // records the error, if there is one
	turn.SetInput(question).SetSession(conversation)

	ctx, call := c.Span(ctx, caudals.LLM, "chat")
	defer call.EndWith(&err)
	completion, err := model.Chat(ctx, question)
	if err != nil {
		return "", err
	}
	call.SetInput(question).SetOutput(completion.Text)
	call.SetModel("openai", "gpt-5-mini", map[string]any{"temperature": 0.2})
	call.SetUsage(caudals.Usage{InputTokens: completion.In, OutputTokens: completion.Out})

	turn.SetOutput(completion.Text)
	return completion.Text, nil
}
```

Events leave every second in the background. Before the program ends, send what is left:

```go
ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
defer cancel()
c.Shutdown(ctx)
```

| What to record | |
| --- | --- |
| A tool | `span.SetTool(caudals.Tool{Name: "book", Arguments: args, Result: result})` |
| A search | `span.SetRetrieval(query, caudals.Document{ID: "leaflet-12", Content: text, Score: 0.82})` |
| Several agents | `span.SetAgent("triage")` and `span.SetHandoff("booking")`, and `c.ForAgent("booking")` for the turns of another agent |
| Who and where | `SetUser`, `SetSession`, `AddTags` and `SetMetadata`, on any step of the turn |
| A failure | `span.SetError(err)`, or `span.Fail("SlotTaken", "That slot is taken")` |

## Feedback

Keep `turn.TraceID()` next to the answer. When somebody rates it:

```go
up := 1.0
c.Feedback(traceID, caudals.Feedback{Score: &up, Comment: "It helped"})
```

## Call the API

Everything in the [API](https://docs.caudals.com/api), with the paths without `/v1`:

```go
type Issue struct{ ID, Title, Severity string }

for issue, err := range caudals.List[Issue](ctx, c.API(), "/issues?agent=patient-agent") {
	if err != nil {
		return err
	}
	fmt.Println(issue.Severity, issue.Title)
}

err := c.API().Post(ctx, "/evaluations", map[string]any{"agent": "patient-agent", "dataset": id}, &evaluation)
```

An answer that is not a success is a `*caudals.Error`, with its `Status`, its `Code` and the `RequestID`.

## Settings

| `Options` | Variable | |
| --- | --- | --- |
| `APIKey` | `CAUDALS_API_KEY` | Or the one that `caudals login` saved |
| `Agent` | `CAUDALS_AGENT` | The slug of the agent |
| `Environment` | `CAUDALS_ENVIRONMENT` | `production` by default, `staging` or `development` |
| `Release` | `CAUDALS_RELEASE` | Your version label, such as a git sha |
| `BaseURL` | `CAUDALS_BASE_URL` | `https://api.caudals.com` by default |
| `Disabled` | `CAUDALS_ENABLED=false` | Nothing is sent |
| `Mask` | | A function that sees every text before it is queued, to take personal data out |
| `SampleRate` | | The share of the turns to send |

Tracing never stops your program. If Caudals does not answer, the events are tried again and then dropped, and the reason goes to `Options.Logger`.

[Documentation](https://docs.caudals.com/sdks/go) · [Changes](CHANGELOG.md) · Apache 2.0
