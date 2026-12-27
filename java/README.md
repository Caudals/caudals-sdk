# Caudals for Java

Sends the traces of your AI agent to [Caudals](https://caudals.com) and calls its API. Java 11 or later, no dependencies.

It is not in Maven Central yet. Download the jar of the [last release](https://github.com/Caudals/caudals-sdk/releases?q=java) and add it to your local repository:

```bash
curl -LO https://github.com/Caudals/caudals-sdk/releases/download/java-v0.1.0/caudals-0.1.0.jar
mvn install:install-file -Dfile=caudals-0.1.0.jar
export CAUDALS_API_KEY=caudals_sk_...
```

```xml
<dependency>
  <groupId>com.caudals</groupId>
  <artifactId>caudals</artifactId>
  <version>0.1.0</version>
</dependency>
```

With Gradle, put it in `libs/` and add `implementation(files("libs/caudals-0.1.0.jar"))`.

## Trace your agent

A turn is what your agent does to answer once. Inside it go its steps: calls to models, tools, searches. A step opened below lands where it belongs, in the same thread.

```java
import com.caudals.Caudals;
import com.caudals.Kind;

static final Caudals caudals = Caudals.builder().agent("patient-agent").build();

String answer(String question, String conversation) throws IOException {
    return caudals.trace("answer", turn -> {
        turn.setInput(question).setSession(conversation);

        String reply = caudals.span(Kind.LLM, "chat", call -> {
            Completion completion = model.chat(question);
            call.setInput(question).setOutput(completion.text());
            call.setModel("openai", "gpt-5-mini", Map.of("temperature", 0.2));
            call.setUsage(completion.inputTokens(), completion.outputTokens());
            return completion.text();
        });

        turn.setOutput(reply);
        return reply;
    });
}
```

What the work throws is recorded and goes on. You can also open a step in a `try`, and call `setError` yourself:

```java
try (Span turn = caudals.trace("answer")) {
    turn.setInput(question);
}
```

To keep the place in another thread, wrap the task or the executor: `Caudals.wrap(executor)`.

Events leave every second in the background, and what is left goes when the program ends.

| What to record | |
| --- | --- |
| A tool | `span.setTool("book", arguments).setToolResult(result)` |
| A search | `span.setRetrieval(query, List.of(Document.of("leaflet-12", text).score(0.82)))` |
| Several agents | `span.setAgent("triage")` and `span.setHandoff("booking")`, and `caudals.forAgent("booking")` for the turns of another agent |
| Who and where | `setUser`, `setSession`, `addTags` and `setMetadata`, on any step of the turn |
| A failure | `span.setError(exception)`, or `span.setError("SlotTaken", "That slot is taken")` |

Values are texts, numbers, booleans, and maps, lists and arrays of them. Anything else is recorded as its `toString()`.

## Feedback

Keep `turn.traceId()` next to the answer. When somebody rates it:

```java
caudals.feedback(traceId, Feedback.of(1).comment("It helped"));
```

## Call the API

Everything in the [API](https://docs.caudals.com/api), with the paths without `/v1`. Answers are maps and lists:

```java
caudals.api().list("/issues?agent=patient-agent")
        .forEach(issue -> System.out.println(issue.get("severity") + " " + issue.get("title")));

Map<String, Object> evaluation = caudals.api().post("/evaluations", Map.of("agent", "patient-agent", "dataset", id));
```

An answer that is not a success throws an `ApiException`, with its `status()`, its `code()` and the `requestId()`.

## Settings

| Builder | Variable | |
| --- | --- | --- |
| `apiKey` | `CAUDALS_API_KEY` | Or the one that `caudals login` saved |
| `agent` | `CAUDALS_AGENT` | The slug of the agent |
| `environment` | `CAUDALS_ENVIRONMENT` | `production` by default, `staging` or `development` |
| `release` | `CAUDALS_RELEASE` | Your version label, such as a git sha |
| `baseUrl` | `CAUDALS_BASE_URL` | `https://api.caudals.com` by default |
| `enabled(false)` | `CAUDALS_ENABLED=false` | Nothing is sent |
| `mask` | | A function that sees every text before it is queued, to take personal data out |
| `sampleRate` | | The share of the turns to send |

Tracing never stops your program. If Caudals does not answer, the events are tried again and then dropped, and the reason goes to the `System.Logger` called `caudals`.

[Documentation](https://docs.caudals.com/sdks/java) · [Changes](CHANGELOG.md) · Apache 2.0
