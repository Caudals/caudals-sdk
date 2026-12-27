# Caudals for Ruby

Sends the traces of your AI agent to [Caudals](https://caudals.com) and calls its API. Ruby 3.0 or later, no dependencies.

It is not in RubyGems yet. Take it from this repository, in your `Gemfile`:

```ruby
gem "caudals", git: "https://github.com/Caudals/caudals-sdk", glob: "ruby/*.gemspec", tag: "ruby-v0.1.0"
```

```bash
bundle install
export CAUDALS_API_KEY=caudals_sk_...
```

## Trace your agent

A turn is what your agent does to answer once. Inside it go its steps: calls to models, tools, searches. A step opened anywhere below lands where it belongs.

```ruby
require "caudals"

CAUDALS = Caudals.new(agent: "patient-agent")

def answer(question, conversation)
  CAUDALS.trace("answer") do |turn|
    turn.set_input(question).set_session(conversation)

    reply = CAUDALS.span(:llm, "chat") do |call|
      completion = MODEL.chat(question)
      call.set_input(question).set_output(completion.text)
      call.set_model("openai", "gpt-5-mini", temperature: 0.2)
      call.set_usage(input: completion.input_tokens, output: completion.output_tokens)
      completion.text
    end

    turn.set_output(reply)
    reply
  end
end
```

A block gives back what it does, and what it raises is recorded and goes on. Without a block, call `finish` on the step.

From Ruby 3.2, new threads and fibers start inside the step that opens them. Before, open the turn and its steps in the same one.

Events leave every second in the background, and what is left goes when the program ends. After a fork, such as in Puma or Unicorn, each process sends its own.

| What to record | |
| --- | --- |
| A tool | `span.set_tool("book", arguments: arguments, result: result)` |
| A search | `span.set_retrieval(query, [{ id: "leaflet-12", content: text, score: 0.82 }])` |
| Several agents | `span.set_agent("triage")` and `span.set_handoff("booking")`, and `CAUDALS.for_agent("booking")` for the turns of another agent |
| Who and where | `set_user`, `set_session`, `add_tags` and `set_metadata`, on any step of the turn |
| A failure | `span.set_error(exception)`, or `span.set_error("SlotTaken", "That slot is taken")` |

## Feedback

Keep `turn.trace_id` next to the answer. When somebody rates it:

```ruby
CAUDALS.feedback(trace_id, score: 1, comment: "It helped")
```

## Call the API

Everything in the [API](https://docs.caudals.com/api), with the paths without `/v1`. Answers are hashes and arrays:

```ruby
CAUDALS.api.list("/issues?agent=patient-agent") do |issue|
  puts "#{issue["severity"]} #{issue["title"]}"
end

evaluation = CAUDALS.api.post("/evaluations", agent: "patient-agent", dataset: id)
```

An answer that is not a success raises a `Caudals::ApiError`, with its `status`, its `code` and the `request_id`.

## Settings

| `Caudals.new` | Variable | |
| --- | --- | --- |
| `api_key:` | `CAUDALS_API_KEY` | Or the one that `caudals login` saved |
| `agent:` | `CAUDALS_AGENT` | The slug of the agent |
| `environment:` | `CAUDALS_ENVIRONMENT` | `production` by default, `staging` or `development` |
| `release:` | `CAUDALS_RELEASE` | Your version label, such as a git sha |
| `base_url:` | `CAUDALS_BASE_URL` | `https://api.caudals.com` by default |
| `enabled: false` | `CAUDALS_ENABLED=false` | Nothing is sent |
| `mask:` | | A lambda that sees every text before it is queued, to take personal data out |
| `sample_rate:` | | The share of the turns to send |
| `logger:` | | Gets what goes wrong, such as `Rails.logger` |

Tracing never stops your program. If Caudals does not answer, the events are tried again and then dropped.

[Documentation](https://docs.caudals.com/sdks/ruby) · [Changes](CHANGELOG.md) · Apache 2.0
