using System.Text.Json.Serialization;

namespace Caudals;

/// <summary>The kind of a step.</summary>
public enum Kind
{
    /// <summary>A call to a model.</summary>
    Llm,
    /// <summary>A call to a tool.</summary>
    Tool,
    /// <summary>A search in your documents.</summary>
    Retrieval,
    /// <summary>Everything one of your agents does.</summary>
    Agent,
    /// <summary>An agent passes the conversation to another.</summary>
    Handoff,
    /// <summary>A check of what goes in or out.</summary>
    Guardrail,
    /// <summary>A call to a model that makes embeddings.</summary>
    Embedding,
    /// <summary>Putting what a search found in order.</summary>
    Rerank,
    /// <summary>Several steps that go together.</summary>
    Chain,
    /// <summary>Any other step.</summary>
    Function,
    /// <summary>Something that happened at a moment.</summary>
    Event,
}

/// <summary>The tokens of a call to a model. Without a cost, Caudals works it out from its prices.</summary>
/// <param name="InputTokens">What went in.</param>
/// <param name="OutputTokens">What came out.</param>
/// <param name="CachedInputTokens">How many of those that went in were read from a cache.</param>
/// <param name="ReasoningTokens">How many of those that came out were reasoning.</param>
/// <param name="CostUsd">What the call cost, in dollars.</param>
public sealed record Usage(
    [property: JsonPropertyName("input_tokens")] long InputTokens,
    [property: JsonPropertyName("output_tokens")] long OutputTokens,
    [property: JsonPropertyName("cached_input_tokens")] long? CachedInputTokens = null,
    [property: JsonPropertyName("reasoning_tokens")] long? ReasoningTokens = null,
    [property: JsonPropertyName("cost_usd")] double? CostUsd = null);

/// <summary>Something a search found.</summary>
/// <param name="Id">Your id for it.</param>
/// <param name="Content">What it says.</param>
/// <param name="Score">How well it matches.</param>
/// <param name="Source">Where it comes from, such as the name of the file.</param>
/// <param name="Metadata">Anything else about it.</param>
public sealed record Document(
    [property: JsonPropertyName("id")] string? Id,
    [property: JsonPropertyName("content")] string? Content,
    [property: JsonPropertyName("score")] double? Score = null,
    [property: JsonPropertyName("source")] string? Source = null,
    [property: JsonPropertyName("metadata")] object? Metadata = null);

/// <summary>What somebody thinks of an answer.</summary>
public sealed record Feedback
{
    /// <summary>1 for a thumbs up and 0 for a thumbs down.</summary>
    [JsonPropertyName("score")] public double? Score { get; init; }
    /// <summary>What they wrote.</summary>
    [JsonPropertyName("comment")] public string? Comment { get; init; }
    /// <summary>What the answer should have been.</summary>
    [JsonPropertyName("correction")] public string? Correction { get; init; }
    /// <summary>A label, when the feedback has categories.</summary>
    [JsonPropertyName("value")] public string? Value { get; init; }
    /// <summary>What is rated. "rating" when you do not say it.</summary>
    [JsonPropertyName("name")] public string? Name { get; init; }
    /// <summary>Who gave it.</summary>
    [JsonPropertyName("user_id")] public string? UserId { get; init; }
    /// <summary>The step it is about.</summary>
    [JsonPropertyName("span_id")] public string? SpanId { get; init; }
    /// <summary>end_user, member or code.</summary>
    [JsonPropertyName("source")] public string? Source { get; init; }
    /// <summary>Your id for it. The same id again changes the same feedback.</summary>
    [JsonPropertyName("id")] public string? Id { get; init; }
}

/// <summary>What became of the events.</summary>
/// <param name="Queued">Waiting to be sent.</param>
/// <param name="Sent">Taken by Caudals.</param>
/// <param name="Dropped">Left out because the queue was full.</param>
/// <param name="Failed">Lost because Caudals did not take them.</param>
/// <param name="Rejected">Taken with something wrong in them.</param>
public sealed record Stats(long Queued, long Sent, long Dropped, long Failed, long Rejected);

/// <summary>The settings of a <see cref="CaudalsClient"/>. What you leave out is read from the environment.</summary>
public sealed class CaudalsOptions
{
    /// <summary>The API key. By default CAUDALS_API_KEY, then the one of `caudals login`.</summary>
    public string? ApiKey { get; init; }
    /// <summary>The address of the API. By default CAUDALS_BASE_URL, then https://api.caudals.com.</summary>
    public string? BaseUrl { get; init; }
    /// <summary>The slug of the agent the traces belong to. By default CAUDALS_AGENT. Without one, nothing is sent.</summary>
    public string? Agent { get; init; }
    /// <summary>production, staging or development. By default CAUDALS_ENVIRONMENT, then production.</summary>
    public string? Environment { get; init; }
    /// <summary>Your own version label, such as a git sha. By default CAUDALS_RELEASE.</summary>
    public string? Release { get; init; }
    /// <summary>Turns sending off. CAUDALS_ENABLED=false does the same.</summary>
    public bool Enabled { get; init; } = true;
    /// <summary>The share of the traces to send, from 0 to 1.</summary>
    public double SampleRate { get; init; } = 1;
    /// <summary>Sees every text of the inputs, outputs, comments, attributes and metadata before it is queued.</summary>
    public Func<string, string>? Mask { get; init; }
    /// <summary>How often the events are sent.</summary>
    public TimeSpan FlushInterval { get; init; } = TimeSpan.FromSeconds(1);
    /// <summary>How many events wait in memory. When it is full, the oldest are dropped.</summary>
    public int MaxQueue { get; init; } = 10_000;
    /// <summary>Gets what goes wrong. By default, System.Diagnostics.Trace.</summary>
    public Action<string>? Log { get; init; }

    internal Func<string, string?> Variable { get; init; } = System.Environment.GetEnvironmentVariable;
}
