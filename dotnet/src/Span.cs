using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json.Nodes;

namespace Caudals;

/// <summary>
/// One step, or the whole turn when it comes from the outermost <see cref="CaudalsClient.Trace(string)"/>. Open it with
/// `using`, and it ends by itself. None of its methods throws.
/// </summary>
public sealed class Span : IDisposable
{
    private static readonly AsyncLocal<Span?> Here = new();

    private readonly CaudalsClient client;
    private readonly Span turn; // the whole turn. Itself, when this is it
    private readonly bool mirrored; // opened with no turn around it, so the turn says the same as it does
    private readonly bool recording;
    private readonly Span? before; // what was current when it was opened
    private readonly JsonObject one;
    private bool ended;

    private Span(CaudalsClient client, Span? around, string type, string id, string name, bool mirrored)
    {
        this.client = client;
        this.mirrored = mirrored;
        turn = around?.turn ?? this;
        before = mirrored ? null : around;
        recording = around?.recording ?? client.Recording();
        one = new JsonObject { ["type"] = type, ["id"] = id, ["name"] = name, ["started_at"] = Now(), ["status"] = "ok" };
        (Id, TraceId) = (id, turn == this ? id : turn.Id);
    }

    internal static Span Turn(CaudalsClient client, string name)
    {
        var turn = new Span(client, null, "trace", NewId(16), name, false);
        turn.one["agent"] = client.Agent;
        turn.one["environment"] = client.Environment;
        if (client.Release is not null) turn.one["release"] = client.Release;
        return turn;
    }

    internal static Span Step(CaudalsClient client, Kind kind, string? name)
    {
        var around = Current;
        var word = kind.ToString().ToLowerInvariant();
        name = string.IsNullOrEmpty(name) ? word : name;
        var span = new Span(around?.client ?? client, around ?? Turn(client, name), "span", NewId(8), name, around is null);
        span.one["trace_id"] = span.TraceId;
        span.one["kind"] = word;
        if (around is not null && around != around.turn) span.one["parent_id"] = around.Id;
        return span;
    }

    internal Span Open()
    {
        Here.Value = this;
        return this;
    }

    /// <summary>The innermost step that is open, or null. It follows your awaits.</summary>
    public static Span? Current => Here.Value;

    /// <summary>The id of the step.</summary>
    public string Id { get; }
    /// <summary>The id of the whole turn. Keep it next to the answer to record feedback later.</summary>
    public string TraceId { get; }

    /// <summary>Records what went in. Any value that becomes JSON.</summary>
    public Span SetInput(object? value) => Set("input", value);
    /// <summary>Records what came out.</summary>
    public Span SetOutput(object? value) => Set("output", value);
    /// <summary>Records the model of a call, with parameters such as the temperature.</summary>
    public Span SetModel(string provider, string name, object? parameters = null) => Join("model", "provider", provider).Join("model", "name", name).Join("model", "parameters", parameters);
    /// <summary>Records the tokens of a call to a model.</summary>
    public Span SetUsage(long input, long output) => SetUsage(new Usage(input, output));
    /// <summary>Records the tokens of a call to a model.</summary>
    public Span SetUsage(Usage usage) => Set("usage", usage);
    /// <summary>Records a call to a tool.</summary>
    public Span SetTool(string name, object? arguments = null, object? result = null, string? callId = null) => Join("tool", "name", name).Join("tool", "arguments", arguments).Join("tool", "result", result).Join("tool", "call_id", callId);
    /// <summary>Records what the tool answered.</summary>
    public Span SetToolResult(object? result) => Join("tool", "result", result);
    /// <summary>Records a search and the documents it found.</summary>
    public Span SetRetrieval(object query, params Document[] documents) => Join("retrieval", "query", query).Join("retrieval", "documents", documents);
    /// <summary>Records which of your agents does this step.</summary>
    public Span SetAgent(string name) => Join("agent", "name", name);
    /// <summary>Records that this agent hands the conversation to another.</summary>
    public Span SetHandoff(string to) => Join("agent", "handoff_to", to);
    /// <summary>Records anything else about the step.</summary>
    public Span SetAttribute(string key, object? value) => Join("attributes", key, value);

    /// <summary>Records that the step failed.</summary>
    public Span SetError(Exception error)
    {
        ArgumentNullException.ThrowIfNull(error);
        return SetError(error.GetType().Name, error.Message);
    }

    /// <summary>Records that the step failed, with a type of your own.</summary>
    public Span SetError(string type, string message) => Change(all =>
    {
        all["status"] = "error";
        all["error"] = new JsonObject { ["type"] = type, ["message"] = client.Clean.Text(message) };
    });

    /// <summary>Puts the turn in a conversation.</summary>
    public Span SetSession(string? id) => OnTurn(all => all["session_id"] = id, id is not null);
    /// <summary>Says who the turn is for.</summary>
    public Span SetUser(string? id) => OnTurn(all => all["user_id"] = id, id is not null);
    /// <summary>Adds tags to the whole turn.</summary>
    public Span AddTags(params string[] tags) => OnTurn(all => all["tags"] = new JsonArray([.. all["tags"]?.AsArray().Select(t => t?.DeepClone()) ?? [], .. tags.Select(t => (JsonNode)t)]), tags.Length > 0);

    /// <summary>Records something about the whole turn.</summary>
    public Span SetMetadata(string key, object? value)
    {
        turn.Join("metadata", key, value);
        return this;
    }

    private Span OnTurn(Action<JsonObject> change, bool any)
    {
        if (any) turn.Change(change);
        return this;
    }

    private Span Set(string field, object? value)
    {
        if (!recording || value is null) return this;
        var clean = client.Clean.Value(value);
        return Change(all => all[field] = clean);
    }

    private Span Join(string field, string key, object? value)
    {
        if (!recording || value is null) return this;
        var clean = client.Clean.Value(value);
        return Change(all => (all[field] ??= new JsonObject())[key] = clean);
    }

    private Span Change(Action<JsonObject> change)
    {
        if (recording) lock (one) if (!ended) change(one);
        return this;
    }

    /// <summary>Ends the step and queues it. The same as leaving its `using`.</summary>
    public void Dispose()
    {
        if (Current == this) Here.Value = before;
        lock (one)
        {
            if (ended) return;
            ended = true;
            one["ended_at"] = Now();
        }
        if (recording) client.Emit(one);
        if (!mirrored) return;
        turn.Change(all =>
        {
            foreach (var field in new[] { "started_at", "status", "input", "output", "error" })
            {
                if (one[field] is { } value && (field is "started_at" or "status" || all[field] is null)) all[field] = value.DeepClone();
            }
        });
        turn.Dispose();
    }

    private static string Now() => DateTime.UtcNow.ToString("yyyy-MM-dd'T'HH:mm:ss.fff'Z'", CultureInfo.InvariantCulture);
    private static string NewId(int bytes) => Convert.ToHexString(RandomNumberGenerator.GetBytes(bytes)).ToLowerInvariant();
}
