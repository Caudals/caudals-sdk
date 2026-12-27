using System.Text.Json;
using System.Text.Json.Nodes;

namespace Caudals;

/// <summary>
/// Sends the traces of an AI agent to Caudals. Make one when the program starts and share it. Tracing never stops your
/// program: what goes wrong goes to <see cref="CaudalsOptions.Log"/>. What is queued is sent when the program ends.
/// </summary>
/// <example>
/// <code>
/// await using var caudals = new CaudalsClient(new() { Agent = "patient-agent" });
///
/// using var turn = caudals.Trace("answer");
/// turn.SetInput(question);
/// </code>
/// </example>
public sealed class CaudalsClient : IAsyncDisposable, IDisposable
{
    private static readonly TimeSpan AtTheEnd = TimeSpan.FromSeconds(5);

    private readonly double sampleRate;
    private readonly Exporter? exporter;
    private readonly Action<string> log;
    private int warned;

    internal string? Agent { get; }
    internal string Environment { get; }
    internal string? Release { get; }
    internal Clean Clean { get; }

    /// <summary>Calls the rest of Caudals with the same key.</summary>
    public CaudalsApi Api { get; }

    /// <summary>Starts a client. It never fails: without a key it warns and sends nothing.</summary>
    public CaudalsClient(CaudalsOptions? options = null)
    {
        options ??= new();
        var settings = new Settings(options.Variable);
        log = options.Log ?? (text => System.Diagnostics.Trace.TraceWarning(text));
        Agent = settings.Get(options.Agent, "CAUDALS_AGENT");
        Environment = settings.Get(options.Environment, "CAUDALS_ENVIRONMENT") ?? "production";
        Release = settings.Get(options.Release, "CAUDALS_RELEASE");
        sampleRate = options.SampleRate;
        Clean = new(options.Mask, log);
        Api = new(settings, options.ApiKey, options.BaseUrl);
        if (!options.Enabled || settings.Off) return;
        if (Api.Key is null)
        {
            log("caudals: no API key. Set CAUDALS_API_KEY or run `caudals login`. Nothing will be sent.");
            return;
        }
        exporter = new(Api, log, options.FlushInterval > TimeSpan.Zero ? options.FlushInterval : TimeSpan.FromSeconds(1), Math.Max(1, options.MaxQueue));
        AppDomain.CurrentDomain.ProcessExit += AtExit;
    }

    private CaudalsClient(CaudalsClient other, string agent)
        => (Agent, Environment, Release, Clean, Api, sampleRate, exporter, log) = (agent, other.Environment, other.Release, other.Clean, other.Api, other.sampleRate, other.exporter, other.log);

    /// <summary>The same client for another of your agents.</summary>
    public CaudalsClient ForAgent(string slug) => new(this, slug);

    /// <summary>Opens a turn: what your agent does to answer once. Inside another one, it is a step of it.</summary>
    public Span Trace(string name) => (Caudals.Span.Current is null ? Caudals.Span.Turn(this, name) : Caudals.Span.Step(this, Kind.Function, name)).Open();

    /// <summary>Opens a step: a call to a model, a tool, a search. With no turn around it, it makes one that mirrors it.</summary>
    public Span Span(Kind kind, string name) => Caudals.Span.Step(this, kind, name).Open();

    /// <summary>Does something as a turn. What it throws is recorded and goes on.</summary>
    public Task<T> TraceAsync<T>(string name, Func<Span, Task<T>> work) => RunAsync(() => Trace(name), work);

    /// <summary>Does something as a step. What it throws is recorded and goes on.</summary>
    public Task<T> SpanAsync<T>(Kind kind, string name, Func<Span, Task<T>> work) => RunAsync(() => Span(kind, name), work);

    private static async Task<T> RunAsync<T>(Func<Span> open, Func<Span, Task<T>> work)
    {
        ArgumentNullException.ThrowIfNull(work);
        using var span = open();
        try
        {
            return await work(span).ConfigureAwait(false);
        }
        catch (Exception error)
        {
            span.SetError(error);
            throw;
        }
    }

    /// <summary>Records what somebody thinks of the answer of a trace, and gives its id.</summary>
    public string Feedback(string traceId, Feedback feedback)
    {
        ArgumentNullException.ThrowIfNull(feedback);
        var id = feedback.Id ?? Guid.NewGuid().ToString();
        if (JsonSerializer.SerializeToNode(feedback, Clean.Json) is not JsonObject one) return id;
        (one["type"], one["id"], one["trace_id"]) = ("feedback", id, traceId);
        foreach (var field in new[] { "comment", "correction" }) if (one[field] is { } text) one[field] = Clean.Text(text.ToString());
        Emit(one);
        return id;
    }

    /// <summary>Sends what is queued, waiting five seconds at most when you do not say how long. True when nothing is left.</summary>
    public Task<bool> FlushAsync(TimeSpan? atMost = null) => exporter?.FlushAsync(atMost ?? AtTheEnd) ?? Task.FromResult(true);

    /// <summary>What became of the events.</summary>
    public Stats Stats => exporter?.Stats() ?? new(0, 0, 0, 0, 0);

    internal bool Recording()
    {
        if (exporter is null || (sampleRate < 1 && Random.Shared.NextDouble() >= sampleRate)) return false;
        if (Agent is not null) return true;
        if (Interlocked.Exchange(ref warned, 1) == 0) log("caudals: no agent is set, so traces are not sent. Set it in the options or in CAUDALS_AGENT.");
        return false;
    }

    internal void Emit(JsonObject one)
    {
        try
        {
            exporter?.Add(one);
        }
        catch (Exception unexpected)
        {
            log($"caudals: could not queue an event: {unexpected.Message}");
        }
    }

    private void AtExit(object? sender, EventArgs e) => Dispose();

    /// <summary>Sends what is queued, for five seconds at most, and stops.</summary>
    public async ValueTask DisposeAsync()
    {
        AppDomain.CurrentDomain.ProcessExit -= AtExit;
        if (exporter is not null) await exporter.StopAsync(AtTheEnd).ConfigureAwait(false);
    }

    /// <summary>The same as <see cref="DisposeAsync"/>, for code that cannot await.</summary>
    public void Dispose() => Task.Run(() => DisposeAsync().AsTask()).GetAwaiter().GetResult();
}
