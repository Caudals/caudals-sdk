using System.Diagnostics;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Xunit;

namespace Caudals.Tests;

/// <summary>Runs ../python/tests/mock_api.py, which behaves like the public API.</summary>
public sealed class Mock : IDisposable
{
    private static readonly HttpClient Http = new();
    private readonly Process process;

    public string Url { get; }

    public Mock()
    {
        CaudalsApi.Waits = [TimeSpan.Zero, TimeSpan.Zero, TimeSpan.Zero];
        process = Process.Start(new ProcessStartInfo(Environment.GetEnvironmentVariable("PYTHON") ?? "python3", [Path.Combine(Repository, "python", "tests", "mock_api.py")]) { RedirectStandardOutput = true, RedirectStandardInput = true })!;
        Url = process.StandardOutput.ReadLine()!;
    }

    public static string Repository
    {
        get
        {
            var folder = new DirectoryInfo(AppContext.BaseDirectory);
            while (!Directory.Exists(Path.Combine(folder!.FullName, "testdata"))) folder = folder.Parent;
            return folder.FullName;
        }
    }

    public JsonNode Control(string action, object? body = null) =>
        Http.PostAsync($"{Url}/_mock/{action}", new StringContent(JsonSerializer.Serialize(body ?? new { }), Encoding.UTF8, "application/json")).GetAwaiter().GetResult().Content.ReadFromJsonAsync<JsonNode>().GetAwaiter().GetResult()!;

    public JsonArray Requests => Control("requests").AsArray();
    public void Fail(string path, int status, int times) => Control("fail", new { path, status, times });
    public void Dispose() => process.Kill();
}

public sealed class CaudalsTests : IClassFixture<Mock>, IAsyncLifetime
{
    private const string Key = "caudals_sk_test_made_up";
    private const string TraceId = "4bf92f3577b34da6a3ce929d0e0e4736";

    private readonly Mock mock;
    private readonly List<CaudalsClient> open = [];

    public CaudalsTests(Mock mock)
    {
        this.mock = mock;
        mock.Control("reset");
    }

    public Task InitializeAsync() => Task.CompletedTask;

    public async Task DisposeAsync()
    {
        foreach (var client in open) await client.DisposeAsync();
        Assert.Null(Span.Current);
    }

    private CaudalsClient Start(string? key = Key, string? agent = "patient-agent", Func<string, string>? mask = null, bool enabled = true, double sample = 1, int most = 10_000, double seconds = 3600, string? environment = null, string? release = null)
    {
        // The variables of the computer the tests run on are not seen.
        var client = new CaudalsClient(new() { ApiKey = key, Agent = agent, BaseUrl = mock.Url, Mask = mask, Enabled = enabled, SampleRate = sample, MaxQueue = most, FlushInterval = TimeSpan.FromSeconds(seconds), Environment = environment, Release = release, Variable = name => name == "CAUDALS_CONFIG" ? "no-such-file.json" : null, Log = _ => { } });
        open.Add(client);
        return client;
    }

    private async Task<JsonArray> Events(CaudalsClient client)
    {
        Assert.True(await client.FlushAsync(), "events were left in the queue");
        return mock.Control("events").AsArray();
    }

    /// <summary>The same turn as every other language: testdata/turn.json.</summary>
    [Fact]
    public async Task ATurnBecomesTheEventsEveryLanguageSends()
    {
        var caudals = Start(environment: "staging", release: "2026.12.1", mask: text => text.Replace("ana@halvia.example", "[email]"));
        const string question = "Can I take ibuprofen? I am ana@halvia.example", reply = "It depends on your history. A doctor can tell you today.";
        string trace;
        using (var turn = caudals.Trace("answer"))
        {
            trace = turn.TraceId;
            turn.SetInput(question).SetSession("c_81").SetUser("p_2209").AddTags("web").SetMetadata("plan", "basic");
            using (var search = caudals.Span(Kind.Retrieval, "search"))
                search.SetRetrieval("ibuprofen", new Document("leaflet-12", "Ibuprofen is not for people with a stomach ulcer.", 0.82, "leaflets"));
            using (var chat = caudals.Span(Kind.Llm, "chat"))
                chat.SetInput(new[] { new { role = "user", content = question } }).SetModel("openai", "gpt-5-mini", new { temperature = 0.2 }).SetUsage(812, 164).SetOutput(reply);
            await caudals.SpanAsync(Kind.Agent, "booking", async booking =>
            {
                booking.SetAgent("booking").SetAttribute("attempts", 1);
                await Task.Yield();
                using var book = caudals.Span(Kind.Tool, "book");
                book.SetTool("book_consultation", new { slot = "10:00", email = "ana@halvia.example" }, callId: "call_1").SetError("SlotTaken", "That slot is taken");
                return true;
            });
            turn.SetOutput(reply);
        }
        caudals.Feedback(trace, new() { Score = 1, Comment = "Thanks, ana@halvia.example", UserId = "p_2209" });
        var want = JsonNode.Parse(File.ReadAllText(Path.Combine(Mock.Repository, "testdata", "turn.json")))!["events"];
        var got = SameShape(await Events(caudals));
        Assert.True(JsonNode.DeepEquals(want, got), got.ToJsonString());
    }

    /// <summary>Ids become names and times go, so that two runs can be compared.</summary>
    private static JsonArray SameShape(JsonArray all)
    {
        var names = all.ToDictionary(e => e!["id"]!.ToString(), e => e!["type"]!.ToString() switch { "trace" => "T", "feedback" => "F", _ => e["name"]!.ToString() });
        foreach (var one in all.Select(e => e!.AsObject()))
        {
            foreach (var field in new[] { "started_at", "ended_at" })
            {
                if (one["type"]!.ToString() != "feedback") Assert.Matches(new Regex(@"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$"), one[field]!.ToString());
                one.Remove(field);
            }
            foreach (var field in new[] { "id", "trace_id", "parent_id" }) if (one[field] is { } id) one[field] = names[id.ToString()];
        }
        return all;
    }

    [Fact]
    public async Task AStepWithNoTurnMakesOne()
    {
        var caudals = Start();
        using (var span = caudals.Span(Kind.Llm, "chat")) span.SetInput("Hello").SetOutput("Hi").SetSession("c_1");
        var all = await Events(caudals);
        Assert.Equal(2, all.Count);
        Assert.Equal(["trace", "chat", "Hello", "Hi", "c_1"], new[] { "type", "name", "input", "output", "session_id" }.Select(f => all[1]![f]!.ToString()));
        Assert.Equal(all[1]!["id"]!.ToString(), all[0]!["trace_id"]!.ToString());
    }

    [Fact]
    public async Task WhatTheWorkThrowsIsRecordedAndGoesOn()
    {
        var caudals = Start();
        await Assert.ThrowsAsync<InvalidOperationException>(() => caudals.TraceAsync<int>("answer", _ => throw new InvalidOperationException("gone")));
        var turn = (await Events(caudals))[0]!;
        Assert.Equal("""{"type":"InvalidOperationException","message":"gone"}""", turn["error"]!.ToJsonString());
        Assert.Equal("error", turn["status"]!.ToString());
    }

    [Fact]
    public async Task StepsAtTheSameTimeKeepTheirOwnPlace()
    {
        var caudals = Start();
        using (var turn = caudals.Trace("answer"))
        {
            await Task.WhenAll(Enumerable.Range(0, 5).Select(i => caudals.SpanAsync(Kind.Agent, "a" + i, async _ =>
            {
                await Task.Delay(5);
                using var inner = caudals.Span(Kind.Tool, "t" + i);
                return 0;
            })));
            Assert.Same(turn, Span.Current);
        }
        var all = (await Events(caudals)).Select(e => e!).ToList();
        var ids = all.ToDictionary(e => e["name"]!.ToString(), e => e["id"]!.ToString());
        for (var i = 0; i < 5; i++) Assert.Equal(ids["a" + i], all.Single(e => e["name"]!.ToString() == "t" + i)["parent_id"]!.ToString());
    }

    [Fact]
    public async Task TheMaskNeverLetsTheOriginalOut()
    {
        var caudals = Start(mask: _ => throw new InvalidOperationException("no"));
        using (var turn = caudals.Trace("answer")) turn.SetInput(new { question = "I am Ana" });
        Assert.Equal("""{"question":"[masking failed]"}""", (await Events(caudals))[0]!["input"]!.ToJsonString());
    }

    private sealed class Broken
    {
        public string Value => throw new InvalidOperationException("no");
    }

    [Fact]
    public async Task StrangeValuesDoNotStopTheProgram()
    {
        var caudals = Start();
        var turn = caudals.Trace("answer");
        turn.SetInput(new Broken()).SetOutput(new string('ñ', 256 * 1024)).SetMetadata("odd", new object?[] { double.NaN, null }).Dispose();
        turn.SetOutput("too late").Dispose();
        var all = await Events(caudals);
        Assert.Single(all);
        Assert.Equal("[not serializable]", all[0]!["input"]!.ToString());
        Assert.Equal("""["NaN",null]""", all[0]!["metadata"]!["odd"]!.ToJsonString());
        var output = all[0]!["output"]!.ToString();
        Assert.True(output.EndsWith("ñ…[truncated]", StringComparison.Ordinal) && Encoding.UTF8.GetByteCount(output) <= 256 * 1024);
    }

    [Fact]
    public async Task NothingIsSentWithoutAKeyAnAgentOrWhenOff()
    {
        foreach (var caudals in new[] { Start(enabled: false), Start(key: null), Start(agent: null), Start(sample: 0) })
        {
            using (var turn = caudals.Trace("answer"))
            {
                using (var chat = caudals.Span(Kind.Llm, "chat")) chat.SetInput("Hello").SetError(new InvalidOperationException("no"));
                turn.SetOutput("Hi").AddTags("web");
            }
            Assert.True(await caudals.FlushAsync());
        }
        Assert.Empty(mock.Requests);
    }

    [Fact]
    public async Task SendingIsTriedAgainAndNeverTwice()
    {
        var caudals = Start();
        mock.Fail("/v1/ingest", 503, 2);
        caudals.Feedback(TraceId, new() { Score = 0 });
        Assert.Single(await Events(caudals));
        Assert.Equal(3, mock.Requests.Count);
        mock.Fail("/v1/ingest", 500, 4);
        caudals.Feedback(TraceId, new() { Score = 1 });
        await caudals.FlushAsync();
        Assert.Equal(new Stats(0, 1, 0, 1, 0), caudals.Stats);
    }

    [Fact]
    public async Task ARefusedKeyIsNotTriedAgain()
    {
        var caudals = Start(key: "caudals_sk_live_wrong");
        caudals.Feedback(TraceId, new() { Score = 1 });
        await caudals.FlushAsync();
        Assert.Single(mock.Requests);
        Assert.Equal(1, caudals.Stats.Failed);
    }

    [Fact]
    public async Task AFullQueueDropsTheOldest()
    {
        var caudals = Start(most: 10);
        for (var i = 0; i < 15; i++) caudals.Feedback(TraceId, new() { Id = "f" + i });
        var all = await Events(caudals);
        Assert.Equal(10, all.Count);
        Assert.Equal("f5", all[0]!["id"]!.ToString());
        Assert.Equal(5, caudals.Stats.Dropped);
    }

    [Fact]
    public async Task LargeBatchesAreSplitAndCompressed()
    {
        var caudals = Start();
        mock.Fail("/v1/ingest", 413, 1);
        for (var i = 0; i < 40; i++) caudals.Feedback(TraceId, new() { Id = "f" + i, Comment = new string('x', 2000) });
        Assert.Equal(40, (await Events(caudals)).Count);
        var all = mock.Requests;
        Assert.Equal(3, all.Count);
        Assert.True(all[0]!["gzipped"]!.GetValue<bool>());
        Assert.Equal("Bearer " + Key, all[0]!["headers"]!["authorization"]!.ToString());
        Assert.StartsWith("caudals-dotnet/" + CaudalsApi.Version, all[0]!["headers"]!["user-agent"]!.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task EventsLeaveByThemselves()
    {
        var caudals = Start(seconds: 0.02);
        for (var round = 1; round <= 2; round++)
        {
            caudals.Feedback(TraceId, new() { Score = 1 });
            for (var i = 0; i < 200 && caudals.Stats.Sent < round; i++) await Task.Delay(10);
            Assert.Equal(round, caudals.Stats.Sent);
        }
    }

    [Fact]
    public async Task TheApi()
    {
        var api = Start().Api;
        mock.Fail("/v1/agents/patient-agent", 502, 1);
        Assert.Equal("patient-agent", (await api.GetAsync("/agents/patient-agent"))["slug"]!.ToString());
        // The mock gives three at most in a page.
        string? dataset = null;
        await foreach (var one in api.ListAsync("/datasets")) dataset = one["id"]!.ToString();
        var cases = 0;
        await foreach (var one in api.ListAsync($"/datasets/{dataset}/cases?version=latest")) cases++;
        Assert.True(cases > 3);
        Assert.Equal("triage", (await api.PostAsync("/agents", new { name = "Triage" }))["slug"]!.ToString());
        Assert.NotNull(mock.Requests[^1]!["headers"]!["idempotency-key"]);
        var missing = await Assert.ThrowsAsync<CaudalsApiException>(() => api.GetAsync("/agents/nobody"));
        Assert.Equal((404, "not_found"), (missing.Status, missing.Code));
        Assert.NotNull(missing.RequestId);
        Assert.Equal(401, (await Assert.ThrowsAsync<CaudalsApiException>(() => Start(key: null).Api.GetAsync("/me"))).Status);
        Assert.Equal(0, (await Assert.ThrowsAsync<CaudalsApiException>(() => new CaudalsApi(Key, "http://127.0.0.1:9").GetAsync("/me"))).Status);
    }

    [Fact]
    public void AnArgumentWinsOverTheEnvironmentAndThatOverTheFile()
    {
        var file = Path.GetTempFileName();
        File.WriteAllText(file, """{"api_key":"from-file","base_url":"https://file.example"}""");
        var variables = new Dictionary<string, string> { ["CAUDALS_CONFIG"] = file };
        var settings = new Settings(variables.GetValueOrDefault);
        Assert.Equal("from-file https://file.example", settings.Key(null) + " " + settings.Base(null));
        (variables["CAUDALS_API_KEY"], variables["CAUDALS_BASE_URL"], variables["CAUDALS_ENABLED"]) = ("from-env", "https://env.example/", "No");
        Assert.Equal("from-env https://env.example", settings.Key(null) + " " + settings.Base(null));
        Assert.Equal("argument", settings.Key("argument"));
        Assert.True(settings.Off);
        File.Delete(file);
    }
}
