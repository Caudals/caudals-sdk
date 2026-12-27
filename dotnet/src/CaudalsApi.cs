using System.Globalization;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Caudals;

/// <summary>An answer of the API that is not a success, or no answer at all, which has status 0.</summary>
public sealed class CaudalsApiException : Exception
{
    internal CaudalsApiException(int status, string code, string message, string? requestId = null, Exception? inner = null)
        : base((status == 0 ? "" : status + " ") + code + ": " + message + (requestId is null ? "" : $" (request {requestId})"), inner)
        => (Status, Code, RequestId) = (status, code, requestId);

    /// <summary>The HTTP status, or 0 when there was no answer.</summary>
    public int Status { get; }
    /// <summary>What went wrong, as a word: not_found, rate_limited.</summary>
    public string Code { get; }
    /// <summary>Finds the call in the logs of Caudals.</summary>
    public string? RequestId { get; }
}

/// <summary>
/// Calls the API of Caudals, https://docs.caudals.com/api. Paths go without /v1, such as /agents/patient-agent/topics.
/// It tries again on 429, 5xx and network errors, and a write that is tried twice counts once. Anything else that is not
/// a success throws a <see cref="CaudalsApiException"/>.
/// </summary>
public sealed class CaudalsApi
{
    internal static readonly string Version = typeof(CaudalsApi).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "0";
    internal static TimeSpan[] Waits { get; set; } = [TimeSpan.FromSeconds(0.5), TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(2)];

    private static readonly TimeSpan LongestWait = TimeSpan.FromSeconds(30);
    private static readonly HttpClient Http = new(new SocketsHttpHandler { PooledConnectionLifetime = TimeSpan.FromMinutes(5), AutomaticDecompression = DecompressionMethods.All }) { Timeout = TimeSpan.FromSeconds(30) };
    private static readonly string UserAgent = $"caudals-dotnet/{Version} ({RuntimeInformation.FrameworkDescription}; {(OperatingSystem.IsWindows() ? "windows" : OperatingSystem.IsMacOS() ? "macos" : "linux")})";

    internal string? Key { get; }
    internal string Base { get; }

    /// <summary>A client of the API alone, without tracing. What you leave out is read from the environment.</summary>
    public CaudalsApi(string? apiKey = null, string? baseUrl = null) : this(new Settings(Environment.GetEnvironmentVariable), apiKey, baseUrl) { }

    internal CaudalsApi(Settings settings, string? apiKey, string? baseUrl) => (Key, Base) = (settings.Key(apiKey), settings.Base(baseUrl));

    /// <summary>What is at a path.</summary>
    public Task<JsonNode> GetAsync(string path, CancellationToken cancel = default) => CallAsync(HttpMethod.Get, path, null, cancel);
    /// <summary>Sends something to a path.</summary>
    public Task<JsonNode> PostAsync(string path, object? body, CancellationToken cancel = default) => CallAsync(HttpMethod.Post, path, body, cancel);
    /// <summary>Changes what is at a path.</summary>
    public Task<JsonNode> PatchAsync(string path, object? body, CancellationToken cancel = default) => CallAsync(HttpMethod.Patch, path, body, cancel);
    /// <summary>Replaces what is at a path.</summary>
    public Task<JsonNode> PutAsync(string path, object? body, CancellationToken cancel = default) => CallAsync(HttpMethod.Put, path, body, cancel);
    /// <summary>Deletes what is at a path.</summary>
    public Task DeleteAsync(string path, CancellationToken cancel = default) => CallAsync(HttpMethod.Delete, path, null, cancel);

    /// <summary>Everything at a path, page after page, as you go over it.</summary>
    public async IAsyncEnumerable<JsonNode> ListAsync(string path, [EnumeratorCancellation] CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(path);
        path += (path.Contains('?') ? "&" : "?") + (path.Contains("limit=") ? "" : "limit=200&");
        for (string? cursor = ""; cursor is not null;)
        {
            var page = await GetAsync(path + (cursor.Length == 0 ? "" : "cursor=" + Uri.EscapeDataString(cursor)), cancel).ConfigureAwait(false);
            foreach (var item in page["data"]?.AsArray() ?? []) if (item is not null) yield return item;
            cursor = page["next_cursor"]?.ToString();
        }
    }

    private async Task<JsonNode> CallAsync(HttpMethod method, string path, object? body, CancellationToken cancel)
    {
        if (Key is null) throw new CaudalsApiException(401, "unauthenticated", "No API key. Set CAUDALS_API_KEY or run `caudals login`.");
        try
        {
            var (status, answer, requestId) = await SendAsync(method, path, body is null ? null : JsonSerializer.SerializeToUtf8Bytes(body, Clean.Json), method != HttpMethod.Get, cancel).ConfigureAwait(false);
            if (status >= 300) throw Problem(status, answer, requestId);
            return (answer.Length == 0 ? null : JsonNode.Parse(answer)) ?? new JsonObject();
        }
        catch (Exception none) when (none is HttpRequestException || (none is TaskCanceledException && !cancel.IsCancellationRequested))
        {
            throw new CaudalsApiException(0, "unreachable", $"Could not reach {Base}: {none.Message}", null, none);
        }
    }

    internal static CaudalsApiException Problem(int status, byte[] body, string? requestId)
    {
        JsonNode? error = null;
        try { error = (JsonNode.Parse(body) as JsonObject)?["error"] as JsonObject; }
        catch (JsonException) { /* an answer of something in the middle, such as a proxy */ }
        return new(status, error?["code"]?.ToString() ?? "http_" + status, error?["message"]?.ToString() ?? "The call failed.", requestId);
    }

    internal async Task<(int Status, byte[] Body, string? RequestId)> SendAsync(HttpMethod method, string path, byte[]? body, bool write, CancellationToken cancel)
    {
        var once = Guid.NewGuid().ToString();
        var zip = body?.Length > 16 * 1024;
        if (zip) body = Zip(body!);
        for (var attempt = 0; ; attempt++)
        {
            var asked = TimeSpan.Zero;
            try
            {
                using var request = new HttpRequestMessage(method, Base + "/v1" + path);
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", Key);
                request.Headers.Accept.ParseAdd("application/json");
                request.Headers.TryAddWithoutValidation("User-Agent", UserAgent);
                if (write) request.Headers.Add("Idempotency-Key", once);
                if (body is not null)
                {
                    request.Content = new ByteArrayContent(body);
                    request.Content.Headers.ContentType = new MediaTypeHeaderValue("application/json");
                    if (zip) request.Content.Headers.ContentEncoding.Add("gzip");
                }
                using var answer = await Http.SendAsync(request, cancel).ConfigureAwait(false);
                var status = (int)answer.StatusCode;
                if ((status != 429 && status < 500) || attempt >= Waits.Length)
                {
                    var requestId = answer.Headers.TryGetValues("x-request-id", out var ids) ? ids.FirstOrDefault() : null;
                    return (status, await answer.Content.ReadAsByteArrayAsync(cancel).ConfigureAwait(false), requestId);
                }
                asked = answer.Headers.RetryAfter?.Delta ?? TimeSpan.Zero;
            }
            catch (Exception none) when (attempt < Waits.Length && (none is HttpRequestException || (none is TaskCanceledException && !cancel.IsCancellationRequested)))
            {
                // Tried again below.
            }
            var wait = asked > LongestWait ? LongestWait : asked;
            await Task.Delay(wait > Waits[attempt] ? wait : Waits[attempt], cancel).ConfigureAwait(false);
        }
    }

    private static byte[] Zip(byte[] body)
    {
        using var into = new MemoryStream();
        using (var gzip = new GZipStream(into, CompressionLevel.Fastest)) gzip.Write(body);
        return into.ToArray();
    }
}
