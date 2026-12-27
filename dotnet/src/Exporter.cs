using System.Text;
using System.Text.Json.Nodes;

namespace Caudals;

/// <summary>Queues events and sends them every second, or as soon as there are a hundred.</summary>
internal sealed class Exporter(CaudalsApi api, Action<string> log, TimeSpan every, int limit)
{
    private const int MostEvents = 1000;
    private const int MostBytes = 4_500_000; // the API takes 5 MB
    private const int Soon = 100;

    private readonly Queue<byte[]> queue = new();
    private readonly SemaphoreSlim sending = new(1, 1); // one request at a time
    private readonly SemaphoreSlim wake = new(0, 1);
    private readonly CancellationTokenSource end = new();
    private Task? loop;
    private bool stopped;
    private bool refused;
    private long sent;
    private long dropped;
    private long failed;
    private long rejected;

    internal void Add(JsonObject one)
    {
        var bytes = Encoding.UTF8.GetBytes(one.ToJsonString(Clean.Json));
        lock (queue)
        {
            if (stopped) return;
            if (bytes.Length > MostBytes)
            {
                failed++;
                log("caudals: dropped an event larger than 4.5 MB");
                return;
            }
            if (queue.Count >= limit)
            {
                queue.Dequeue();
                if (++dropped % 1000 == 1) log($"caudals: the queue is full, so the oldest events are dropped: {dropped} so far");
            }
            queue.Enqueue(bytes);
            if (loop is null)
            {
                using (ExecutionContext.SuppressFlow()) loop = Task.Run(RunAsync);
            }
            if (queue.Count >= Soon && wake.CurrentCount == 0) wake.Release();
        }
    }

    private async Task RunAsync()
    {
        try
        {
            while (true)
            {
                await wake.WaitAsync(every, end.Token).ConfigureAwait(false);
                await DrainAsync().ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException)
        {
            // The client was closed.
        }
    }

    /// <summary>Sends until the queue is empty. When it returns, nothing is on its way.</summary>
    private async Task DrainAsync()
    {
        await sending.WaitAsync(end.Token).ConfigureAwait(false);
        try
        {
            while (Take() is { Count: > 0 } batch) await PostAsync(batch).ConfigureAwait(false);
        }
        finally
        {
            sending.Release();
        }
    }

    private List<byte[]> Take()
    {
        var batch = new List<byte[]>();
        lock (queue)
        {
            for (var size = 0; queue.Count > 0 && batch.Count < MostEvents; batch.Add(queue.Dequeue()))
            {
                size += queue.Peek().Length + 1;
                if (size > MostBytes && batch.Count > 0) break;
            }
        }
        return batch;
    }

    private async Task PostAsync(List<byte[]> batch)
    {
        using var body = new MemoryStream();
        body.Write(Encoding.UTF8.GetBytes($$"""{"sdk":{"name":"caudals-dotnet","version":"{{CaudalsApi.Version}}"},"events":["""));
        for (var i = 0; i < batch.Count; i++)
        {
            if (i > 0) body.WriteByte((byte)',');
            body.Write(batch[i]);
        }
        body.Write("]}"u8);
        try
        {
            var (status, answer, requestId) = await api.SendAsync(HttpMethod.Post, "/ingest", body.ToArray(), false, end.Token).ConfigureAwait(false);
            if (status < 300)
            {
                var bad = (JsonNode.Parse(answer) as JsonObject)?["rejected"] as JsonArray;
                if (bad?.Count > 0) log($"caudals: {bad.Count} events were rejected, the first: {bad[0]?["message"]}");
                Count(batch.Count, 0, bad?.Count ?? 0);
                return;
            }
            if (status == 413 && batch.Count > 1)
            {
                await PostAsync(batch[..(batch.Count / 2)]).ConfigureAwait(false);
                await PostAsync(batch[(batch.Count / 2)..]).ConfigureAwait(false);
                return;
            }
            var key = status is 401 or 403;
            if (!key || !refused) log((key ? "caudals: the API key was refused, so events are dropped until it is right: " : "caudals: could not send events: ") + CaudalsApi.Problem(status, answer, requestId).Message);
            refused |= key;
        }
        catch (Exception none) when (none is not OperationCanceledException || !end.IsCancellationRequested)
        {
            log($"caudals: could not reach {api.Base}, dropped {batch.Count} events: {none.Message}");
        }
        Count(0, batch.Count, 0);
    }

    private void Count(int good, int bad, int refusals)
    {
        lock (queue) (sent, failed, rejected) = (sent + good, failed + bad, rejected + refusals);
    }

    internal async Task<bool> FlushAsync(TimeSpan atMost)
    {
        try
        {
            await Task.Run(DrainAsync).WaitAsync(atMost).ConfigureAwait(false);
            return Stats().Queued == 0;
        }
        catch (Exception late) when (late is TimeoutException or OperationCanceledException or ObjectDisposedException)
        {
            return false;
        }
    }

    internal async Task StopAsync(TimeSpan atMost)
    {
        lock (queue)
        {
            if (stopped) return;
            stopped = true;
        }
        await FlushAsync(atMost).ConfigureAwait(false);
        await end.CancelAsync().ConfigureAwait(false);
    }

    internal Stats Stats()
    {
        lock (queue) return new(queue.Count, sent, dropped, failed, rejected);
    }
}
