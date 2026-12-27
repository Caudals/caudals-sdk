using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Caudals;

/// <summary>Values as JSON, with every text masked and cut to size.</summary>
internal sealed class Clean(Func<string, string>? mask, Action<string> log)
{
    private const int LongestText = 256 * 1024;
    private const string Cut = "…[truncated]";

    internal static readonly JsonSerializerOptions Json = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
        ReferenceHandler = ReferenceHandler.IgnoreCycles,
    };

    private int warned;

    internal JsonNode? Value(object? value)
    {
        try
        {
            return value is Exception error ? JsonValue.Create(Text(error.Message)) : Walk(JsonSerializer.SerializeToNode(value, Json));
        }
        catch (Exception)
        {
            return "[not serializable]";
        }
    }

    private JsonNode? Walk(JsonNode? node) => node switch
    {
        JsonObject all => new JsonObject(all.Select(p => KeyValuePair.Create(p.Key, Walk(p.Value)))),
        JsonArray all => new JsonArray(all.Select(Walk).ToArray()),
        JsonValue one when one.GetValueKind() == JsonValueKind.String => JsonValue.Create(Text(one.ToString())),
        _ => node?.DeepClone(),
    };

    internal string Text(string value)
    {
        if (mask is not null && value.Length > 0)
        {
            try
            {
                value = mask(value) ?? "";
            }
            catch (Exception broken)
            {
                if (Interlocked.Exchange(ref warned, 1) == 0) log($"caudals: the mask failed, so texts are replaced: {broken.GetType().Name}");
                return "[masking failed]";
            }
        }
        if (value.Length * 3L <= LongestText || Encoding.UTF8.GetByteCount(value) <= LongestText) return value;
        int bytes = 0, fits = 0, most = LongestText - Encoding.UTF8.GetByteCount(Cut);
        foreach (var rune in value.EnumerateRunes())
        {
            if ((bytes += rune.Utf8SequenceLength) > most) break;
            fits += rune.Utf16SequenceLength;
        }
        return string.Concat(value.AsSpan(0, fits), Cut);
    }
}
