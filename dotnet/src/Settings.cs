using System.Text.Json.Nodes;

namespace Caudals;

/// <summary>An argument wins over the environment, which wins over the file that `caudals login` writes.</summary>
internal sealed class Settings(Func<string, string?> variable)
{
    private readonly JsonObject? file = Read(variable);

    private static JsonObject? Read(Func<string, string?> variable)
    {
        try
        {
            var folder = variable("XDG_CONFIG_HOME") is { Length: > 0 } xdg ? xdg : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".config");
            var path = variable("CAUDALS_CONFIG") is { Length: > 0 } own ? own : Path.Combine(folder, "caudals", "config.json");
            return File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) as JsonObject : null;
        }
        catch (Exception)
        {
            return null;
        }
    }

    internal string? Get(string? argument, string name) => new[] { argument, variable(name) }.FirstOrDefault(v => !string.IsNullOrWhiteSpace(v))?.Trim();
    internal string? Key(string? argument) => Get(argument, "CAUDALS_API_KEY") ?? file?["api_key"]?.ToString();
    internal string Base(string? argument) => (Get(argument, "CAUDALS_BASE_URL") ?? file?["base_url"]?.ToString() ?? "https://api.caudals.com").TrimEnd('/');
    internal bool Off => Get(null, "CAUDALS_ENABLED")?.ToLowerInvariant() is "false" or "0" or "no" or "off";
}
