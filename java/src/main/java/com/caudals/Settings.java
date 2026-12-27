package com.caudals;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/** An argument wins over the environment, which wins over the file that {@code caudals login} writes. */
final class Settings {
    private final Map<String, String> environment;
    private final Map<?, ?> file;

    Settings(Map<String, String> environment) {
        this.environment = environment;
        this.file = file();
    }

    private Map<?, ?> file() {
        try {
            String own = environment.get("CAUDALS_CONFIG");
            String xdg = environment.get("XDG_CONFIG_HOME");
            Path folder = xdg == null || xdg.isEmpty() ? Path.of(System.getProperty("user.home"), ".config") : Path.of(xdg);
            return (Map<?, ?>) Json.read(Files.readAllBytes(own == null || own.isEmpty() ? folder.resolve("caudals").resolve("config.json") : Path.of(own)));
        } catch (Exception none) {
            return Map.of();
        }
    }

    String get(String argument, String name, String otherwise) {
        for (String value : new String[] {argument, environment.get(name)}) {
            if (value != null && !value.isBlank()) return value.trim();
        }
        return otherwise;
    }

    String key(String argument) {
        Object saved = file.get("api_key");
        return get(argument, "CAUDALS_API_KEY", saved == null ? null : saved.toString());
    }

    String base(String argument) {
        Object saved = file.get("base_url");
        return get(argument, "CAUDALS_BASE_URL", saved == null ? "https://api.caudals.com" : saved.toString()).replaceAll("/+$", "");
    }

    boolean off() {
        return Set.of("false", "0", "no", "off").contains(get(null, "CAUDALS_ENABLED", "").toLowerCase(Locale.ROOT));
    }
}
