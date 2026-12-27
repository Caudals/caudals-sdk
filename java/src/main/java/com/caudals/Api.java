package com.caudals;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.UUID;
import java.util.stream.Stream;
import java.util.stream.StreamSupport;
import java.util.zip.GZIPOutputStream;

/**
 * Calls <a href="https://docs.caudals.com/api">the API of Caudals</a>. Paths go without /v1, such as
 * {@code /agents/patient-agent/topics}. An answer comes as maps, lists, texts, numbers and booleans.
 *
 * <p>It tries again on 429, 5xx and network errors, and a write that is tried twice counts once. Anything else that
 * is not a success throws an {@link ApiException}.
 */
public final class Api {
    static final String VERSION = version();
    private static final String USER_AGENT = "caudals-java/" + VERSION + " (java " + System.getProperty("java.version") + "; " + System.getProperty("os.name", "unknown").replaceAll("\\s", "") + ")";
    private static final double LONGEST_WAIT = 30;

    static long[] waits = {500, 1000, 2000};

    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
    final String key;
    final String base;

    Api(String key, String base) {
        this.key = key;
        this.base = base;
    }

    /** A client of the API alone, without tracing, with the key of the environment or of {@code caudals login}. */
    public static Api fromEnvironment() {
        Settings settings = new Settings(System.getenv());
        return new Api(settings.key(null), settings.base(null));
    }

    /** What is at a path. */
    public Map<String, Object> get(String path) {
        return call("GET", path, null);
    }

    /** Sends something to a path. */
    public Map<String, Object> post(String path, Object body) {
        return call("POST", path, body);
    }

    /** Changes what is at a path. */
    public Map<String, Object> patch(String path, Object body) {
        return call("PATCH", path, body);
    }

    /** Replaces what is at a path. */
    public Map<String, Object> put(String path, Object body) {
        return call("PUT", path, body);
    }

    /** Deletes what is at a path. */
    public void delete(String path) {
        call("DELETE", path, null);
    }

    /** Everything at a path, page after page, as you read the stream. */
    public Stream<Map<String, Object>> list(String path) {
        Iterable<Map<String, Object>> pages = () -> new Pages(path);
        return StreamSupport.stream(pages.spliterator(), false);
    }

    private final class Pages implements Iterator<Map<String, Object>> {
        private final String path;
        private final Deque<Map<String, Object>> ready = new ArrayDeque<>();
        private String cursor = "";

        Pages(String path) {
            this.path = path + (path.contains("?") ? "&" : "?") + (path.matches(".*[?&]limit=.*") ? "" : "limit=200&");
        }

        @Override
        @SuppressWarnings("unchecked")
        public boolean hasNext() {
            while (ready.isEmpty() && cursor != null) {
                Map<String, Object> page = get(path + (cursor.isEmpty() ? "" : "cursor=" + URLEncoder.encode(cursor, StandardCharsets.UTF_8)));
                ready.addAll((List<Map<String, Object>>) page.getOrDefault("data", List.of()));
                cursor = (String) page.get("next_cursor");
            }
            return !ready.isEmpty();
        }

        @Override
        public Map<String, Object> next() {
            if (!hasNext()) throw new NoSuchElementException();
            return ready.remove();
        }
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> call(String method, String path, Object body) {
        if (key == null) throw new ApiException(401, "unauthenticated", "No API key. Set CAUDALS_API_KEY or run `caudals login`.", null, null);
        HttpResponse<byte[]> answer;
        try {
            answer = send(method, path, body == null ? null : Json.write(body).getBytes(StandardCharsets.UTF_8), method.equals("GET") ? null : UUID.randomUUID().toString());
        } catch (IOException none) {
            throw new ApiException(0, "unreachable", "Could not reach " + base + ": " + none, null, none);
        } catch (InterruptedException stop) {
            Thread.currentThread().interrupt();
            throw new ApiException(0, "interrupted", "The call was interrupted.", null, stop);
        }
        if (answer.statusCode() >= 300) throw problem(answer);
        return answer.body().length == 0 ? Map.of() : (Map<String, Object>) Json.read(answer.body());
    }

    static ApiException problem(HttpResponse<byte[]> answer) {
        return ApiException.of(answer.statusCode(), answer.body(), answer.headers().firstValue("x-request-id").orElse(null));
    }

    HttpResponse<byte[]> send(String method, String path, byte[] body, String idempotency) throws IOException, InterruptedException {
        HttpRequest.Builder request = HttpRequest.newBuilder(URI.create(base + "/v1" + path)).timeout(Duration.ofSeconds(30))
                .header("Authorization", "Bearer " + key).header("Accept", "application/json").header("User-Agent", USER_AGENT);
        if (idempotency != null) request.header("Idempotency-Key", idempotency);
        if (body != null) {
            request.header("Content-Type", "application/json");
            if (body.length > 16 * 1024) {
                request.header("Content-Encoding", "gzip");
                body = gzip(body);
            }
        }
        request.method(method, body == null ? HttpRequest.BodyPublishers.noBody() : HttpRequest.BodyPublishers.ofByteArray(body));
        for (int attempt = 0; ; attempt++) {
            double asked = 0;
            try {
                HttpResponse<byte[]> answer = http.send(request.build(), HttpResponse.BodyHandlers.ofByteArray());
                boolean again = answer.statusCode() == 429 || answer.statusCode() >= 500;
                if (!again || attempt >= waits.length) return answer;
                asked = seconds(answer.headers().firstValue("retry-after").orElse("0"));
            } catch (IOException none) {
                if (attempt >= waits.length) throw none;
            }
            Thread.sleep(Math.max(waits[attempt], (long) (Math.min(asked, LONGEST_WAIT) * 1000)));
        }
    }

    private static double seconds(String text) {
        try {
            return Double.parseDouble(text);
        } catch (NumberFormatException date) {
            return 0;
        }
    }

    private static byte[] gzip(byte[] body) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (GZIPOutputStream zip = new GZIPOutputStream(out)) {
            zip.write(body);
        } catch (IOException never) {
            throw new UncheckedIOException(never);
        }
        return out.toByteArray();
    }

    private static String version() {
        try (InputStream file = Api.class.getResourceAsStream("version")) {
            return file == null ? "0" : new String(file.readAllBytes(), StandardCharsets.UTF_8).trim();
        } catch (IOException never) {
            return "0";
        }
    }
}
