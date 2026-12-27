package com.caudals;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.concurrent.ForkJoinPool;
import java.util.stream.Collectors;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

@SuppressWarnings("unchecked")
class CaudalsTest {
    private static final String KEY = "caudals_sk_test_made_up";
    private static final String TRACE = "4bf92f3577b34da6a3ce929d0e0e4736";

    private static Process process;
    private static String mock; // the address of ../python/tests/mock_api.py
    private final List<Caudals> open = new ArrayList<>();

    @BeforeAll
    static void startTheMock() throws IOException {
        Api.waits = new long[] {0, 0, 0};
        process = new ProcessBuilder(System.getenv().getOrDefault("PYTHON", "python3"), "../python/tests/mock_api.py").redirectError(ProcessBuilder.Redirect.INHERIT).start();
        mock = new BufferedReader(new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8)).readLine();
    }

    @AfterAll
    static void stopTheMock() {
        process.destroy();
    }

    @BeforeEach
    void clean() {
        control("reset", Map.of());
    }

    @AfterEach
    void close() {
        open.forEach(Caudals::close);
        assertNull(Span.current());
    }

    private static Object control(String action, Map<String, Object> body) {
        try {
            HttpRequest request = HttpRequest.newBuilder(URI.create(mock + "/_mock/" + action)).POST(HttpRequest.BodyPublishers.ofString(Json.write(body))).build();
            return Json.read(HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofByteArray()).body());
        } catch (IOException | InterruptedException broken) {
            throw new IllegalStateException(broken);
        }
    }

    private static List<Map<String, Object>> requests() {
        return (List<Map<String, Object>>) control("requests", Map.of());
    }

    private static void fail(String path, int status, int times) {
        control("fail", Map.of("path", path, "status", status, "times", times));
    }

    /** Settings that see nothing of the computer the tests run on. */
    private static Caudals.Builder bare() {
        Caudals.Builder builder = Caudals.builder();
        builder.variables = Map.of("CAUDALS_CONFIG", "no-such-file.json");
        return builder.baseUrl(mock).flushEvery(Duration.ofHours(1));
    }

    private Caudals start(Caudals.Builder builder) {
        Caudals caudals = builder.build();
        open.add(caudals);
        return caudals;
    }

    private Caudals start() {
        return start(bare().apiKey(KEY).agent("patient-agent"));
    }

    private static List<Map<String, Object>> events(Caudals caudals) {
        assertTrue(caudals.flush(Duration.ofSeconds(10)), "events were left in the queue");
        return (List<Map<String, Object>>) control("events", Map.of());
    }

    /** The same turn as every other language: testdata/turn.json. */
    @Test
    void aTurnBecomesTheEventsEveryLanguageSends() throws IOException {
        Caudals caudals = start(bare().apiKey(KEY).agent("patient-agent").environment("staging").release("2026.12.1").mask(text -> text.replace("ana@halvia.example", "[email]")));
        String question = "Can I take ibuprofen? I am ana@halvia.example";
        String reply = "It depends on your history. A doctor can tell you today.";
        String trace;
        try (Span turn = caudals.trace("answer")) {
            trace = turn.traceId();
            turn.setInput(question).setSession("c_81").setUser("p_2209").addTags("web").setMetadata("plan", "basic");
            try (Span search = caudals.span(Kind.RETRIEVAL, "search")) {
                search.setRetrieval("ibuprofen", List.of(Document.of("leaflet-12", "Ibuprofen is not for people with a stomach ulcer.").score(0.82).source("leaflets")));
            }
            try (Span chat = caudals.span(Kind.LLM, "chat")) {
                chat.setInput(List.of(Map.of("role", "user", "content", question)));
                chat.setModel("openai", "gpt-5-mini", Map.of("temperature", 0.2)).setUsage(812, 164).setOutput(reply);
            }
            caudals.span(Kind.AGENT, "booking", booking -> {
                booking.setAgent("booking").setAttribute("attempts", 1);
                try (Span book = caudals.span(Kind.TOOL, "book")) {
                    book.setTool("book_consultation", Map.of("slot", "10:00", "email", "ana@halvia.example")).setToolCallId("call_1");
                    book.setError("SlotTaken", "That slot is taken");
                }
                return null;
            });
            turn.setOutput(reply);
        }
        caudals.feedback(trace, Feedback.of(1).comment("Thanks, ana@halvia.example").user("p_2209"));
        Map<String, Object> want = (Map<String, Object>) Json.read(Files.readAllBytes(Path.of("../testdata/turn.json")));
        assertEquals(want.get("events"), sameShape(events(caudals)));
    }

    /** Ids become names and times go, so that two runs can be compared. */
    private static List<Map<String, Object>> sameShape(List<Map<String, Object>> all) {
        Map<Object, Object> names = new HashMap<>();
        for (Map<String, Object> event : all) names.put(event.get("id"), event.get("type").equals("trace") ? "T" : event.get("type").equals("feedback") ? "F" : event.get("name"));
        for (Map<String, Object> event : all) {
            for (String field : List.of("started_at", "ended_at")) {
                Object time = event.remove(field);
                if (!event.get("type").equals("feedback")) assertTrue(time.toString().matches("\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d:\\d\\d\\.\\d{3}Z"), String.valueOf(time));
            }
            for (String field : List.of("id", "trace_id", "parent_id")) event.computeIfPresent(field, (key, id) -> names.get(id));
        }
        return all;
    }

    @Test
    void aStepWithNoTurnMakesOne() {
        Caudals caudals = start();
        try (Span span = caudals.span(Kind.LLM, "chat")) {
            span.setInput("Hello").setOutput("Hi").setSession("c_1");
        }
        List<Map<String, Object>> all = events(caudals);
        assertEquals(2, all.size());
        assertEquals("trace chat Hello Hi c_1", all.get(1).get("type") + " " + all.get(1).get("name") + " " + all.get(1).get("input") + " " + all.get(1).get("output") + " " + all.get(1).get("session_id"));
        assertEquals(all.get(1).get("id"), all.get(0).get("trace_id"));
    }

    @Test
    void whatTheWorkThrowsIsRecordedAndGoesOn() {
        Caudals caudals = start();
        IOException error = assertThrows(IOException.class, () -> caudals.trace("answer", turn -> {
            throw new IOException("gone");
        }));
        assertEquals("gone", error.getMessage());
        Map<String, Object> turn = events(caudals).get(0);
        assertEquals("error", turn.get("status"));
        assertEquals(Map.of("type", "IOException", "message", "gone"), turn.get("error"));
    }

    @Test
    void otherThreadsKeepTheStep() {
        Caudals caudals = start();
        Executor pool = Caudals.wrap(ForkJoinPool.commonPool());
        try (Span turn = caudals.trace("answer")) {
            CompletableFuture.supplyAsync(() -> caudals.span(Kind.TOOL, "far", span -> 1), pool).join();
            CompletableFuture.runAsync(() -> assertNull(Span.current())).join();
        }
        List<Map<String, Object>> all = events(caudals);
        assertEquals(all.get(1).get("id"), all.get(0).get("trace_id"));
    }

    @Test
    void theMaskNeverLetsTheOriginalOut() {
        Caudals caudals = start(bare().apiKey(KEY).agent("patient-agent").mask(text -> {
            throw new IllegalStateException("no");
        }));
        caudals.trace("answer", turn -> turn.setInput(Map.of("question", "I am Ana")));
        assertEquals(Map.of("question", "[masking failed]"), events(caudals).get(0).get("input"));
    }

    @Test
    void strangeValuesDoNotStopTheProgram() {
        Caudals caudals = start();
        List<Object> itself = new ArrayList<>();
        itself.add(itself);
        Span turn = caudals.trace("answer");
        turn.setInput(itself).setOutput(String.join("", Collections.nCopies(256 * 1024, "ñ"))).setMetadata("odd", new Object[] {Double.NaN, new byte[3], 'x', null}).close();
        turn.setOutput("too late").close();
        List<Map<String, Object>> all = events(caudals);
        assertEquals(1, all.size());
        String output = (String) all.get(0).get("output");
        assertTrue(output.endsWith("ñ…[truncated]") && output.getBytes(StandardCharsets.UTF_8).length <= 256 * 1024);
        assertEquals(java.util.Arrays.asList("NaN", "[3 bytes]", "x", null), ((Map<String, Object>) all.get(0).get("metadata")).get("odd"));
    }

    @Test
    void nothingIsSentWithoutAKeyAnAgentOrWhenOff() {
        for (Caudals.Builder builder : List.of(bare().apiKey(KEY).agent("a").enabled(false), bare().agent("a"), bare().apiKey(KEY), bare().apiKey(KEY).agent("a").sampleRate(0))) {
            Caudals caudals = start(builder);
            try (Span turn = caudals.trace("answer"); Span chat = caudals.span(Kind.LLM, "chat")) {
                chat.setInput("Hello").setError(new IOException("no"));
                turn.setOutput("Hi").addTags("web");
            }
            assertTrue(caudals.flush(Duration.ofSeconds(1)));
        }
        assertEquals(0, requests().size());
    }

    @Test
    void sendingIsTriedAgainAndNeverTwice() {
        Caudals caudals = start();
        fail("/v1/ingest", 503, 2);
        caudals.feedback(TRACE, Feedback.of(0));
        assertEquals(1, events(caudals).size());
        assertEquals(3, requests().size());
        fail("/v1/ingest", 500, 4);
        caudals.feedback(TRACE, Feedback.of(1));
        caudals.flush(Duration.ofSeconds(10));
        assertEquals(Map.of("queued", 0L, "sent", 1L, "dropped", 0L, "failed", 1L, "rejected", 0L), caudals.stats());
    }

    @Test
    void aRefusedKeyIsNotTriedAgain() {
        Caudals caudals = start(bare().apiKey("caudals_sk_live_wrong").agent("patient-agent"));
        caudals.feedback(TRACE, Feedback.of(1));
        caudals.flush(Duration.ofSeconds(10));
        assertEquals(1, requests().size());
        assertEquals(1, caudals.stats().get("failed"));
    }

    @Test
    void aFullQueueDropsTheOldest() {
        Caudals caudals = start(bare().apiKey(KEY).agent("patient-agent").maxQueue(10));
        for (int i = 0; i < 15; i++) caudals.feedback(TRACE, Feedback.of(1).id("f" + i));
        List<Map<String, Object>> all = events(caudals);
        assertEquals(10, all.size());
        assertEquals("f5", all.get(0).get("id"));
        assertEquals(5, caudals.stats().get("dropped"));
    }

    @Test
    void largeBatchesAreSplitAndCompressed() {
        Caudals caudals = start();
        fail("/v1/ingest", 413, 1);
        for (int i = 0; i < 40; i++) caudals.feedback(TRACE, Feedback.of(1).id("f" + i).comment(String.join("", Collections.nCopies(2000, "x"))));
        assertEquals(40, events(caudals).size());
        List<Map<String, Object>> all = requests();
        assertEquals(3, all.size());
        assertEquals(true, all.get(0).get("gzipped"));
        Map<String, Object> headers = (Map<String, Object>) all.get(0).get("headers");
        assertEquals("Bearer " + KEY, headers.get("authorization"));
        assertTrue(headers.get("user-agent").toString().startsWith("caudals-java/0."), headers.toString());
    }

    @Test
    void eventsLeaveByThemselves() throws InterruptedException {
        Caudals caudals = start(bare().apiKey(KEY).agent("patient-agent").flushEvery(Duration.ofMillis(20)));
        for (int round = 1; round <= 2; round++) {
            caudals.feedback(TRACE, Feedback.of(1));
            for (int i = 0; i < 200 && caudals.stats().get("sent") < round; i++) Thread.sleep(10);
            assertEquals(round, caudals.stats().get("sent"));
        }
    }

    @Test
    void theApi() {
        Api api = new Api(KEY, mock);
        fail("/v1/agents/patient-agent", 502, 1);
        assertEquals("patient-agent", api.get("/agents/patient-agent").get("slug"));
        // The mock gives three at most in a page.
        Object dataset = api.list("/datasets").findFirst().orElseThrow().get("id");
        assertTrue(api.list("/datasets/" + dataset + "/cases?version=latest").collect(Collectors.toList()).size() > 3);
        assertEquals("triage", api.post("/agents", Map.of("name", "Triage")).get("slug"));
        List<Map<String, Object>> all = requests();
        assertNotNull(((Map<String, Object>) all.get(all.size() - 1).get("headers")).get("idempotency-key"));
        ApiException missing = assertThrows(ApiException.class, () -> api.get("/agents/nobody"));
        assertEquals("404 not_found", missing.status() + " " + missing.code());
        assertNotNull(missing.requestId());
        assertEquals(401, assertThrows(ApiException.class, () -> new Api(null, mock).get("/me")).status());
        assertEquals(0, assertThrows(ApiException.class, () -> new Api(KEY, "http://127.0.0.1:9").get("/me")).status());
    }

    @Test
    void anArgumentWinsOverTheEnvironmentAndThatOverTheFile(@TempDir Path folder) throws IOException {
        Path file = Files.writeString(folder.resolve("config.json"), "{\"api_key\":\"from-file\",\"base_url\":\"https://file.example\"}");
        Settings settings = new Settings(Map.of("CAUDALS_CONFIG", file.toString()));
        assertEquals("from-file https://file.example", settings.key(null) + " " + settings.base(null));
        settings = new Settings(Map.of("CAUDALS_CONFIG", file.toString(), "CAUDALS_API_KEY", "from-env", "CAUDALS_BASE_URL", "https://env.example/", "CAUDALS_ENABLED", "No"));
        assertEquals("from-env https://env.example", settings.key(null) + " " + settings.base(null));
        assertEquals("argument", settings.key("argument"));
        assertTrue(settings.off());
    }

    @Test
    void jsonComesBackTheSame() {
        String text = "{\"a\":[1,-2.5,true,null,\"\\\"\\\\\\n\\u0001ñ😀\"],\"b\":{},\"c\":[]}";
        assertEquals(text, Json.write(Json.read(text.getBytes(StandardCharsets.UTF_8))));
        assertEquals("\"\\ud800\"", Json.write("\ud800"));
        for (String wrong : List.of("", "{", "[1,]", "{\"a\"}", "nul", "\"a", "1 2")) assertThrows(IllegalArgumentException.class, () -> Json.read(wrong.getBytes(StandardCharsets.UTF_8)), wrong);
    }
}
