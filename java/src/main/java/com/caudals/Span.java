package com.caudals;

import java.time.Instant;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.Consumer;

/**
 * One step, or the whole turn when it comes from the outermost {@link Caudals#trace(String)}. Open it in a
 * {@code try (...)}, and it ends by itself. None of its methods throws.
 */
public final class Span implements AutoCloseable {
    static final ThreadLocal<Span> CURRENT = new ThreadLocal<>();

    private final Caudals client;
    private final Span turn; // the whole turn. Itself, when this is it
    private final boolean mirrored; // opened with no turn around it, so the turn says the same as it does
    private final boolean recording;
    private final Span before; // what was current when it was opened
    private final Map<String, Object> event = new LinkedHashMap<>();
    private boolean ended;

    private Span(Caudals client, Span turn, boolean mirrored, boolean recording, Span before) {
        this.client = client;
        this.turn = turn == null ? this : turn;
        this.mirrored = mirrored;
        this.recording = recording;
        this.before = before;
    }

    static Span turn(Caudals client, String name) {
        Span turn = new Span(client, null, false, client.recording(), null);
        turn.start("trace", id(32), name);
        turn.event.put("agent", client.agent);
        turn.event.put("environment", client.environment);
        if (client.release != null) turn.event.put("release", client.release);
        return turn;
    }

    static Span step(Caudals client, Kind kind, String name) {
        Span around = CURRENT.get();
        Span turn = around == null ? turn(client, name) : around.turn;
        Span span = new Span(turn.client, turn, around == null, turn.recording, around);
        span.start("span", id(16), name == null || name.isEmpty() ? kind.toString() : name);
        span.event.put("trace_id", turn.id());
        span.event.put("kind", kind.toString());
        if (around != null && around != turn) span.event.put("parent_id", around.id());
        return span;
    }

    private void start(String type, String id, String name) {
        event.put("type", type);
        event.put("id", id);
        event.put("name", name);
        event.put("started_at", now());
        event.put("status", "ok");
    }

    /** The innermost step that is open in this thread, or null. */
    public static Span current() {
        return CURRENT.get();
    }

    /** The id of the step. */
    public String id() {
        return (String) event.get("id");
    }

    /** The id of the whole turn. Keep it next to the answer to record feedback later. */
    public String traceId() {
        return turn.id();
    }

    /** Records what went in: a text, a number, or maps and lists of them. */
    public Span setInput(Object value) {
        return set("input", value);
    }

    /** Records what came out. */
    public Span setOutput(Object value) {
        return set("output", value);
    }

    /** Records the model of a call. */
    public Span setModel(String provider, String name) {
        return setModel(provider, name, null);
    }

    /** Records the model of a call, with parameters such as the temperature. */
    public Span setModel(String provider, String name, Map<String, ?> parameters) {
        return join("model", "provider", provider).join("model", "name", name).join("model", "parameters", parameters);
    }

    /** Records the tokens of a call to a model. */
    public Span setUsage(long input, long output) {
        return setUsage(Usage.of(input, output));
    }

    /** Records the tokens of a call to a model. */
    public Span setUsage(Usage usage) {
        return set("usage", usage.fields);
    }

    /** Records a call to a tool. */
    public Span setTool(String name, Object arguments) {
        return join("tool", "name", name).join("tool", "arguments", arguments);
    }

    /** Records the id that the model gave to the call to the tool. */
    public Span setToolCallId(String id) {
        return join("tool", "call_id", id);
    }

    /** Records what the tool answered. */
    public Span setToolResult(Object result) {
        return join("tool", "result", result);
    }

    /** Records a search and the documents it found. */
    public Span setRetrieval(Object query, List<Document> documents) {
        List<Object> found = new ArrayList<>();
        for (Document document : documents) found.add(document.fields);
        return join("retrieval", "query", query).join("retrieval", "documents", found);
    }

    /** Records which of your agents does this step. */
    public Span setAgent(String name) {
        return join("agent", "name", name);
    }

    /** Records that this agent hands the conversation to another. */
    public Span setHandoff(String to) {
        return join("agent", "handoff_to", to);
    }

    /** Records anything else about the step. */
    public Span setAttribute(String key, Object value) {
        return join("attributes", key, value);
    }

    /** Records that the step failed. */
    public Span setError(Throwable error) {
        return error == null ? this : setError(error.getClass().getSimpleName(), error.getMessage() == null ? error.toString() : error.getMessage());
    }

    /** Records that the step failed, with a type of your own. */
    public Span setError(String type, String message) {
        if (recording) {
            String text = client.text(message);
            change(event -> {
                event.put("status", "error");
                event.put("error", Map.of("type", type, "message", text));
            });
        }
        return this;
    }

    /** Puts the turn in a conversation. */
    public Span setSession(String id) {
        if (id != null) turn.change(event -> event.put("session_id", id));
        return this;
    }

    /** Says who the turn is for. */
    public Span setUser(String id) {
        if (id != null) turn.change(event -> event.put("user_id", id));
        return this;
    }

    /** Records something about the whole turn. */
    public Span setMetadata(String key, Object value) {
        turn.join("metadata", key, value);
        return this;
    }

    /** Adds tags to the whole turn. */
    public Span addTags(String... tags) {
        turn.change(event -> {
            List<Object> all = new ArrayList<>((List<?>) event.getOrDefault("tags", List.of()));
            all.addAll(List.of(tags));
            event.put("tags", all);
        });
        return this;
    }

    private Span set(String field, Object value) {
        if (recording && value != null) {
            Object clean = client.clean(value);
            change(event -> event.put(field, clean));
        }
        return this;
    }

    private Span join(String field, String key, Object value) {
        if (recording && value != null) {
            Object clean = client.clean(value);
            change(event -> {
                Map<String, Object> all = new LinkedHashMap<>();
                ((Map<?, ?>) event.getOrDefault(field, Map.of())).forEach((k, v) -> all.put((String) k, v));
                all.put(key, clean);
                event.put(field, all);
            });
        }
        return this;
    }

    private synchronized void change(Consumer<Map<String, Object>> change) {
        if (recording && !ended) change.accept(event);
    }

    /** Ends the step and queues it. The same as leaving its {@code try}. */
    @Override
    public void close() {
        if (CURRENT.get() == this) {
            if (before == null) CURRENT.remove();
            else CURRENT.set(before);
        }
        synchronized (this) {
            if (ended) return;
            ended = true;
            event.put("ended_at", now());
        }
        if (recording) client.emit(event);
        if (mirrored) {
            turn.change(all -> {
                all.put("started_at", event.get("started_at"));
                all.put("status", event.get("status"));
                for (String field : new String[] {"input", "output", "error"}) {
                    if (event.get(field) != null) all.putIfAbsent(field, event.get(field));
                }
            });
            turn.close();
        }
    }

    private static String now() {
        String text = Instant.now().truncatedTo(ChronoUnit.MILLIS).toString();
        return text.length() == 20 ? text.replace("Z", ".000Z") : text;
    }

    private static String id(int length) {
        StringBuilder id = new StringBuilder();
        while (id.length() < length) id.append(String.format("%016x", ThreadLocalRandom.current().nextLong()));
        return id.toString();
    }
}
