package com.caudals;

import java.lang.System.Logger.Level;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.Callable;
import java.util.concurrent.Executor;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.UnaryOperator;

/**
 * Sends the traces of an AI agent to Caudals. Make one when the program starts and share it.
 *
 * <pre>{@code
 * Caudals caudals = Caudals.builder().agent("patient-agent").build();
 *
 * try (Span turn = caudals.trace("answer")) {
 *     turn.setInput(question);
 *     ...
 *     turn.setOutput(reply);
 * }
 * }</pre>
 *
 * <p>Tracing never stops your program: what goes wrong goes to the logger {@code caudals}. What is queued is sent
 * when the program ends.
 */
public final class Caudals implements AutoCloseable {
    private static final int LONGEST_TEXT = 256 * 1024;
    private static final String CUT = "…[truncated]";
    private static final String MASK_FAILED = "[masking failed]";

    final String agent;
    final String environment;
    final String release;
    private final double sampleRate;
    private final UnaryOperator<String> mask;
    private final System.Logger log;
    private final Api api;
    private final Exporter exporter;
    private final AtomicBoolean warned;
    private final AtomicBoolean maskWarned;

    private Caudals(Builder made, Settings settings) {
        agent = settings.get(made.agent, "CAUDALS_AGENT", null);
        environment = settings.get(made.environment, "CAUDALS_ENVIRONMENT", "production");
        release = settings.get(made.release, "CAUDALS_RELEASE", null);
        sampleRate = made.sampleRate;
        mask = made.mask;
        log = System.getLogger("caudals");
        api = new Api(settings.key(made.apiKey), settings.base(made.baseUrl));
        warned = new AtomicBoolean();
        maskWarned = new AtomicBoolean();
        boolean on = made.enabled && !settings.off();
        if (on && api.key == null) log.log(Level.WARNING, "caudals: no API key. Set CAUDALS_API_KEY or run `caudals login`. Nothing will be sent.");
        exporter = on && api.key != null ? new Exporter(api, log, made.everyMillis, made.maxQueue) : null;
        if (exporter != null) Runtime.getRuntime().addShutdownHook(new Thread(() -> exporter.stop(5000), "caudals-end"));
    }

    private Caudals(Caudals other, String agent) {
        this.agent = agent;
        environment = other.environment;
        release = other.release;
        sampleRate = other.sampleRate;
        mask = other.mask;
        log = other.log;
        api = other.api;
        exporter = other.exporter;
        warned = other.warned;
        maskWarned = other.maskWarned;
    }

    /** Starts a client. What you leave out is read from the environment. */
    public static Builder builder() {
        return new Builder();
    }

    /** The settings of a client. */
    public static final class Builder {
        Map<String, String> variables = System.getenv();
        private String apiKey;
        private String baseUrl;
        private String agent;
        private String environment;
        private String release;
        private double sampleRate = 1;
        private UnaryOperator<String> mask;
        private boolean enabled = true;
        private long everyMillis = 1000;
        private int maxQueue = 10_000;

        private Builder() {}

        /** The API key. By default CAUDALS_API_KEY, then the one of {@code caudals login}. */
        public Builder apiKey(String key) {
            apiKey = key;
            return this;
        }

        /** The address of the API. By default CAUDALS_BASE_URL, then https://api.caudals.com. */
        public Builder baseUrl(String url) {
            baseUrl = url;
            return this;
        }

        /** The slug of the agent the traces belong to. By default CAUDALS_AGENT. Without one, nothing is sent. */
        public Builder agent(String slug) {
            agent = slug;
            return this;
        }

        /** production, staging or development. By default CAUDALS_ENVIRONMENT, then production. */
        public Builder environment(String name) {
            environment = name;
            return this;
        }

        /** Your own version label, such as a git sha. By default CAUDALS_RELEASE. */
        public Builder release(String label) {
            release = label;
            return this;
        }

        /** The share of the traces to send, from 0 to 1. */
        public Builder sampleRate(double share) {
            sampleRate = share;
            return this;
        }

        /** Sees every text of the inputs, outputs, comments, attributes and metadata before it is queued. */
        public Builder mask(UnaryOperator<String> function) {
            mask = function;
            return this;
        }

        /** Turns sending off. CAUDALS_ENABLED=false does the same. */
        public Builder enabled(boolean on) {
            enabled = on;
            return this;
        }

        /** How often the events are sent. One second by default. */
        public Builder flushEvery(java.time.Duration time) {
            everyMillis = Math.max(1, time.toMillis());
            return this;
        }

        /** How many events wait in memory. When it is full, the oldest are dropped. 10,000 by default. */
        public Builder maxQueue(int events) {
            maxQueue = Math.max(1, events);
            return this;
        }

        /** The client. It never fails: without a key it warns and sends nothing. */
        public Caudals build() {
            return new Caudals(this, new Settings(variables));
        }
    }

    /** The same client for another of your agents. */
    public Caudals forAgent(String slug) {
        return new Caudals(this, slug);
    }

    /** Calls the rest of Caudals with the same key. */
    public Api api() {
        return api;
    }

    /** Opens a turn: what your agent does to answer once. Inside another one, it is a step of it. */
    public Span trace(String name) {
        return open(Span.current() == null ? Span.turn(this, name) : Span.step(this, Kind.FUNCTION, name));
    }

    /** Opens a step: a call to a model, a tool, a search. With no turn around it, it makes one that mirrors it. */
    public Span span(Kind kind, String name) {
        return open(Span.step(this, kind, name));
    }

    /** Something to do inside a step. */
    @FunctionalInterface
    public interface Work<T, E extends Exception> {
        /** Does it. */
        T run(Span span) throws E;
    }

    /** Does something as a turn. What it throws is recorded and goes on. */
    public <T, E extends Exception> T trace(String name, Work<T, E> work) throws E {
        return run(trace(name), work);
    }

    /** Does something as a step. What it throws is recorded and goes on. */
    public <T, E extends Exception> T span(Kind kind, String name, Work<T, E> work) throws E {
        return run(span(kind, name), work);
    }

    private static <T, E extends Exception> T run(Span opened, Work<T, E> work) throws E {
        try (Span span = opened) {
            try {
                return work.run(span);
            } catch (Throwable error) {
                span.setError(error);
                throw error;
            }
        }
    }

    private static Span open(Span span) {
        Span.CURRENT.set(span);
        return span;
    }

    /** The same task, inside the step that is open now, for when another thread runs it. */
    public static Runnable wrap(Runnable task) {
        Span here = Span.current();
        return () -> {
            Span there = Span.CURRENT.get();
            Span.CURRENT.set(here);
            try {
                task.run();
            } finally {
                Span.CURRENT.set(there);
            }
        };
    }

    /** The same task, inside the step that is open now, for when another thread runs it. */
    public static <T> Callable<T> wrap(Callable<T> task) {
        Span here = Span.current();
        return () -> {
            Span there = Span.CURRENT.get();
            Span.CURRENT.set(here);
            try {
                return task.call();
            } finally {
                Span.CURRENT.set(there);
            }
        };
    }

    /** The same executor, where each task runs inside the step that was open when it was given. */
    public static Executor wrap(Executor executor) {
        return task -> executor.execute(wrap(task));
    }

    /** Records what somebody thinks of the answer of a trace, and gives its id. */
    public String feedback(String traceId, Feedback feedback) {
        Map<String, Object> event = new LinkedHashMap<>(feedback.fields);
        event.put("type", "feedback");
        event.put("trace_id", traceId);
        event.putIfAbsent("id", UUID.randomUUID().toString());
        event.values().removeIf(value -> value == null);
        for (String field : new String[] {"comment", "correction"}) event.computeIfPresent(field, (key, text) -> text((String) text));
        emit(event);
        return (String) event.get("id");
    }

    /** Sends what is queued, waiting for some time at most. True when nothing is left. */
    public boolean flush(java.time.Duration atMost) {
        return exporter == null || exporter.flush(atMost.toMillis());
    }

    /** What became of the events: queued, sent, dropped, failed and rejected. */
    public Map<String, Long> stats() {
        return exporter == null ? Map.of("queued", 0L, "sent", 0L, "dropped", 0L, "failed", 0L, "rejected", 0L) : exporter.stats();
    }

    /** Sends what is queued, for five seconds at most, and stops. */
    @Override
    public void close() {
        if (exporter != null) exporter.stop(5000);
    }

    boolean recording() {
        if (exporter == null || (sampleRate < 1 && ThreadLocalRandom.current().nextDouble() >= sampleRate)) return false;
        if (agent != null) return true;
        if (!warned.getAndSet(true)) log.log(Level.WARNING, "caudals: no agent is set, so traces are not sent. Set it in the builder or in CAUDALS_AGENT.");
        return false;
    }

    void emit(Map<String, Object> event) {
        if (exporter == null) return;
        try {
            exporter.add(event);
        } catch (RuntimeException unexpected) {
            log.log(Level.WARNING, "caudals: could not queue an event", unexpected);
        }
    }

    /** A copy as JSON, with every text masked and cut to size. */
    Object clean(Object value) {
        try {
            return Json.copy(value, this::text);
        } catch (RuntimeException | StackOverflowError strange) {
            return "[not serializable]";
        }
    }

    String text(String value) {
        if (value == null) return "";
        if (mask != null && !value.isEmpty()) {
            try {
                value = String.valueOf(mask.apply(value));
            } catch (RuntimeException broken) {
                if (!maskWarned.getAndSet(true)) log.log(Level.WARNING, "caudals: the mask failed, so texts are replaced", broken);
                return MASK_FAILED;
            }
        }
        return cut(value);
    }

    private static String cut(String value) {
        if (value.length() * 3L <= LONGEST_TEXT) return value;
        int bytes = 0;
        int fits = 0;
        int most = LONGEST_TEXT - CUT.getBytes(java.nio.charset.StandardCharsets.UTF_8).length;
        for (int i = 0; i < value.length(); ) {
            int point = value.codePointAt(i);
            bytes += point < 0x80 ? 1 : point < 0x800 ? 2 : point < 0x10000 ? 3 : 4;
            i += Character.charCount(point);
            if (bytes <= most) fits = i;
            if (bytes > LONGEST_TEXT) return value.substring(0, fits) + CUT;
        }
        return value;
    }
}
