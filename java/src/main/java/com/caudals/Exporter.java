package com.caudals;

import java.io.IOException;
import java.lang.System.Logger.Level;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;

/** Queues events and sends them every second, or as soon as there are a hundred. */
final class Exporter {
    private static final int MOST_EVENTS = 1000;
    private static final int MOST_BYTES = 4_500_000; // the API takes 5 MB
    private static final int SOON = 100;

    private final Api api;
    private final System.Logger log;
    private final long everyMillis;
    private final int limit;
    private final ReentrantLock lock = new ReentrantLock();
    private final Condition changed = lock.newCondition();
    private final Deque<String> queue = new ArrayDeque<>();
    private Thread thread;
    private int sending;
    private int flushing;
    private boolean stopped;
    private boolean refused;
    private long sent;
    private long dropped;
    private long failed;
    private long rejected;

    Exporter(Api api, System.Logger log, long everyMillis, int limit) {
        this.api = api;
        this.log = log;
        this.everyMillis = everyMillis;
        this.limit = limit;
    }

    void add(Map<String, Object> event) {
        String text = Json.write(event);
        lock.lock();
        try {
            if (stopped) return;
            if (text.length() > MOST_BYTES) {
                failed++;
                log.log(Level.WARNING, "caudals: dropped an event larger than 4.5 MB");
                return;
            }
            if (queue.size() >= limit) {
                queue.remove();
                if (++dropped % 1000 == 1) log.log(Level.WARNING, "caudals: the queue is full, so the oldest events are dropped: {0} so far", dropped);
            }
            queue.add(text);
            if (thread == null) {
                thread = new Thread(this::run, "caudals");
                thread.setDaemon(true);
                thread.start();
            }
            if (queue.size() == 1 || queue.size() >= SOON) changed.signalAll();
        } finally {
            lock.unlock();
        }
    }

    private void run() {
        while (true) {
            List<String> batch;
            lock.lock();
            try {
                while (queue.isEmpty() && !stopped) changed.await();
                long left = TimeUnit.MILLISECONDS.toNanos(everyMillis);
                while (!stopped && flushing == 0 && queue.size() < SOON && left > 0) left = changed.awaitNanos(left);
                if (queue.isEmpty()) return;
                batch = take();
                sending = batch.size();
            } catch (InterruptedException stop) {
                return;
            } finally {
                lock.unlock();
            }
            try {
                post(batch);
            } catch (RuntimeException unexpected) {
                log.log(Level.WARNING, "caudals: could not send events", unexpected);
            } catch (InterruptedException stop) {
                return;
            } finally {
                lock.lock();
                sending = 0;
                changed.signalAll();
                lock.unlock();
            }
        }
    }

    private List<String> take() {
        List<String> batch = new ArrayList<>();
        for (long size = 0; !queue.isEmpty() && batch.size() < MOST_EVENTS; ) {
            size += queue.peek().getBytes(StandardCharsets.UTF_8).length + 1L;
            if (size > MOST_BYTES && !batch.isEmpty()) break;
            batch.add(queue.remove());
        }
        return batch;
    }

    private void post(List<String> batch) throws InterruptedException {
        String body = "{\"sdk\":{\"name\":\"caudals-java\",\"version\":\"" + Api.VERSION + "\"},\"events\":[" + String.join(",", batch) + "]}";
        try {
            HttpResponse<byte[]> answer = api.send("POST", "/ingest", body.getBytes(StandardCharsets.UTF_8), null);
            int status = answer.statusCode();
            if (status < 300) {
                Object bad = ((Map<?, ?>) Json.read(answer.body())).get("rejected");
                int refusals = bad instanceof Collection ? ((Collection<?>) bad).size() : 0;
                if (refusals > 0) log.log(Level.WARNING, "caudals: {0} events were rejected, the first: {1}", refusals, ((Collection<?>) bad).iterator().next());
                count(batch.size(), 0, refusals);
                return;
            }
            if (status == 413 && batch.size() > 1) {
                post(batch.subList(0, batch.size() / 2));
                post(batch.subList(batch.size() / 2, batch.size()));
                return;
            }
            boolean key = status == 401 || status == 403;
            if (!key || !refused) log.log(Level.WARNING, "caudals: " + (key ? "the API key was refused, so events are dropped until it is right: " : "could not send events: ") + Api.problem(answer).getMessage());
            refused |= key;
        } catch (IOException none) {
            log.log(Level.WARNING, "caudals: could not reach " + api.base + ", dropped " + batch.size() + " events", none);
        }
        count(0, batch.size(), 0);
    }

    private void count(int good, int bad, int refusals) {
        lock.lock();
        sent += good;
        failed += bad;
        rejected += refusals;
        lock.unlock();
    }

    boolean flush(long millis) {
        long left = TimeUnit.MILLISECONDS.toNanos(millis);
        lock.lock();
        flushing++;
        try {
            changed.signalAll();
            while (!queue.isEmpty() || sending > 0) {
                if (left <= 0) return false;
                left = changed.awaitNanos(left);
            }
            return true;
        } catch (InterruptedException stop) {
            Thread.currentThread().interrupt();
            return false;
        } finally {
            flushing--;
            lock.unlock();
        }
    }

    void stop(long millis) {
        flush(millis);
        lock.lock();
        stopped = true;
        queue.clear();
        changed.signalAll();
        lock.unlock();
    }

    Map<String, Long> stats() {
        lock.lock();
        try {
            return Map.of("queued", (long) queue.size(), "sent", sent, "dropped", dropped, "failed", failed, "rejected", rejected);
        } finally {
            lock.unlock();
        }
    }
}
