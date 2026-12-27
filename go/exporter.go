package caudals

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"sync"
	"time"
)

const (
	maxEvents = 1000
	maxBytes  = 4_500_000 // the API takes 5 MB
	flushAt   = 100
)

// exporter queues events and sends them every second, or as soon as there are a hundred.
type exporter struct {
	api      *API
	log      *slog.Logger
	interval time.Duration
	limit    int
	wake     chan struct{}
	quit     chan struct{}
	ctx      context.Context // ends when there is no more time to send
	cancel   context.CancelFunc

	sending sync.Mutex // one request at a time
	mu      sync.Mutex
	queue   [][]byte
	running bool
	stopped bool
	badKey  sync.Once
	count   Stats
}

func newExporter(api *API, log *slog.Logger, interval time.Duration, limit int) *exporter {
	if interval <= 0 {
		interval = time.Second
	}
	if limit <= 0 {
		limit = 10_000
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &exporter{api: api, log: log, interval: interval, limit: limit, wake: make(chan struct{}, 1), quit: make(chan struct{}), ctx: ctx, cancel: cancel}
}

func (e *exporter) add(event map[string]any) {
	raw, err := encode(event)
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.stopped {
		return
	}
	if err != nil || len(raw) > maxBytes {
		e.count.Failed++
		e.log.Warn("caudals: dropped an event that is too large or is not JSON", "type", event["type"])
		return
	}
	if len(e.queue) >= e.limit {
		e.queue = e.queue[1:]
		if e.count.Dropped++; e.count.Dropped%1000 == 1 {
			e.log.Warn("caudals: the queue is full, so the oldest events are dropped", "dropped", e.count.Dropped)
		}
	}
	e.queue = append(e.queue, raw)
	if !e.running {
		e.running = true
		go e.run()
	}
	if len(e.queue) >= flushAt {
		select {
		case e.wake <- struct{}{}:
		default:
		}
	}
}

func (e *exporter) run() {
	ticker := time.NewTicker(e.interval)
	defer ticker.Stop()
	for {
		select {
		case <-e.quit:
			return
		case <-ticker.C:
		case <-e.wake:
		}
		e.drain()
	}
}

// drain sends until the queue is empty. When it returns, nothing is on its way.
func (e *exporter) drain() {
	e.sending.Lock()
	defer e.sending.Unlock()
	for e.ctx.Err() == nil {
		batch := e.take()
		if len(batch) == 0 {
			return
		}
		e.post(batch)
	}
}

func (e *exporter) take() (batch [][]byte) {
	e.mu.Lock()
	defer e.mu.Unlock()
	size := 0
	for len(e.queue) > 0 && len(batch) < maxEvents && (size == 0 || size+len(e.queue[0]) <= maxBytes) {
		size += len(e.queue[0])
		batch = append(batch, e.queue[0])
		e.queue[0], e.queue = nil, e.queue[1:]
	}
	return batch
}

func (e *exporter) post(batch [][]byte) {
	body := []byte(`{"sdk":{"name":"caudals-go","version":"` + Version + `"},"events":[`)
	body = append(append(body, bytes.Join(batch, []byte(","))...), "]}"...)
	res, err := e.api.send(e.ctx, "POST", "/ingest", body, nil)
	switch {
	case err != nil:
		e.log.Warn("caudals: could not send events", "error", err, "dropped", len(batch))
	case res.status < 300:
		var answer struct {
			Rejected []struct{ Code, Message string }
		}
		_ = json.Unmarshal(res.body, &answer)
		if len(answer.Rejected) > 0 {
			e.log.Warn("caudals: events were rejected", "count", len(answer.Rejected), "first", answer.Rejected[0].Message)
		}
		e.tally(len(batch), 0, len(answer.Rejected))
		return
	case res.status == 413 && len(batch) > 1:
		e.post(batch[:len(batch)/2])
		e.post(batch[len(batch)/2:])
		return
	case res.status == 401 || res.status == 403:
		e.badKey.Do(func() {
			e.log.Warn("caudals: the API key was refused. Events are dropped until it is right", "error", res.problem())
		})
	default:
		e.log.Warn("caudals: could not send events", "error", res.problem(), "dropped", len(batch))
	}
	e.tally(0, len(batch), 0)
}

func (e *exporter) tally(sent, failed, rejected int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.count.Sent, e.count.Failed, e.count.Rejected = e.count.Sent+sent, e.count.Failed+failed, e.count.Rejected+rejected
}

func (e *exporter) flush(ctx context.Context) bool {
	done := make(chan struct{})
	go func() {
		e.drain()
		close(done)
	}()
	select {
	case <-done:
		return e.stats().Queued == 0
	case <-ctx.Done():
		return false
	}
}

func (e *exporter) stop(ctx context.Context) {
	e.mu.Lock()
	again := e.stopped
	e.stopped = true
	e.mu.Unlock()
	if again {
		return
	}
	e.flush(ctx)
	e.cancel()
	close(e.quit)
}

func (e *exporter) stats() Stats {
	e.mu.Lock()
	defer e.mu.Unlock()
	now := e.count
	now.Queued = len(e.queue)
	return now
}
