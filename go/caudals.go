// Package caudals sends the traces of an AI agent to Caudals and calls its API.
//
//	c := caudals.New(caudals.Options{Agent: "patient-agent"})
//	defer c.Shutdown(context.Background())
//
//	ctx, turn := c.Trace(ctx, "answer")
//	defer turn.End()
//	turn.SetInput(question)
//
// It has no dependencies, and tracing never stops your program: what goes wrong goes to the logger.
package caudals

import (
	"context"
	"encoding/json"
	"log/slog"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Version of this package.
const Version = "0.1.0"

const defaultBaseURL = "https://api.caudals.com"

// Options of [New]. An empty field is read from the environment (CAUDALS_API_KEY, CAUDALS_BASE_URL, CAUDALS_AGENT,
// CAUDALS_ENVIRONMENT, CAUDALS_RELEASE, CAUDALS_ENABLED), and the key and the address then from the file that
// `caudals login` writes.
type Options struct {
	APIKey  string
	BaseURL string
	// Agent is the slug of the agent the traces belong to. Without one, nothing is sent.
	Agent string
	// Environment is production, staging or development.
	Environment string
	// Release is your own version label, such as a git sha.
	Release string
	// Disabled turns sending off.
	Disabled bool
	// SampleRate is the share of the traces to send, from 0 to 1. Nil sends them all.
	SampleRate *float64
	// Mask sees every text of the inputs, outputs, comments, attributes and metadata before it is queued.
	Mask func(string) string
	// FlushInterval is how often the events are sent. One second by default.
	FlushInterval time.Duration
	// MaxQueue is how many events wait in memory. When it is full, the oldest are dropped. 10,000 by default.
	MaxQueue int
	// Logger gets what goes wrong. The default logger of slog, by default.
	Logger *slog.Logger
}

// Client sends traces. Make one when the program starts and share it. A nil Client does nothing.
type Client struct {
	agent, environment, release string
	sample                      float64
	mask                        func(string) string
	log                         *slog.Logger
	out                         *exporter
	api                         *API
	noAgent, badMask            *sync.Once
}

// New starts a client. It never fails: without a key it warns and sends nothing.
func New(o Options) *Client {
	file := configFile()
	c := &Client{
		agent:       first(o.Agent, os.Getenv("CAUDALS_AGENT")),
		environment: first(o.Environment, os.Getenv("CAUDALS_ENVIRONMENT"), "production"),
		release:     first(o.Release, os.Getenv("CAUDALS_RELEASE")),
		sample:      1,
		mask:        o.Mask,
		log:         o.Logger,
		api:         newAPI(o.APIKey, o.BaseURL, file),
		noAgent:     &sync.Once{},
		badMask:     &sync.Once{},
	}
	if c.log == nil {
		c.log = slog.Default()
	}
	if o.SampleRate != nil {
		c.sample = min(1, max(0, *o.SampleRate))
	}
	switch {
	case o.Disabled || off(os.Getenv("CAUDALS_ENABLED")):
	case c.api.key == "":
		c.log.Warn("caudals: no API key. Set CAUDALS_API_KEY or run `caudals login`. Nothing will be sent.")
	default:
		c.out = newExporter(c.api, c.log, o.FlushInterval, o.MaxQueue)
	}
	return c
}

// ForAgent is the same client for another of your agents.
func (c *Client) ForAgent(agent string) *Client {
	if c == nil {
		return nil
	}
	other := *c
	other.agent = agent
	return &other
}

// API calls the rest of Caudals with the same key.
func (c *Client) API() *API {
	if c == nil {
		return newAPI("", "", nil)
	}
	return c.api
}

// Flush sends what is queued, and says whether nothing is left when ctx ends.
func (c *Client) Flush(ctx context.Context) bool {
	return c == nil || c.out == nil || c.out.flush(ctx)
}

// Shutdown sends what is queued and stops. Call it before the program ends: what is still queued then is lost.
func (c *Client) Shutdown(ctx context.Context) {
	if c != nil && c.out != nil {
		c.out.stop(ctx)
	}
}

// Stats counts the events of a client.
type Stats struct{ Queued, Sent, Dropped, Failed, Rejected int }

// Stats says what became of the events.
func (c *Client) Stats() Stats {
	if c == nil || c.out == nil {
		return Stats{}
	}
	return c.out.stats()
}

// Feedback is what somebody thinks of an answer.
type Feedback struct {
	// ID updates the feedback that has it. Made for you when empty.
	ID string
	// Score is 1 for a thumbs up and 0 for a thumbs down.
	Score *float64
	// Value is a label, when the feedback has categories.
	Value, Comment, Correction string
	// Name is what is rated. "rating" by default.
	Name string
	// UserID is who gave it, and SpanID the step it is about.
	UserID, SpanID string
	// Source is end_user, member or code.
	Source string
}

// Feedback records what somebody thinks of the answer of a trace, and gives its id.
func (c *Client) Feedback(traceID string, f Feedback) string {
	if c == nil || traceID == "" {
		return ""
	}
	if f.ID == "" {
		f.ID = newUUID()
	}
	event := map[string]any{"type": "feedback", "id": f.ID, "trace_id": traceID}
	if f.Score != nil {
		event["score"] = *f.Score
	}
	for key, value := range map[string]string{
		"value": f.Value, "name": f.Name, "user_id": f.UserID, "span_id": f.SpanID, "source": f.Source,
		"comment": c.text(f.Comment), "correction": c.text(f.Correction),
	} {
		if value != "" {
			event[key] = value
		}
	}
	c.emit(event)
	return f.ID
}

func (c *Client) emit(event map[string]any) {
	if c.out != nil {
		c.out.add(event)
	}
}

func (c *Client) recording() bool {
	if c.out == nil || (c.sample < 1 && rand.Float64() >= c.sample) {
		return false
	}
	if c.agent == "" {
		c.noAgent.Do(func() {
			c.log.Warn("caudals: no agent is set, so traces are not sent. Set Options.Agent or CAUDALS_AGENT.")
		})
		return false
	}
	return true
}

func first(values ...string) string {
	for _, value := range values {
		if value = strings.TrimSpace(value); value != "" {
			return value
		}
	}
	return ""
}

func off(value string) bool {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "false", "0", "no", "off":
		return true
	}
	return false
}

// configFile is what `caudals login` wrote, or nothing.
func configFile() map[string]string {
	path := os.Getenv("CAUDALS_CONFIG")
	if path == "" {
		base, home := os.Getenv("XDG_CONFIG_HOME"), ""
		if base == "" {
			home, _ = os.UserHomeDir()
			base = filepath.Join(home, ".config")
		}
		path = filepath.Join(base, "caudals", "config.json")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var all map[string]any
	_ = json.Unmarshal(raw, &all)
	file := map[string]string{}
	for key, value := range all {
		if text, ok := value.(string); ok {
			file[key] = text
		}
	}
	return file
}
