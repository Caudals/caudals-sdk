package caudals

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"time"
)

// Kind of a step.
type Kind string

// The kinds of a step.
const (
	LLM       Kind = "llm"
	ToolCall  Kind = "tool"
	Retrieval Kind = "retrieval"
	Agent     Kind = "agent"
	Handoff   Kind = "handoff"
	Guardrail Kind = "guardrail"
	Embedding Kind = "embedding"
	Rerank    Kind = "rerank"
	Chain     Kind = "chain"
	Function  Kind = "function"
	Event     Kind = "event"
)

// Span is one step, or the whole turn when it comes from the outermost [Client.Trace]. Its methods can be chained
// and called from any goroutine, and on a nil Span they do nothing.
type Span struct {
	client    *Client
	turn      *Span // the whole turn. Itself, when this is it
	recording bool
	mirrored  bool // opened with no turn around it, so the turn says the same as it does

	mu    sync.Mutex
	ended bool
	event map[string]any
}

type contextKey struct{}

// Current is the innermost step of ctx, or nil.
func Current(ctx context.Context) *Span {
	span, _ := ctx.Value(contextKey{}).(*Span)
	return span
}

// Trace opens a turn: what your agent does to answer once. Inside another one, it is a step of it.
// End it, and pass the context to what runs inside.
func (c *Client) Trace(ctx context.Context, name string) (context.Context, *Span) {
	if c == nil {
		return ctx, nil
	}
	if Current(ctx) != nil {
		return c.Span(ctx, Function, name)
	}
	turn := c.newTurn(name)
	return context.WithValue(ctx, contextKey{}, turn), turn
}

// Span opens a step: a call to a model, a tool, a search. With no turn around it, it makes one that mirrors it.
func (c *Client) Span(ctx context.Context, kind Kind, name string) (context.Context, *Span) {
	if c == nil {
		return ctx, nil
	}
	parent := Current(ctx)
	mirrored := parent == nil
	if mirrored {
		parent = c.newTurn(name)
	}
	if name == "" {
		name = string(kind)
	}
	span := &Span{client: parent.client, turn: parent.turn, recording: parent.recording, mirrored: mirrored, event: map[string]any{
		"type": "span", "id": newID(8), "trace_id": parent.TraceID(), "kind": string(kind), "name": name,
		"started_at": timestamp(), "status": "ok",
	}}
	if parent != parent.turn {
		span.event["parent_id"] = parent.ID()
	}
	return context.WithValue(ctx, contextKey{}, span), span
}

func (c *Client) newTurn(name string) *Span {
	turn := &Span{client: c, recording: c.recording(), event: map[string]any{
		"type": "trace", "id": newID(16), "agent": c.agent, "environment": c.environment, "name": name,
		"started_at": timestamp(), "status": "ok",
	}}
	if c.release != "" {
		turn.event["release"] = c.release
	}
	turn.turn = turn
	return turn
}

// ID of the step.
func (s *Span) ID() string {
	if s == nil {
		return ""
	}
	return s.event["id"].(string)
}

// TraceID is the id of the whole turn. Keep it next to the answer to record feedback later.
func (s *Span) TraceID() string {
	if s == nil {
		return ""
	}
	return s.turn.ID()
}

func (s *Span) change(change func(event map[string]any)) *Span {
	if s != nil && s.recording {
		s.mu.Lock()
		defer s.mu.Unlock()
		if !s.ended {
			change(s.event)
		}
	}
	return s
}

func (s *Span) set(key string, value any) *Span {
	if s == nil || !s.recording {
		return s
	}
	value = s.client.clean(value)
	return s.change(func(event map[string]any) { event[key] = value })
}

// SetInput records what went in. Any value that becomes JSON.
func (s *Span) SetInput(value any) *Span { return s.set("input", value) }

// SetOutput records what came out.
func (s *Span) SetOutput(value any) *Span { return s.set("output", value) }

// SetModel records the model of a call, with parameters such as the temperature. Parameters may be nil.
func (s *Span) SetModel(provider, name string, parameters map[string]any) *Span {
	return s.set("model", without(map[string]any{"provider": provider, "name": name, "parameters": parameters}))
}

// Usage of a call to a model. Without a cost, Caudals works it out from its prices.
type Usage struct {
	InputTokens       int     `json:"input_tokens,omitempty"`
	OutputTokens      int     `json:"output_tokens,omitempty"`
	CachedInputTokens int     `json:"cached_input_tokens,omitempty"`
	ReasoningTokens   int     `json:"reasoning_tokens,omitempty"`
	CostUSD           float64 `json:"cost_usd,omitempty"`
}

// SetUsage records the tokens of a call to a model.
func (s *Span) SetUsage(usage Usage) *Span { return s.set("usage", usage) }

// Tool is one call to a tool.
type Tool struct {
	Name      string `json:"name,omitempty"`
	CallID    string `json:"call_id,omitempty"`
	Arguments any    `json:"arguments,omitempty"`
	Result    any    `json:"result,omitempty"`
}

// SetTool records a call to a tool.
func (s *Span) SetTool(tool Tool) *Span { return s.set("tool", tool) }

// Document is something a search found.
type Document struct {
	ID       string         `json:"id,omitempty"`
	Content  string         `json:"content,omitempty"`
	Score    float64        `json:"score,omitempty"`
	Source   string         `json:"source,omitempty"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// SetRetrieval records a search and the documents it found.
func (s *Span) SetRetrieval(query any, documents ...Document) *Span {
	return s.set("retrieval", without(map[string]any{"query": query, "documents": documents}))
}

// SetAgent records which of your agents does this step.
func (s *Span) SetAgent(name string) *Span { return s.join("agent", "name", name) }

// SetHandoff records that this agent hands the conversation to another.
func (s *Span) SetHandoff(to string) *Span { return s.join("agent", "handoff_to", to) }

// SetAttribute records anything else about the step.
func (s *Span) SetAttribute(key string, value any) *Span { return s.join("attributes", key, value) }

// SetSession puts the turn in a conversation.
func (s *Span) SetSession(id string) *Span { return s.onTurn("session_id", id) }

// SetUser says who the turn is for.
func (s *Span) SetUser(id string) *Span { return s.onTurn("user_id", id) }

// SetMetadata records something about the whole turn.
func (s *Span) SetMetadata(key string, value any) *Span {
	if s != nil {
		s.turn.join("metadata", key, value)
	}
	return s
}

// AddTags adds tags to the whole turn.
func (s *Span) AddTags(tags ...string) *Span {
	if s != nil {
		s.turn.change(func(event map[string]any) {
			now, _ := event["tags"].([]string)
			event["tags"] = append(now, tags...)
		})
	}
	return s
}

func (s *Span) onTurn(key, value string) *Span {
	if s != nil && value != "" {
		s.turn.change(func(event map[string]any) { event[key] = value })
	}
	return s
}

func (s *Span) join(field, key string, value any) *Span {
	if s == nil || !s.recording {
		return s
	}
	value = s.client.clean(value)
	return s.change(func(event map[string]any) {
		now, _ := event[field].(map[string]any)
		if now == nil {
			now = map[string]any{}
			event[field] = now
		}
		now[key] = value
	})
}

// SetError records that the step failed. A nil error changes nothing.
func (s *Span) SetError(err error) *Span {
	if err == nil || s == nil {
		return s
	}
	inner := err
	for next := errors.Unwrap(inner); next != nil; next = errors.Unwrap(inner) {
		inner = next
	}
	kind := reflect.TypeOf(inner)
	for kind.Kind() == reflect.Pointer {
		kind = kind.Elem()
	}
	name := kind.String()
	if name == "errors.errorString" {
		name = "error"
	}
	return s.Fail(name, err.Error())
}

// Fail records that the step failed, with a type of your own.
func (s *Span) Fail(kind, message string) *Span {
	if s == nil || !s.recording {
		return s
	}
	message = s.client.text(message)
	return s.change(func(event map[string]any) {
		event["status"], event["error"] = "error", map[string]any{"type": kind, "message": message}
	})
}

// End closes the step and queues it. A panic that passes through a deferred End is recorded and goes on.
func (s *Span) End() {
	if s == nil {
		return
	}
	if panicked := recover(); panicked != nil {
		defer panic(panicked)
		s.Fail("panic", fmt.Sprint(panicked))
	}
	s.end()
}

// EndWith closes the step with the error of the function, if there is one:
//
//	func answer(ctx context.Context, question string) (reply string, err error) {
//		ctx, turn := c.Trace(ctx, "answer")
//		defer turn.EndWith(&err)
func (s *Span) EndWith(err *error) {
	if s == nil {
		return
	}
	if panicked := recover(); panicked != nil {
		defer panic(panicked)
		s.Fail("panic", fmt.Sprint(panicked))
	} else if err != nil {
		s.SetError(*err)
	}
	s.end()
}

func (s *Span) end() {
	s.mu.Lock()
	if s.ended {
		s.mu.Unlock()
		return
	}
	s.ended = true
	s.event["ended_at"] = timestamp()
	event := s.event // nothing changes it from now on
	s.mu.Unlock()
	if s.recording {
		s.client.emit(event)
	}
	if s.mirrored {
		s.turn.change(func(turn map[string]any) {
			for _, key := range []string{"input", "output", "error", "status"} {
				if value, ok := event[key]; ok && (turn[key] == nil || key == "status") {
					turn[key] = value
				}
			}
			turn["started_at"] = event["started_at"]
		})
		s.turn.end()
	}
}

func without(fields map[string]any) map[string]any {
	for key, value := range fields {
		if v := reflect.ValueOf(value); !v.IsValid() || v.IsZero() {
			delete(fields, key)
		}
	}
	return fields
}

func timestamp() string { return time.Now().UTC().Format("2006-01-02T15:04:05.000Z") }

func newID(size int) string {
	raw := make([]byte, size)
	_, _ = rand.Read(raw)
	return hex.EncodeToString(raw)
}

func newUUID() string {
	raw := make([]byte, 16)
	_, _ = rand.Read(raw)
	raw[6], raw[8] = raw[6]&0x0f|0x40, raw[8]&0x3f|0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", raw[:4], raw[4:6], raw[6:8], raw[8:10], raw[10:])
}
