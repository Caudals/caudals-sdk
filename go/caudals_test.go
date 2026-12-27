package caudals

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"testing"
	"time"
)

const key = "caudals_sk_test_made_up"

var (
	mock  string // the address of ../python/tests/mock_api.py
	quiet = slog.New(slog.NewTextHandler(io.Discard, nil))
	ctx   = context.Background()
)

func TestMain(m *testing.M) {
	for _, name := range os.Environ() {
		if name, _, _ := strings.Cut(name, "="); strings.HasPrefix(name, "CAUDALS_") {
			os.Unsetenv(name)
		}
	}
	os.Setenv("CAUDALS_CONFIG", filepath.Join(os.TempDir(), "no-such-caudals.json"))
	retryAfter = []time.Duration{0, 0, 0}
	command := exec.Command(first(os.Getenv("PYTHON"), "python3"), "../python/tests/mock_api.py")
	command.Stderr = os.Stderr
	stdin, _ := command.StdinPipe()
	stdout, _ := command.StdoutPipe()
	if err := command.Start(); err != nil {
		fmt.Println("the mock of the API needs Python 3:", err)
		os.Exit(1)
	}
	line, _ := bufio.NewReader(stdout).ReadString('\n')
	mock = strings.TrimSpace(line)
	code := m.Run()
	stdin.Close()
	_ = command.Wait()
	os.Exit(code)
}

func control(t *testing.T, action string, body, out any) {
	t.Helper()
	raw, _ := json.Marshal(body)
	res, err := http.Post(mock+"/_mock/"+action, "application/json", bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	if out != nil {
		if err := json.NewDecoder(res.Body).Decode(out); err != nil {
			t.Fatal(err)
		}
	}
}

type event = map[string]any

func start(t *testing.T, o Options) *Client {
	t.Helper()
	control(t, "reset", nil, nil)
	o.APIKey, o.BaseURL, o.Logger = first(o.APIKey, key), mock, quiet
	if o.Agent == "" {
		o.Agent = "patient-agent"
	}
	if o.FlushInterval == 0 {
		o.FlushInterval = time.Hour
	}
	c := New(o)
	t.Cleanup(func() { c.Shutdown(ctx) })
	return c
}

func events(t *testing.T, c *Client) (all []event) {
	t.Helper()
	if !c.Flush(ctx) {
		t.Fatal("events were left in the queue")
	}
	control(t, "events", nil, &all)
	return all
}

type request struct {
	Method, Path string
	Query        map[string]string
	Headers      map[string]string
	Body         json.RawMessage
	Gzipped      bool
}

func requests(t *testing.T) (all []request) {
	control(t, "requests", nil, &all)
	return all
}

func fail(t *testing.T, path string, status, times int) {
	control(t, "fail", event{"path": path, "status": status, "times": times}, nil)
}

func equal(t *testing.T, got, want any) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		a, _ := json.MarshalIndent(got, "", " ")
		b, _ := json.MarshalIndent(want, "", " ")
		t.Fatalf("got %s\nwant %s", a, b)
	}
}

func score(value float64) *float64 { return &value }

// The same turn as every other language: testdata/turn.json.
func TestATurnBecomesTheEventsEveryLanguageSends(t *testing.T) {
	c := start(t, Options{Environment: "staging", Release: "2026.12.1", Mask: func(text string) string {
		return strings.ReplaceAll(text, "ana@halvia.example", "[email]")
	}})
	question, reply := "Can I take ibuprofen? I am ana@halvia.example", "It depends on your history. A doctor can tell you today."

	inside, turn := c.Trace(ctx, "answer")
	turn.SetInput(question).SetSession("c_81").SetUser("p_2209").AddTags("web").SetMetadata("plan", "basic")
	_, search := c.Span(inside, Retrieval, "search")
	search.SetRetrieval("ibuprofen", Document{ID: "leaflet-12", Content: "Ibuprofen is not for people with a stomach ulcer.", Score: 0.82, Source: "leaflets"}).End()
	_, chat := c.Span(inside, LLM, "chat")
	chat.SetInput([]event{{"role": "user", "content": question}}).SetModel("openai", "gpt-5-mini", event{"temperature": 0.2})
	chat.SetUsage(Usage{InputTokens: 812, OutputTokens: 164}).SetOutput(reply).End()
	deeper, booking := c.Span(inside, Agent, "booking")
	booking.SetAgent("booking").SetAttribute("attempts", 1)
	_, book := c.Span(deeper, ToolCall, "book")
	book.SetTool(Tool{Name: "book_consultation", CallID: "call_1", Arguments: event{"slot": "10:00", "email": "ana@halvia.example"}})
	book.Fail("SlotTaken", "That slot is taken").End()
	booking.End()
	turn.SetOutput(reply).End()
	c.Feedback(turn.TraceID(), Feedback{Score: score(1), Comment: "Thanks, ana@halvia.example", UserID: "p_2209"})

	raw, err := os.ReadFile("../testdata/turn.json")
	if err != nil {
		t.Fatal(err)
	}
	var want struct{ Events []event }
	_ = json.Unmarshal(raw, &want)
	equal(t, sameShape(t, events(t, c)), want.Events)
}

// Ids become names and times go, so that two runs can be compared.
func sameShape(t *testing.T, all []event) []event {
	names := map[any]any{}
	for _, e := range all {
		names[e["id"]] = map[any]any{"trace": "T", "feedback": "F"}[e["type"]]
		if e["type"] == "span" {
			names[e["id"]] = e["name"]
		}
	}
	when := regexp.MustCompile(`^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$`)
	for _, e := range all {
		for _, field := range []string{"started_at", "ended_at"} {
			if e["type"] != "feedback" && !when.MatchString(e[field].(string)) {
				t.Fatalf("%s is %v", field, e[field])
			}
			delete(e, field)
		}
		for _, field := range []string{"id", "trace_id", "parent_id"} {
			if id, ok := e[field]; ok {
				e[field] = names[id]
			}
		}
	}
	return all
}

func TestAStepWithNoTurnMakesOne(t *testing.T) {
	c := start(t, Options{})
	_, span := c.Span(ctx, LLM, "chat")
	span.SetInput("Hello").SetOutput("Hi").SetSession("c_1").End()
	all := events(t, c)
	equal(t, len(all), 2)
	equal(t, []any{all[1]["type"], all[1]["name"], all[1]["input"], all[1]["output"], all[1]["session_id"]}, []any{"trace", "chat", "Hello", "Hi", "c_1"})
	equal(t, all[0]["trace_id"], all[1]["id"])
}

func TestErrorsAndPanicsAreRecordedAndGoOn(t *testing.T) {
	c := start(t, Options{})
	answer := func() (err error) {
		_, turn := c.Trace(ctx, "answer")
		defer turn.EndWith(&err)
		return fmt.Errorf("booking: %w", &os.PathError{Op: "open", Path: "x", Err: errors.New("gone")})
	}
	if answer() == nil {
		t.Fatal("the error was lost")
	}
	func() {
		defer func() { equal(t, recover(), "boom") }()
		_, turn := c.Trace(ctx, "panics")
		defer turn.End()
		panic("boom")
	}()
	all := events(t, c)
	equal(t, all[0]["error"], event{"type": "error", "message": "booking: open x: gone"})
	equal(t, all[1]["error"], event{"type": "panic", "message": "boom"})
	equal(t, all[1]["status"], "error")
}

func TestTheMaskNeverLetsTheOriginalOut(t *testing.T) {
	c := start(t, Options{Mask: func(text string) string { panic("no") }})
	_, turn := c.Trace(ctx, "answer")
	turn.SetInput(event{"question": "I am Ana"}).End()
	equal(t, events(t, c)[0]["input"], event{"question": "[masking failed]"})
}

func TestStrangeValuesDoNotStopTheProgram(t *testing.T) {
	c := start(t, Options{})
	_, turn := c.Trace(ctx, "answer")
	turn.SetInput(func() {}).SetOutput(strings.Repeat("ñ", maxText)).SetMetadata("cause", errors.New("late")).End()
	turn.SetOutput("too late").End()
	all := events(t, c)
	equal(t, len(all), 1)
	output := all[0]["output"].(string)
	if len(output) > maxText || !strings.HasSuffix(output, "ñ"+cutMark) {
		t.Fatalf("not cut: %d bytes", len(output))
	}
	equal(t, all[0]["metadata"], event{"cause": "late"})
}

func TestNothingIsSentWithoutAKeyAnAgentOrWhenOff(t *testing.T) {
	control(t, "reset", nil, nil)
	t.Setenv("CAUDALS_BASE_URL", mock)
	off := New(Options{APIKey: key, Agent: "patient-agent", Disabled: true, Logger: quiet})
	noKey := New(Options{Agent: "patient-agent", Logger: quiet})
	noAgent := New(Options{APIKey: key, Logger: quiet})
	never := New(Options{APIKey: key, Agent: "patient-agent", SampleRate: score(0), Logger: quiet})
	for _, c := range []*Client{off, noKey, noAgent, never, nil} {
		inside, turn := c.Trace(ctx, "answer")
		_, span := c.Span(inside, LLM, "chat")
		span.SetInput("Hello").SetError(errors.New("no")).End()
		turn.SetOutput("Hi").AddTags("web").End()
		c.Shutdown(ctx)
	}
	equal(t, len(requests(t)), 0)
}

func TestSendingIsTriedAgainAndNeverTwice(t *testing.T) {
	c := start(t, Options{})
	fail(t, "/v1/ingest", 503, 2)
	c.Feedback("4bf92f3577b34da6a3ce929d0e0e4736", Feedback{Score: score(0)})
	equal(t, len(events(t, c)), 1)
	equal(t, len(requests(t)), 3)
	equal(t, c.Stats(), Stats{Sent: 1})
	fail(t, "/v1/ingest", 500, 4)
	c.Feedback("4bf92f3577b34da6a3ce929d0e0e4736", Feedback{Score: score(1)})
	c.Flush(ctx)
	equal(t, c.Stats(), Stats{Sent: 1, Failed: 1})
}

func TestARefusedKeyIsNotTriedAgain(t *testing.T) {
	c := start(t, Options{APIKey: "caudals_sk_live_wrong"})
	c.Feedback("4bf92f3577b34da6a3ce929d0e0e4736", Feedback{Score: score(1)})
	c.Flush(ctx)
	equal(t, len(requests(t)), 1)
	equal(t, c.Stats().Failed, 1)
}

func TestAFullQueueDropsTheOldest(t *testing.T) {
	c := start(t, Options{MaxQueue: 10})
	for i := range 15 {
		c.Feedback("4bf92f3577b34da6a3ce929d0e0e4736", Feedback{ID: fmt.Sprint("f", i)})
	}
	all := events(t, c)
	equal(t, []any{len(all), all[0]["id"], c.Stats().Dropped}, []any{10, "f5", 5})
}

func TestLargeBatchesAreSplitAndCompressed(t *testing.T) {
	c := start(t, Options{})
	fail(t, "/v1/ingest", 413, 1)
	for i := range 40 {
		c.Feedback("4bf92f3577b34da6a3ce929d0e0e4736", Feedback{ID: fmt.Sprint("f", i), Comment: strings.Repeat("x", 2000)})
	}
	equal(t, len(events(t, c)), 40)
	all := requests(t)
	equal(t, len(all), 3)
	equal(t, all[0].Gzipped, true)
	equal(t, all[0].Headers["authorization"], "Bearer "+key)
	if !strings.HasPrefix(all[0].Headers["user-agent"], "caudals-go/"+Version) {
		t.Fatal(all[0].Headers["user-agent"])
	}
}

func TestEventsLeaveByThemselves(t *testing.T) {
	c := start(t, Options{FlushInterval: 20 * time.Millisecond})
	c.Feedback("4bf92f3577b34da6a3ce929d0e0e4736", Feedback{Score: score(1)})
	for range 200 {
		if c.Stats().Sent == 1 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("nothing left")
}

func TestTheAPI(t *testing.T) {
	control(t, "reset", nil, nil)
	api := NewAPI(key, mock)
	fail(t, "/v1/agents/patient-agent", 502, 1)
	var agent struct{ Slug, Name string }
	if err := api.Get(ctx, "/agents/patient-agent", &agent); err != nil || agent.Slug != "patient-agent" {
		t.Fatal(agent, err)
	}
	// The mock gives three at most in a page.
	var found []string
	for item, err := range List[struct{ ID string }](ctx, api, "/datasets/"+dataset(t, api)+"/cases?version=latest") {
		if err != nil {
			t.Fatal(err)
		}
		found = append(found, item.ID)
	}
	if len(found) <= 3 {
		t.Fatal("only the first page came", found)
	}
	if err := api.Post(ctx, "/agents", event{"name": "Triage"}, &agent); err != nil || agent.Slug != "triage" {
		t.Fatal(agent, err)
	}
	all := requests(t)
	if all[len(all)-1].Headers["idempotency-key"] == "" {
		t.Fatal("a write without its key")
	}
	var problem *Error
	if err := api.Get(ctx, "/agents/nobody", nil); !errors.As(err, &problem) || problem.Status != 404 || problem.Code != "not_found" || problem.RequestID == "" {
		t.Fatal(err)
	}
	if err := NewAPI("", mock).Get(ctx, "/me", nil); !errors.As(err, &problem) || problem.Status != 401 {
		t.Fatal(err)
	}
}

func dataset(t *testing.T, api *API) string {
	for item, err := range List[struct{ ID string }](ctx, api, "/datasets") {
		if err != nil {
			t.Fatal(err)
		}
		return item.ID
	}
	t.Fatal("no datasets")
	return ""
}

func TestAnArgumentWinsOverTheEnvironmentAndThatOverTheFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte(`{"api_key":"from-file","base_url":"https://file.example"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CAUDALS_CONFIG", path)
	api := NewAPI("", "")
	equal(t, []string{api.key, api.base}, []string{"from-file", "https://file.example"})
	t.Setenv("CAUDALS_API_KEY", "from-env")
	t.Setenv("CAUDALS_BASE_URL", "https://env.example/")
	api = NewAPI("", "")
	equal(t, []string{api.key, api.base}, []string{"from-env", "https://env.example"})
	equal(t, NewAPI("argument", "").key, "argument")
}
