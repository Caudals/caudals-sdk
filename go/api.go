package caudals

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/url"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"
)

var (
	retryAfter = []time.Duration{500 * time.Millisecond, time.Second, 2 * time.Second}
	maxWait    = 30 * time.Second
	userAgent  = "caudals-go/" + Version + " (" + runtime.Version() + "; " + runtime.GOOS + ")"
)

// API calls https://docs.caudals.com/api. Paths go without /v1, such as "/agents/patient-agent/topics".
// It tries again on 429, 5xx and network errors, and a write that is tried twice counts once.
type API struct {
	key, base string
	http      *http.Client
}

// NewAPI is a client of the API alone, without tracing. Empty values are read as in [New].
func NewAPI(key, baseURL string) *API { return newAPI(key, baseURL, configFile()) }

func newAPI(key, base string, file map[string]string) *API {
	return &API{
		key:  first(key, os.Getenv("CAUDALS_API_KEY"), file["api_key"]),
		base: strings.TrimRight(first(base, os.Getenv("CAUDALS_BASE_URL"), file["base_url"], defaultBaseURL), "/"),
		http: &http.Client{Timeout: 30 * time.Second},
	}
}

// Error is an answer of the API that is not a success.
type Error struct {
	Status        int
	Code, Message string
	Details       json.RawMessage
	// RequestID finds the call in the logs of Caudals.
	RequestID string
}

func (e *Error) Error() string {
	text := fmt.Sprintf("%d %s: %s", e.Status, e.Code, e.Message)
	if e.RequestID != "" {
		text += " (request " + e.RequestID + ")"
	}
	return text
}

// Do makes a call. body becomes JSON unless it is nil, and the answer is read into out unless it is nil.
func (a *API) Do(ctx context.Context, method, path string, body, out any) error {
	if a.key == "" {
		return &Error{Status: 401, Code: "unauthenticated", Message: "No API key. Set CAUDALS_API_KEY or run `caudals login`."}
	}
	var raw []byte
	if body != nil {
		var err error
		if raw, err = encode(body); err != nil {
			return err
		}
	}
	extra := map[string]string{}
	if method != http.MethodGet {
		extra["Idempotency-Key"] = newUUID()
	}
	res, err := a.send(ctx, method, path, raw, extra)
	if err != nil {
		return err
	}
	if res.status >= 300 {
		return res.problem()
	}
	if out == nil || len(res.body) == 0 {
		return nil
	}
	return json.Unmarshal(res.body, out)
}

// Get reads path into out.
func (a *API) Get(ctx context.Context, path string, out any) error {
	return a.Do(ctx, http.MethodGet, path, nil, out)
}

// Post sends body to path.
func (a *API) Post(ctx context.Context, path string, body, out any) error {
	return a.Do(ctx, http.MethodPost, path, body, out)
}

// Patch changes what is at path.
func (a *API) Patch(ctx context.Context, path string, body, out any) error {
	return a.Do(ctx, http.MethodPatch, path, body, out)
}

// Put replaces what is at path.
func (a *API) Put(ctx context.Context, path string, body, out any) error {
	return a.Do(ctx, http.MethodPut, path, body, out)
}

// Delete deletes what is at path.
func (a *API) Delete(ctx context.Context, path string) error {
	return a.Do(ctx, http.MethodDelete, path, nil, nil)
}

// List goes over everything at path, page after page, and stops at the first error:
//
//	for issue, err := range caudals.List[Issue](ctx, api, "/issues?agent=patient-agent") {
func List[T any](ctx context.Context, a *API, path string) iter.Seq2[T, error] {
	return func(yield func(T, error) bool) {
		var none T
		address, err := url.Parse(path)
		if err != nil {
			yield(none, err)
			return
		}
		query := address.Query()
		if query.Get("limit") == "" {
			query.Set("limit", "200")
		}
		for {
			var page struct {
				Data []T    `json:"data"`
				Next string `json:"next_cursor"`
			}
			address.RawQuery = query.Encode()
			if err := a.Get(ctx, address.String(), &page); err != nil {
				yield(none, err)
				return
			}
			for _, item := range page.Data {
				if !yield(item, nil) {
					return
				}
			}
			if page.Next == "" {
				return
			}
			query.Set("cursor", page.Next)
		}
	}
}

type response struct {
	status int
	header http.Header
	body   []byte
}

func (r *response) problem() *Error {
	var answer struct {
		Error struct {
			Code, Message string
			Details       json.RawMessage
		}
	}
	_ = json.Unmarshal(r.body, &answer)
	return &Error{
		Status: r.status, Code: first(answer.Error.Code, "http_"+strconv.Itoa(r.status)),
		Message: first(answer.Error.Message, http.StatusText(r.status), "The call failed."),
		Details: answer.Error.Details, RequestID: r.header.Get("X-Request-Id"),
	}
}

func (a *API) send(ctx context.Context, method, path string, body []byte, extra map[string]string) (*response, error) {
	compressed := len(body) > 16*1024
	if compressed {
		var buffer bytes.Buffer
		writer, _ := gzip.NewWriterLevel(&buffer, gzip.BestSpeed)
		_, _ = writer.Write(body)
		_ = writer.Close()
		body = buffer.Bytes()
	}
	for attempt := 0; ; attempt++ {
		req, err := http.NewRequestWithContext(ctx, method, a.base+"/v1"+path, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", "Bearer "+a.key)
		req.Header.Set("Accept", "application/json")
		req.Header.Set("User-Agent", userAgent)
		if len(body) > 0 {
			req.Header.Set("Content-Type", "application/json")
		}
		if compressed {
			req.Header.Set("Content-Encoding", "gzip")
		}
		for key, value := range extra {
			req.Header.Set(key, value)
		}
		var wait time.Duration
		answer, err := a.http.Do(req)
		if err == nil {
			res := &response{status: answer.StatusCode, header: answer.Header}
			res.body, err = io.ReadAll(answer.Body)
			answer.Body.Close()
			if err == nil && (res.status != 429 && res.status < 500 || attempt >= len(retryAfter)) {
				return res, nil
			}
			if seconds, bad := strconv.ParseFloat(res.header.Get("Retry-After"), 64); bad == nil {
				wait = min(time.Duration(seconds*float64(time.Second)), maxWait)
			}
		}
		if err != nil && attempt >= len(retryAfter) {
			return nil, err
		}
		select {
		case <-time.After(max(wait, retryAfter[attempt])):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}
