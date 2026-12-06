package llmjudge

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/sscodeai/proctor/metrics/judge"
)

func TestChatRetriesAndSendsTemperature(t *testing.T) {
	var calls int32
	var gotTemperature bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := atomic.AddInt32(&calls, 1)
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode request: %v", err)
		}
		if req.Temperature == 0 {
			gotTemperature = true
		}
		if n == 1 {
			w.Header().Set("Retry-After", "0")
			http.Error(w, "rate limited", http.StatusTooManyRequests)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"{\"passed\":true,\"score\":1,\"reason\":\"ok\"}"}}]}`))
	}))
	defer srv.Close()

	c, err := New(Options{BaseURL: srv.URL, APIKey: "k", Model: "m", MaxRetries: 2, Temperature: 0})
	if err != nil {
		t.Fatal(err)
	}
	out, err := c.Judge()(context.Background(), "p")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, `"passed":true`) {
		t.Errorf("unexpected response: %q", out)
	}
	if calls != 2 {
		t.Errorf("expected 2 calls (one retry), got %d", calls)
	}
	if !gotTemperature {
		t.Error("temperature=0 must be sent explicitly, not omitted")
	}
}

func TestChatReasoningContentFallback(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"","reasoning_content":"thinking... {\"passed\":true,\"score\":0.8,\"reason\":\"ok\"}"}}]}`))
	}))
	defer srv.Close()

	c, err := New(Options{BaseURL: srv.URL, APIKey: "k", Model: "m"})
	if err != nil {
		t.Fatal(err)
	}
	out, err := c.Judge()(context.Background(), "p")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, `"passed":true`) {
		t.Errorf("expected JSON extracted from reasoning_content, got %q", out)
	}
}

func TestChatRejectsTruncatedResponse(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"length","message":{"content":"{\"passed\":true"}}]}`))
	}))
	defer srv.Close()

	c, err := New(Options{BaseURL: srv.URL, APIKey: "k", Model: "m"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Judge()(context.Background(), "p"); err == nil || !strings.Contains(err.Error(), "truncated") {
		t.Fatalf("expected truncation error, got %v", err)
	}
}

func TestChatJSONMode(t *testing.T) {
	var gotResponseFormat map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			ResponseFormat map[string]any `json:"response_format"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		gotResponseFormat = req.ResponseFormat
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"{\"passed\":true}"}}]}`))
	}))
	defer srv.Close()

	c, err := New(Options{BaseURL: srv.URL, APIKey: "k", Model: "m", JSONMode: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Judge()(context.Background(), "p"); err != nil {
		t.Fatal(err)
	}
	if gotResponseFormat["type"] != "json_object" {
		t.Errorf("response_format: %+v", gotResponseFormat)
	}
}

func TestChatToolCallArguments(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"tool_calls","message":{"content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"verdict","arguments":{"passed":true,"score":1,"reason":"ok"}}}]}}]}`))
	}))
	defer srv.Close()

	c, err := New(Options{BaseURL: srv.URL, APIKey: "k", Model: "m"})
	if err != nil {
		t.Fatal(err)
	}
	out, err := c.Judge()(context.Background(), "p")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, `"passed":true`) {
		t.Errorf("tool-call arguments not returned: %q", out)
	}
}

func TestFromEnvStructuredOptions(t *testing.T) {
	t.Setenv("LLM_BASE_URL", "http://example")
	t.Setenv("LLM_API_KEY", "k")
	t.Setenv("LLM_JSON_MODE", "true")
	t.Setenv("LLM_RESPONSE_FORMAT", `{"type":"json_object"}`)
	t.Setenv("LLM_TOOLS", `[{"type":"function","function":{"name":"verdict"}}]`)
	t.Setenv("LLM_TOOL_CHOICE", `"auto"`)
	c, err := FromEnvModel("m")
	if err != nil {
		t.Fatal(err)
	}
	if !c.opts.JSONMode || len(c.opts.ResponseFormat) == 0 || len(c.opts.Tools) == 0 || len(c.opts.ToolChoice) == 0 {
		t.Errorf("structured options not loaded: %+v", c.opts)
	}
}

func TestFromEnvRejectsBadStructuredJSON(t *testing.T) {
	t.Setenv("LLM_BASE_URL", "http://example")
	t.Setenv("LLM_API_KEY", "k")
	t.Setenv("LLM_RESPONSE_FORMAT", "not json")
	if _, err := FromEnvModel("m"); err == nil {
		t.Fatal("expected invalid JSON error")
	}
}

func TestChatUsesContextSchema(t *testing.T) {
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			ResponseFormat map[string]any `json:"response_format"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		got = req.ResponseFormat
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"{\"passed\":true,\"score\":1,\"reason\":\"ok\"}"}}]}`))
	}))
	defer srv.Close()

	c, err := New(Options{BaseURL: srv.URL, APIKey: "k", Model: "m"})
	if err != nil {
		t.Fatal(err)
	}
	ctx := judge.WithSchema(context.Background(), judge.VerdictSchema)
	if _, err := c.Judge()(ctx, "p"); err != nil {
		t.Fatal(err)
	}
	if got["type"] != "json_schema" {
		t.Errorf("response_format: %+v", got)
	}
	if got["json_schema"] == nil {
		t.Errorf("missing json_schema: %+v", got)
	}
}

func TestCacheNamespaceIncludesModel(t *testing.T) {
	a := &Client{opts: Options{BaseURL: "u", Model: "a"}}
	b := &Client{opts: Options{BaseURL: "u", Model: "b"}}
	if a.CacheNamespace() == b.CacheNamespace() {
		t.Error("cache namespace must differ across models")
	}
}

func TestJudgeMeteredRecordsExactUsage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"{}"}}],"usage":{"prompt_tokens":7,"completion_tokens":3}}`))
	}))
	defer srv.Close()

	c, err := New(Options{
		BaseURL: srv.URL, APIKey: "k", Model: "m",
		InputPricePerMTok: 1, OutputPricePerMTok: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	m := &judge.Meter{}
	if _, err := c.JudgeMetered(m)(context.Background(), "p"); err != nil {
		t.Fatal(err)
	}
	calls, _, in, out, cost := m.Snapshot()
	if calls != 1 || in != 7 || out != 3 {
		t.Errorf("unexpected usage: calls=%d in=%d out=%d", calls, in, out)
	}
	wantCost := 7.0/1e6 + 6.0/1e6
	if cost < wantCost*0.999 || cost > wantCost*1.001 {
		t.Errorf("cost: got %g want %g", cost, wantCost)
	}
}
