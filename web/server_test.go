package web

import (
	"compress/gzip"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHandlerServesReportAndIndex(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "report.json")
	if err := os.WriteFile(path, []byte(`{"schema":"proctor-report/v1","samples":[],"summary":[],"failed":false}`), 0o644); err != nil {
		t.Fatal(err)
	}
	s := &Server{ReportPath: path}
	h := s.Handler()

	for _, tc := range []struct {
		path string
		want int
	}{
		{"/", http.StatusOK},
		{"/api/report", http.StatusOK},
		{"/static/logo.png", http.StatusOK},
	} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, tc.path, nil))
		if rec.Code != tc.want {
			t.Errorf("%s: got %d want %d", tc.path, rec.Code, tc.want)
		}
	}
}

func TestHandlerBasePathTrailingSlash(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "report.json")
	if err := os.WriteFile(path, []byte(`{"schema":"proctor-report/v1","samples":[],"summary":[],"failed":false}`), 0o644); err != nil {
		t.Fatal(err)
	}
	s := &Server{ReportPath: path, BasePath: "/proctor"}
	h := s.Handler()

	for _, tc := range []struct {
		path string
		want int
	}{
		{"/proctor/", http.StatusOK},
		{"/proctor", http.StatusMovedPermanently},
		{"/proctor/api/report", http.StatusOK},
		{"/proctor/static/logo.png", http.StatusOK},
	} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, tc.path, nil))
		if rec.Code != tc.want {
			t.Errorf("%s: got %d want %d", tc.path, rec.Code, tc.want)
		}
	}

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/proctor?x=1", nil))
	if loc := rec.Header().Get("Location"); loc != "/proctor/?x=1" {
		t.Errorf("redirect location: %q", loc)
	}
}

func TestHandlerGzipAndETag(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "report.json")
	data := `{"schema":"proctor-report/v1","samples":[],"summary":[],"failed":false}`
	if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	h := (&Server{ReportPath: path}).Handler()

	req := httptest.NewRequest(http.MethodGet, "/api/report", nil)
	req.Header.Set("Accept-Encoding", "gzip")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("gzip request: %d", rec.Code)
	}
	if rec.Header().Get("Content-Encoding") != "gzip" {
		t.Fatalf("expected gzip encoding, headers=%v", rec.Header())
	}
	gz, err := gzip.NewReader(rec.Body)
	if err != nil {
		t.Fatal(err)
	}
	body, err := io.ReadAll(gz)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(body), `"proctor-report/v1"`) {
		t.Errorf("unexpected gzip body: %s", body)
	}
	etag := rec.Header().Get("ETag")
	if etag == "" {
		t.Fatal("missing ETag")
	}

	req = httptest.NewRequest(http.MethodGet, "/api/report", nil)
	req.Header.Set("If-None-Match", etag)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusNotModified {
		t.Errorf("expected 304, got %d", rec.Code)
	}
}

func TestHandlerHealthAndMetrics(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "report.json")
	data := `{
		"schema":"proctor-report/v1",
		"samples":[{"sample":"s","passed":false,"results":[
			{"metric":"tool_correctness","passed":true,"score":1,"step_idx":-1},
			{"metric":"tool_correctness","passed":false,"score":0,"step_idx":-1}
		]}],
		"summary":[{"metric":"tool_correctness","pass_rate":0.5,"mean_score":0.5,"passed":1,"total":2}],
		"usage":{"llm_calls":2,"input_tokens":10,"output_tokens":4},
		"failed":true
	}`
	if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	h := (&Server{ReportPath: path}).Handler()

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"status":"ok"`) {
		t.Errorf("healthz: %d %s", rec.Code, rec.Body.String())
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("metrics: %d", rec.Code)
	}
	body := rec.Body.String()
	for _, want := range []string{
		"proctor_report_samples 1",
		`proctor_metric_pass_rate{metric="tool_correctness"} 0.5`,
		"proctor_judge_calls 2",
		"proctor_judge_tokens_total{direction=\"input\"} 10",
	} {
		if !strings.Contains(body, want) {
			t.Errorf("metrics missing %q:\n%s", want, body)
		}
	}

	h = (&Server{}).Handler()
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusServiceUnavailable {
		t.Errorf("healthz without report: got %d", rec.Code)
	}
}

func TestHealthCheckDoesNotParseByDefault(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(path, []byte("not-json"), 0o644); err != nil {
		t.Fatal(err)
	}
	h := (&Server{ReportPath: path}).Handler()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Errorf("liveness should only stat the file, got %d", rec.Code)
	}
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz?deep=1", nil))
	if rec.Code != http.StatusServiceUnavailable {
		t.Errorf("deep health should parse the report, got %d", rec.Code)
	}
}

func TestHandlerSecurityHeaders(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "report.json")
	if err := os.WriteFile(path, []byte(`{"schema":"proctor-report/v1","samples":[],"summary":[],"failed":false}`), 0o644); err != nil {
		t.Fatal(err)
	}
	h := (&Server{ReportPath: path}).Handler()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	for _, name := range []string{
		"X-Content-Type-Options", "X-Frame-Options", "Referrer-Policy",
		"Permissions-Policy", "Content-Security-Policy", "Cache-Control",
	} {
		if rec.Header().Get(name) == "" {
			t.Errorf("missing security header %s", name)
		}
	}
}

func TestHandlerRejectsWrites(t *testing.T) {
	h := (&Server{}).Handler()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("expected 405 for POST, got %d", rec.Code)
	}
}

func TestHandlerBasicAuth(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "report.json")
	if err := os.WriteFile(path, []byte(`{"schema":"proctor-report/v1","samples":[],"summary":[],"failed":false}`), 0o644); err != nil {
		t.Fatal(err)
	}
	h := (&Server{ReportPath: path, BasicAuth: "u:p"}).Handler()

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Errorf("expected 401 without credentials, got %d", rec.Code)
	}

	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.SetBasicAuth("u", "p")
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Errorf("expected 200 with credentials, got %d", rec.Code)
	}
}

func TestHandlerDiffEndpoint(t *testing.T) {
	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.json")
	currentPath := filepath.Join(dir, "current.json")
	base := `{"schema":"proctor-report/v1","samples":[
		{"sample":"regressed","passed":true,"results":[{"metric":"tool_correctness","passed":true,"score":1,"step_idx":-1}],"attribution":{"root_cause":{"category":"plan_deviation","confidence":1}}},
		{"sample":"fixed","passed":false,"results":[{"metric":"tool_correctness","passed":false,"score":0.2,"step_idx":-1}]}
	],"summary":[],"failed":false}`
	current := `{"schema":"proctor-report/v1","samples":[
		{"sample":"regressed","passed":false,"results":[{"metric":"tool_correctness","passed":false,"score":0.3,"step_idx":-1}],"attribution":{"root_cause":{"category":"wrong_tool","confidence":1}}},
		{"sample":"fixed","passed":true,"results":[{"metric":"tool_correctness","passed":true,"score":1,"step_idx":-1}]}
	],"summary":[],"failed":true}`
	if err := os.WriteFile(basePath, []byte(base), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(currentPath, []byte(current), 0o644); err != nil {
		t.Fatal(err)
	}

	h := (&Server{ReportPath: currentPath, BaseReportPath: basePath}).Handler()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/diff", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("diff: got %d body=%s", rec.Code, rec.Body.String())
	}
	body := rec.Body.String()
	if !strings.Contains(body, `"regressed": 1`) || !strings.Contains(body, `"fixed": 1`) ||
		!strings.Contains(body, `"sample": "regressed"`) {
		t.Errorf("unexpected diff body: %s", body)
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/diff?change=regressed", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("filtered diff: got %d", rec.Code)
	}
	filtered := rec.Body.String()
	if !strings.Contains(filtered, `"sample": "regressed"`) || strings.Contains(filtered, `"sample": "fixed"`) {
		t.Errorf("filtered diff returned wrong samples: %s", filtered)
	}
	if !strings.Contains(filtered, `"fixed": 0`) {
		t.Errorf("filtered diff counts not recomputed: %s", filtered)
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/diff?root_cause=wrong_tool", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("root-cause diff: got %d", rec.Code)
	}
	if body := rec.Body.String(); !strings.Contains(body, `"sample": "regressed"`) || strings.Contains(body, `"sample": "fixed"`) {
		t.Errorf("root-cause filter returned wrong samples: %s", body)
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/diff?root_cause_changed=1", nil))
	if body := rec.Body.String(); !strings.Contains(body, `"root_cause_changed": true`) {
		t.Errorf("root-cause-changed filter missing item: %s", body)
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/diff?sample=regres", nil))
	if body := rec.Body.String(); !strings.Contains(body, `"sample": "regressed"`) || strings.Contains(body, `"sample": "fixed"`) {
		t.Errorf("sample filter returned wrong items: %s", body)
	}

	// Without a base report the endpoint is explicitly unavailable.
	h = (&Server{ReportPath: currentPath}).Handler()
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/diff", nil))
	if rec.Code != http.StatusNotImplemented {
		t.Errorf("expected 501 without base report, got %d", rec.Code)
	}
}
