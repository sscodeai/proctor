package web

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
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
		{"/proctor", http.StatusOK},
		{"/proctor/api/report", http.StatusOK},
		{"/proctor/static/logo.png", http.StatusOK},
	} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, tc.path, nil))
		if rec.Code != tc.want {
			t.Errorf("%s: got %d want %d", tc.path, rec.Code, tc.want)
		}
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
