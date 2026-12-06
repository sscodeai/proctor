// Package web serves the Proctor visualization UI: a zero-dependency
// Go HTTP server that renders evaluation reports (JSON) as an interactive
// HTML page showing per-sample metrics, attribution (root cause, causal
// chain, evidence), and the trajectory steps.
package web

import (
	"compress/gzip"
	"crypto/sha256"
	"crypto/subtle"
	"embed"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"

	"github.com/sscodeai/proctor/report"
)

//go:embed static/*
var staticFS embed.FS

// Server serves the UI on an address. Report files are loaded from disk
// (or a directory of reports for the V1/V2 diff view).
type Server struct {
	// ReportPath is a JSON report file to display.
	ReportPath string
	// BaseReportPath is an optional older report for the V1/V2 diff view.
	BaseReportPath string
	// BasePath prefixes all routes (e.g. "/proctor" behind a reverse proxy).
	BasePath string
	// BasicAuth, when non-empty, is a "user:password" credential required for
	// every route. Reports may contain sensitive trajectories.
	BasicAuth string
}

// Handler returns the root http.Handler.
func (s *Server) Handler() http.Handler {
	h := s.handler()
	if s.BasicAuth != "" {
		h = basicAuth(s.BasicAuth, h)
	}
	return methodGuard(securityHeaders(h))
}

func (s *Server) handler() http.Handler {
	mux := http.NewServeMux()
	base := s.BasePath
	if base == "" {
		base = "/"
	}
	base = strings.TrimSuffix(base, "/")
	if base == "" {
		base = "/"
	}
	mux.HandleFunc(base+"api/report", s.handleReport)
	mux.HandleFunc(base+"api/diff", s.handleDiff)
	mux.HandleFunc(base+"healthz", s.handleHealthz)
	mux.HandleFunc(base+"metrics", s.handleMetrics)
	// Static assets (embedded). Strip the proxy prefix so the embedded
	// "static/..." paths resolve under a non-root BasePath too.
	var staticHandler http.Handler = http.FileServer(http.FS(staticFS))
	if base != "/" {
		staticHandler = http.StripPrefix(base, staticHandler)
	}
	mux.Handle(base+"static/", staticHandler)
	if base == "/" {
		mux.HandleFunc(base, s.handleIndex)
	} else {
		// Redirect the bare prefix to its slash form so relative asset/API
		// URLs in index.html resolve under the prefix.
		mux.HandleFunc(base, func(w http.ResponseWriter, r *http.Request) {
			target := base + "/"
			if r.URL.RawQuery != "" {
				target += "?" + r.URL.RawQuery
			}
			http.Redirect(w, r, target, http.StatusMovedPermanently)
		})
		mux.HandleFunc(base+"/", s.handleIndex)
	}
	return mux
}

func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	html, err := staticFS.ReadFile("static/index.html")
	if err != nil {
		http.Error(w, "index not found", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	_, _ = w.Write(html)
}

func (s *Server) handleReport(w http.ResponseWriter, r *http.Request) {
	if s.ReportPath == "" {
		http.Error(w, "no report configured", http.StatusBadRequest)
		return
	}
	rep, err := report.LoadReport(s.ReportPath)
	if err != nil {
		http.Error(w, fmt.Sprintf("load report: %v", err), http.StatusInternalServerError)
		return
	}
	writeJSONWithETag(w, r, rep, fileETag(s.ReportPath))
}

func (s *Server) handleDiff(w http.ResponseWriter, r *http.Request) {
	if s.BaseReportPath == "" {
		http.Error(w, "diff endpoint not configured (serve --base-report)", http.StatusNotImplemented)
		return
	}
	if s.ReportPath == "" {
		http.Error(w, "no current report configured", http.StatusBadRequest)
		return
	}
	base, err := report.LoadReport(s.BaseReportPath)
	if err != nil {
		http.Error(w, fmt.Sprintf("load base report: %v", err), http.StatusInternalServerError)
		return
	}
	current, err := report.LoadReport(s.ReportPath)
	if err != nil {
		http.Error(w, fmt.Sprintf("load current report: %v", err), http.StatusInternalServerError)
		return
	}
	summary := filterDiffSummary(
		report.SummarizeDiff(report.Diff(base, current)),
		r.URL.Query().Get("change"),
		r.URL.Query().Get("root_cause"),
		r.URL.Query().Get("root_cause_changed"),
		r.URL.Query().Get("sample"),
	)
	writeJSONWithETag(w, r, summary, diffETag(s.BaseReportPath, s.ReportPath, r.URL.RawQuery))
}

// filterDiffSummary keeps only the requested change kinds / root causes.
// Comma-separated change values are accepted, e.g. ?change=regressed,removed.
func filterDiffSummary(s report.DiffSummary, rawChange, rawRootCause, rawRCChanged, rawSample string) report.DiffSummary {
	wanted := map[string]bool{}
	for _, v := range strings.Split(rawChange, ",") {
		v = strings.TrimSpace(v)
		if v != "" {
			wanted[v] = true
		}
	}
	rootCause := strings.TrimSpace(rawRootCause)
	onlyRCChanged := rawRCChanged == "1" || strings.EqualFold(rawRCChanged, "true")
	sample := strings.ToLower(strings.TrimSpace(rawSample))
	if len(wanted) == 0 && rootCause == "" && !onlyRCChanged && sample == "" {
		return s
	}

	var items []report.DiffItem
	for _, it := range s.Items {
		if len(wanted) > 0 && !wanted[it.Change] {
			continue
		}
		if rootCause != "" && it.ToRootCause != rootCause && it.FromRootCause != rootCause {
			continue
		}
		if onlyRCChanged && !it.RootCauseChanged {
			continue
		}
		if sample != "" && !strings.Contains(strings.ToLower(it.Sample), sample) {
			continue
		}
		items = append(items, it)
	}
	return report.SummarizeDiff(items)
}

func (s *Server) handleHealthz(w http.ResponseWriter, r *http.Request) {
	if s.ReportPath == "" {
		http.Error(w, "no report configured", http.StatusServiceUnavailable)
		return
	}
	if r.URL.Query().Get("deep") == "1" {
		if _, err := report.LoadReport(s.ReportPath); err != nil {
			http.Error(w, fmt.Sprintf("report unavailable: %v", err), http.StatusServiceUnavailable)
			return
		}
	} else if _, err := os.Stat(s.ReportPath); err != nil {
		http.Error(w, fmt.Sprintf("report unavailable: %v", err), http.StatusServiceUnavailable)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	rep, err := report.LoadReport(s.ReportPath)
	if err != nil {
		http.Error(w, fmt.Sprintf("load report: %v", err), http.StatusInternalServerError)
		return
	}
	var b strings.Builder
	b.WriteString("# HELP proctor_report_loaded Whether the report loaded successfully.\n")
	b.WriteString("# TYPE proctor_report_loaded gauge\n")
	b.WriteString("proctor_report_loaded 1\n")
	b.WriteString("# HELP proctor_report_samples Number of samples in the report.\n")
	b.WriteString("# TYPE proctor_report_samples gauge\n")
	fmt.Fprintf(&b, "proctor_report_samples %d\n", len(rep.Samples))
	b.WriteString("# HELP proctor_report_failed Whether any sample failed.\n")
	b.WriteString("# TYPE proctor_report_failed gauge\n")
	failed := 0
	if rep.Failed {
		failed = 1
	}
	fmt.Fprintf(&b, "proctor_report_failed %d\n", failed)
	b.WriteString("# HELP proctor_metric_pass_rate Metric pass rate (0..1).\n")
	b.WriteString("# TYPE proctor_metric_pass_rate gauge\n")
	for _, ms := range rep.Summary {
		fmt.Fprintf(&b, "proctor_metric_pass_rate{metric=%s} %g\n", promLabel(ms.Metric), ms.PassRate)
	}
	b.WriteString("# HELP proctor_metric_mean_score Metric mean score (0..1).\n")
	b.WriteString("# TYPE proctor_metric_mean_score gauge\n")
	for _, ms := range rep.Summary {
		fmt.Fprintf(&b, "proctor_metric_mean_score{metric=%s} %g\n", promLabel(ms.Metric), ms.MeanScore)
	}
	if rep.Usage != nil {
		b.WriteString("# HELP proctor_judge_calls Number of judge LLM calls.\n")
		b.WriteString("# TYPE proctor_judge_calls counter\n")
		fmt.Fprintf(&b, "proctor_judge_calls %d\n", rep.Usage.LLMCalls)
		b.WriteString("# HELP proctor_judge_tokens_total Judge tokens by direction.\n")
		b.WriteString("# TYPE proctor_judge_tokens_total counter\n")
		fmt.Fprintf(&b, "proctor_judge_tokens_total{direction=\"input\"} %d\n", rep.Usage.InputTokens)
		fmt.Fprintf(&b, "proctor_judge_tokens_total{direction=\"output\"} %d\n", rep.Usage.OutputTokens)
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = w.Write([]byte(b.String()))
}

func promLabel(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)
	return `"` + r.Replace(s) + `"`
}

func basicAuth(creds string, next http.Handler) http.Handler {
	want := []byte(creds)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		user, pass, ok := r.BasicAuth()
		if !ok || subtle.ConstantTimeCompare([]byte(user+":"+pass), want) != 1 {
			w.Header().Set("WWW-Authenticate", `Basic realm="proctor"`)
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func securityHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("X-Frame-Options", "DENY")
		h.Set("Referrer-Policy", "no-referrer")
		h.Set("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
		h.Set("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
		h.Set("Cache-Control", "private, no-cache")
		next.ServeHTTP(w, r)
	})
}

// methodGuard keeps the report server read-only.
func methodGuard(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func writeJSONWithETag(w http.ResponseWriter, r *http.Request, v any, etag string) {
	if etag != "" {
		w.Header().Set("ETag", etag)
		if matchETag(r.Header.Get("If-None-Match"), etag) {
			w.WriteHeader(http.StatusNotModified)
			return
		}
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Add("Vary", "Accept-Encoding")
	if strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
		w.Header().Set("Content-Encoding", "gzip")
		gz := gzip.NewWriter(w)
		enc := json.NewEncoder(gz)
		enc.SetIndent("", "  ")
		_ = enc.Encode(v)
		_ = gz.Close()
		return
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

func matchETag(header, etag string) bool {
	for _, part := range strings.Split(header, ",") {
		part = strings.TrimSpace(part)
		if part == "*" || part == etag {
			return true
		}
	}
	return false
}

func fileETag(path string) string {
	info, err := os.Stat(path)
	if err != nil {
		return ""
	}
	return fmt.Sprintf(`W/"%d-%d"`, info.Size(), info.ModTime().UnixNano())
}

func diffETag(basePath, currentPath, variant string) string {
	sum := sha256.Sum256([]byte(fileETag(basePath) + "|" + fileETag(currentPath) + "|" + variant))
	return fmt.Sprintf(`W/"%x"`, sum[:8])
}
