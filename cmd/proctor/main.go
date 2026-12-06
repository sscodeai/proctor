// Command proctor evaluates agent trajectories: load a dataset, run agent
// metrics (deterministic + optional LLM-as-Judge), attribute failures, and
// write JSON/Markdown reports. Also provides V1-vs-V2 diff and CI gate.
//
// Usage:
//
//	proctor eval --dataset examples/golden.json [--format json|markdown] [--out f] [--commit v1] [--judge]
//	proctor diff --base v1.json --current v2.json [--out f]
//	proctor gate --current v2.json [--config gate.yaml]
//	proctor migrate --report old.json --out v1.json
//
// Judge metrics require LLM_BASE_URL / LLM_API_KEY / LLM_MODEL env vars
// (any OpenAI-compatible endpoint; deepseek works). Without them, only
// deterministic metrics run.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	iofs "io/fs"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/sscodeai/proctor/align"
	"github.com/sscodeai/proctor/attribution"
	"github.com/sscodeai/proctor/compare"
	"github.com/sscodeai/proctor/ingest"
	"github.com/sscodeai/proctor/llmjudge"
	"github.com/sscodeai/proctor/metrics"
	"github.com/sscodeai/proctor/metrics/agent"
	"github.com/sscodeai/proctor/metrics/judge"
	"github.com/sscodeai/proctor/report"
	"github.com/sscodeai/proctor/trajectory"
	"github.com/sscodeai/proctor/web"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "proctor:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: proctor <eval|diff|gate> [flags]")
	}
	cmd, rest := args[0], args[1:]
	switch cmd {
	case "eval":
		return runEval(rest)
	case "diff":
		return runDiff(rest)
	case "gate":
		return runGate(rest)
	case "serve":
		return runServe(rest)
	case "align":
		return runAlign(rest)
	case "compare":
		return runCompare(rest)
	case "migrate":
		return runMigrate(rest)
	default:
		return fmt.Errorf("unknown command %q (eval|diff|gate|serve|align|compare|migrate)", cmd)
	}
}

// loadDataset reads a dataset path, or stdin when path is "-".
func loadDataset(path string) ([]trajectory.Sample, error) {
	if path == "-" {
		data, err := io.ReadAll(os.Stdin)
		if err != nil {
			return nil, fmt.Errorf("read stdin: %w", err)
		}
		samples, err := ingest.ParseSamples(data, "stdin.json")
		if err == nil {
			return samples, nil
		}
		// Fall back to JSONL for concatenated one-object-per-line input.
		if l, lineErr := ingest.ParseSamples(data, "stdin.jsonl"); lineErr == nil {
			return l, nil
		}
		return nil, err
	}
	return ingest.LoadSamples(path)
}

// runAlign measures judge-vs-human agreement: dataset (with human labels) +
// report (judge scores) -> alignment report.
func runAlign(args []string) error {
	fs := flag.NewFlagSet("align", flag.ExitOnError)
	dataset := fs.String("dataset", "", "dataset file with human labels (samples[].labels), or - for stdin")
	reportPath := fs.String("report", "", "report JSON produced by eval --judge")
	threshold := fs.Float64("threshold", 0.5, "judge pass threshold for binarization")
	out := fs.String("out", "", "output file (default stdout)")
	format := fs.String("format", "json", "output format: json | markdown")
	strict := fs.Bool("strict", false, "validate samples and reject structural errors")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *dataset == "" || *reportPath == "" {
		return fmt.Errorf("--dataset and --report are required")
	}
	switch *format {
	case "json", "markdown", "md":
	default:
		return fmt.Errorf("unknown format %q (json|markdown)", *format)
	}

	rep, err := report.LoadReport(*reportPath)
	if err != nil {
		return fmt.Errorf("load report: %w", err)
	}

	// Pair human labels with judge scores by (sample, metric).
	judgeScores := map[string]map[string]float64{} // sample -> metric -> score
	for _, s := range rep.Samples {
		m := map[string]float64{}
		for _, r := range s.Results {
			if r.Skipped {
				continue
			}
			m[r.Metric] = r.Score
		}
		judgeScores[s.Sample] = m
	}

	var pairs []align.Pair
	seenNames := map[string]bool{}
	addSample := func(s trajectory.Sample) error {
		if *strict {
			if err := ingest.ValidateSample(s); err != nil {
				return err
			}
			if seenNames[s.Name] {
				return fmt.Errorf("duplicate sample name %q", s.Name)
			}
			seenNames[s.Name] = true
		}
		name := s.Name
		if name == "" {
			return nil
		}
		js, ok := judgeScores[name]
		if !ok {
			return nil
		}
		for metric, human := range s.Labels {
			judge, ok := js[metric]
			if !ok {
				continue
			}
			pairs = append(pairs, align.Pair{
				Metric: metric, Sample: name,
				HumanScore: human, JudgeScore: judge,
			})
		}
		return nil
	}

	if *dataset == "-" {
		samples, err := loadDataset(*dataset)
		if err != nil {
			return fmt.Errorf("load dataset: %w", err)
		}
		for _, s := range samples {
			if err := addSample(s); err != nil {
				return fmt.Errorf("validate dataset: %w", err)
			}
		}
	} else if err := ingest.StreamSamples(*dataset, addSample); err != nil {
		return fmt.Errorf("load dataset: %w", err)
	}
	if len(pairs) == 0 {
		return fmt.Errorf("no matching (sample, metric) pairs between dataset labels and report")
	}

	a := align.Align(pairs, *threshold)

	var w *os.File = os.Stdout
	if *out != "" && *out != "-" {
		f, err := os.Create(*out)
		if err != nil {
			return err
		}
		defer f.Close()
		w = f
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	switch *format {
	case "json":
		if err := enc.Encode(a); err != nil {
			return err
		}
	case "markdown", "md":
		if _, err := io.WriteString(w, a.Markdown()); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "align: %d pairs across %d metrics\n", len(pairs), len(a.Metrics))
	return nil
}

// runCompare builds a model × dataset matrix from multiple reports.
// Usage: proctor compare --report model=a,dataset=d:path.json ...
func runCompare(args []string) error {
	fs := flag.NewFlagSet("compare", flag.ExitOnError)
	var reportFlags multiFlag
	fs.Var(&reportFlags, "report", "report entry as model=X,dataset=Y:path (repeatable)")
	out := fs.String("out", "", "output file (default stdout)")
	format := fs.String("format", "markdown", "output format: markdown | json")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if len(reportFlags) == 0 {
		return fmt.Errorf("at least one --report is required (model=X,dataset=Y:path)")
	}

	var entries []compare.Entry
	seenReports := map[string]bool{}
	for _, rf := range reportFlags {
		model, ds, path, err := parseReportFlag(rf)
		if err != nil {
			return err
		}
		key := model + "\x00" + ds
		if seenReports[key] {
			return fmt.Errorf("duplicate --report for model=%q dataset=%q", model, ds)
		}
		seenReports[key] = true
		rep, err := report.LoadReport(path)
		if err != nil {
			return fmt.Errorf("load %s: %w", path, err)
		}
		entries = append(entries, compare.Entry{Model: model, Dataset: ds, Report: rep})
	}

	matrix := compare.Build(entries)

	var w *os.File = os.Stdout
	if *out != "" && *out != "-" {
		f, err := os.Create(*out)
		if err != nil {
			return err
		}
		defer f.Close()
		w = f
	}

	switch *format {
	case "markdown", "md":
		_, err := io.WriteString(w, matrix.Markdown())
		if err != nil {
			return err
		}
		best, rate, mean := matrix.Best()
		fmt.Fprintf(w, "\n**Best model: %s** (pass rate %.0f%%, mean score %.2f)\n", best, rate*100, mean)
	case "json":
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		if err := enc.Encode(matrix); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown format %q (markdown|json)", *format)
	}
	return nil
}

// multiFlag collects repeated --report flags.
type multiFlag []string

func (m *multiFlag) String() string { return fmt.Sprint([]string(*m)) }
func (m *multiFlag) Set(v string) error {
	*m = append(*m, v)
	return nil
}

// parseReportFlag parses "model=X,dataset=Y:path".
func parseReportFlag(s string) (model, ds, path string, err error) {
	idx := strings.LastIndex(s, ":")
	if idx < 0 {
		return "", "", "", fmt.Errorf("invalid --report %q (want model=X,dataset=Y:path)", s)
	}
	meta, path := s[:idx], s[idx+1:]
	for _, kv := range strings.Split(meta, ",") {
		parts := strings.SplitN(kv, "=", 2)
		if len(parts) != 2 {
			return "", "", "", fmt.Errorf("invalid meta %q in --report %q", kv, s)
		}
		switch strings.TrimSpace(parts[0]) {
		case "model":
			model = strings.TrimSpace(parts[1])
		case "dataset":
			ds = strings.TrimSpace(parts[1])
		}
	}
	if model == "" || ds == "" {
		return "", "", "", fmt.Errorf("--report %q needs model and dataset labels", s)
	}
	return model, ds, path, nil
}

// runServe starts the visualization UI server for a report file.
func runServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	reportPath := fs.String("report", "", "path to report JSON to visualize")
	baseReport := fs.String("base-report", "", "optional base report JSON for the V1/V2 diff view")
	addr := fs.String("addr", "127.0.0.1:8787", "listen address")
	basePath := fs.String("base", "/", "base path prefix")
	auth := fs.String("auth", "", `"user:password" HTTP basic auth (recommended when binding a public address)`)
	authEnv := fs.String("auth-env", "", "environment variable containing user:password")
	authFile := fs.String("auth-file", "", "file containing user:password")
	tlsCert := fs.String("tls-cert", "", "TLS certificate file (requires --tls-key)")
	tlsKey := fs.String("tls-key", "", "TLS private key file (requires --tls-cert)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := validateTLS(*tlsCert, *tlsKey); err != nil {
		return err
	}
	if *reportPath == "" {
		return fmt.Errorf("--report is required")
	}
	if _, err := report.LoadReport(*reportPath); err != nil {
		return fmt.Errorf("load report: %w", err)
	}
	if *baseReport != "" {
		if _, err := report.LoadReport(*baseReport); err != nil {
			return fmt.Errorf("load base report: %w", err)
		}
	}
	if *auth != "" && !strings.Contains(*auth, ":") {
		return fmt.Errorf("--auth must be user:password")
	}
	authValue, err := resolveAuth(*auth, *authEnv, *authFile)
	if err != nil {
		return err
	}
	if authValue != "" && !strings.Contains(authValue, ":") {
		return fmt.Errorf("resolved auth must be user:password")
	}
	if authValue == "" {
		if host, _, err := net.SplitHostPort(*addr); err == nil && host != "127.0.0.1" && host != "localhost" && host != "::1" {
			fmt.Fprintf(os.Stderr, "warning: --addr %s is not loopback and auth is empty; the report may contain sensitive trajectories\n", *addr)
		}
	}
	srv := &web.Server{
		ReportPath:     *reportPath,
		BaseReportPath: *baseReport,
		BasePath:       *basePath,
		BasicAuth:      authValue,
	}
	scheme := "http"
	if *tlsCert != "" {
		scheme = "https"
	}
	fmt.Fprintf(os.Stderr, "proctor: visualization UI at %s://%s%s\n", scheme, *addr, *basePath)

	httpSrv := newHTTPServer(*addr, srv.Handler())
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(stop)
	go func() {
		<-stop
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(ctx)
	}()

	if *tlsCert != "" {
		err = httpSrv.ListenAndServeTLS(*tlsCert, *tlsKey)
	} else {
		err = httpSrv.ListenAndServe()
	}
	if err == http.ErrServerClosed {
		return nil
	}
	return err
}

func newHTTPServer(addr string, handler http.Handler) *http.Server {
	return &http.Server{
		Addr:              addr,
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      30 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}
}

func validateTLS(cert, key string) error {
	if (cert == "") != (key == "") {
		return fmt.Errorf("--tls-cert and --tls-key must be set together")
	}
	return nil
}

func resolveAuth(auth, envName, fileName string) (string, error) {
	set := 0
	for _, v := range []string{auth, envName, fileName} {
		if v != "" {
			set++
		}
	}
	if set > 1 {
		return "", fmt.Errorf("--auth, --auth-env and --auth-file are mutually exclusive")
	}
	if envName != "" {
		v := os.Getenv(envName)
		if v == "" {
			return "", fmt.Errorf("--auth-env %s is empty", envName)
		}
		return v, nil
	}
	if fileName != "" {
		data, err := os.ReadFile(fileName)
		if err != nil {
			return "", fmt.Errorf("read --auth-file: %w", err)
		}
		return strings.TrimSpace(string(data)), nil
	}
	return auth, nil
}

// buildJudge constructs a JudgeFunc from env if LLM creds exist, else nil.
// When nil, only deterministic metrics run. When --judge is given but creds
// are missing, it's an error (explicit request).
//
// The returned func is wrapped with on-disk Cache (reproducibility), optional
// RateLimit (avoid 429s), and a Meter (cost tracking) when enabled.
//
// If juryModels is non-empty, one judge per model is built and aggregated by
// majority vote (judge.Jury).
func buildJudge(wantJudge bool, cacheDir string, rps float64, meter *judge.Meter, juryModels []string) (judge.JudgeFunc, error) {
	if !wantJudge {
		return nil, nil
	}

	models := normalizeModels(juryModels)
	if len(models) == 0 {
		client, err := llmjudge.FromEnv()
		if err != nil {
			return nil, fmt.Errorf("--judge requested but LLM not configured: %w (set LLM_BASE_URL/LLM_API_KEY/LLM_MODEL)", err)
		}
		return wrapClientJudge(client, cacheDir, rps, meter)
	}

	perJudgeRPS := rps
	if rps > 0 {
		perJudgeRPS = rps / float64(len(models))
	}
	judges := make([]judge.JudgeFunc, 0, len(models))
	for _, model := range models {
		client, err := llmjudge.FromEnvModel(model)
		if err != nil {
			return nil, fmt.Errorf("jury model %q: %w", model, err)
		}
		j, err := wrapClientJudge(client, cacheDir, perJudgeRPS, meter)
		if err != nil {
			return nil, err
		}
		judges = append(judges, j)
	}
	if len(judges) == 1 {
		return judges[0], nil
	}
	return judge.NewJury(judges...).JudgeFunc(), nil
}

// juryJudgeSpec is one judge entry in a --jury-config file.
type juryJudgeSpec struct {
	Model              string  `json:"model"`
	BaseURL            string  `json:"base_url"`
	APIKey             string  `json:"api_key"`
	APIKeyEnv          string  `json:"api_key_env"`
	APIKeyFile         string  `json:"api_key_file"`
	InputPricePerMTok  float64 `json:"input_price_per_mtok"`
	OutputPricePerMTok float64 `json:"output_price_per_mtok"`
}

type juryConfig struct {
	Judges []juryJudgeSpec `json:"judges"`
}

// parseJuryConfig accepts JSON or the small YAML shape used by jury configs.
func parseJuryConfig(data []byte) (juryConfig, error) {
	trimmed := strings.TrimSpace(string(data))
	if strings.HasPrefix(trimmed, "{") {
		var cfg juryConfig
		if err := json.Unmarshal([]byte(trimmed), &cfg); err != nil {
			return juryConfig{}, err
		}
		return cfg, nil
	}
	return parseJuryYAML(trimmed)
}

func parseJuryYAML(s string) (juryConfig, error) {
	var cfg juryConfig
	inJudges := false
	var cur *juryJudgeSpec

	for lineNo, raw := range strings.Split(s, "\n") {
		line := strings.TrimRight(raw, " \t")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		if trimmed == "---" {
			continue
		}
		indent := len(line) - len(strings.TrimLeft(line, " "))

		if indent == 0 {
			idx := strings.Index(trimmed, ":")
			if idx < 0 {
				return juryConfig{}, fmt.Errorf("line %d: expected key: value", lineNo+1)
			}
			key := strings.TrimSpace(trimmed[:idx])
			val := strings.TrimSpace(trimmed[idx+1:])
			switch key {
			case "judges":
				if val != "" && val != "[]" {
					return juryConfig{}, fmt.Errorf("line %d: judges must be a block list", lineNo+1)
				}
				inJudges = true
			default:
				return juryConfig{}, fmt.Errorf("line %d: unknown key %q", lineNo+1, key)
			}
			continue
		}

		if !inJudges {
			return juryConfig{}, fmt.Errorf("line %d: unexpected indented line", lineNo+1)
		}
		if strings.HasPrefix(trimmed, "-") {
			cfg.Judges = append(cfg.Judges, juryJudgeSpec{})
			cur = &cfg.Judges[len(cfg.Judges)-1]
			trimmed = strings.TrimSpace(strings.TrimPrefix(trimmed, "-"))
			if trimmed == "" {
				continue
			}
		}
		if cur == nil {
			return juryConfig{}, fmt.Errorf("line %d: judge fields must follow '-'", lineNo+1)
		}
		idx := strings.Index(trimmed, ":")
		if idx < 0 {
			return juryConfig{}, fmt.Errorf("line %d: expected field: value", lineNo+1)
		}
		key := strings.TrimSpace(trimmed[:idx])
		val := unquoteYAML(strings.TrimSpace(trimmed[idx+1:]))
		if err := applyJudgeField(cur, key, val); err != nil {
			return juryConfig{}, fmt.Errorf("line %d: %w", lineNo+1, err)
		}
	}
	return cfg, nil
}

func unquoteYAML(s string) string {
	if len(s) >= 2 && ((s[0] == '"' && s[len(s)-1] == '"') || (s[0] == '\'' && s[len(s)-1] == '\'')) {
		return s[1 : len(s)-1]
	}
	return s
}

func applyJudgeField(spec *juryJudgeSpec, key, val string) error {
	switch key {
	case "model":
		spec.Model = val
	case "base_url":
		spec.BaseURL = val
	case "api_key":
		spec.APIKey = val
	case "api_key_env":
		spec.APIKeyEnv = val
	case "api_key_file":
		spec.APIKeyFile = val
	case "input_price_per_mtok":
		f, err := strconv.ParseFloat(val, 64)
		if err != nil {
			return fmt.Errorf("input_price_per_mtok: %v", err)
		}
		spec.InputPricePerMTok = f
	case "output_price_per_mtok":
		f, err := strconv.ParseFloat(val, 64)
		if err != nil {
			return fmt.Errorf("output_price_per_mtok: %v", err)
		}
		spec.OutputPricePerMTok = f
	default:
		return fmt.Errorf("unknown judge field %q", key)
	}
	return nil
}

// buildJudgeFromConfig builds a jury from a JSON config with per-judge
// endpoint/key settings.
func buildJudgeFromConfig(path, cacheDir string, rps float64, meter *judge.Meter) (judge.JudgeFunc, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read jury config: %w", err)
	}
	cfg, err := parseJuryConfig(data)
	if err != nil {
		return nil, fmt.Errorf("parse jury config: %w", err)
	}
	if len(cfg.Judges) == 0 {
		return nil, fmt.Errorf("jury config has no judges")
	}

	perJudgeRPS := rps
	if rps > 0 {
		perJudgeRPS = rps / float64(len(cfg.Judges))
	}
	judges := make([]judge.JudgeFunc, 0, len(cfg.Judges))
	for i, spec := range cfg.Judges {
		base := spec.BaseURL
		if base == "" {
			base = os.Getenv("LLM_BASE_URL")
		}
		key := spec.APIKey
		if key == "" && spec.APIKeyEnv != "" {
			key = os.Getenv(spec.APIKeyEnv)
		}
		if key == "" && spec.APIKeyFile != "" {
			data, err := os.ReadFile(spec.APIKeyFile)
			if err != nil {
				return nil, fmt.Errorf("judge[%d] api_key_file: %w", i, err)
			}
			key = strings.TrimSpace(string(data))
		}
		if key == "" {
			key = os.Getenv("LLM_API_KEY")
		}
		if spec.Model == "" || base == "" || key == "" {
			return nil, fmt.Errorf("judge[%d] needs model, base_url/LLM_BASE_URL and api_key/api_key_env/LLM_API_KEY", i)
		}
		client, err := llmjudge.New(llmjudge.Options{
			BaseURL:            base,
			APIKey:             key,
			Model:              spec.Model,
			InputPricePerMTok:  spec.InputPricePerMTok,
			OutputPricePerMTok: spec.OutputPricePerMTok,
		})
		if err != nil {
			return nil, fmt.Errorf("judge[%d]: %w", i, err)
		}
		j, err := wrapClientJudge(client, cacheDir, perJudgeRPS, meter)
		if err != nil {
			return nil, err
		}
		judges = append(judges, j)
	}
	if len(judges) == 1 {
		return judges[0], nil
	}
	return judge.NewJury(judges...).JudgeFunc(), nil
}

func wrapClientJudge(client *llmjudge.Client, cacheDir string, rps float64, meter *judge.Meter) (judge.JudgeFunc, error) {
	var j judge.JudgeFunc
	if meter != nil {
		j = client.JudgeMetered(meter)
	} else {
		j = client.Judge()
	}
	if rps > 0 {
		j = judge.RateLimit(j, rps, 8)
	}
	if cacheDir != "" {
		c, err := judge.NewCache(cacheDir)
		if err != nil {
			return nil, fmt.Errorf("create judge cache: %w", err)
		}
		c.Namespace = client.CacheNamespace()
		j = c.Wrap(j)
	}
	return j, nil
}

// normalizeModels splits a comma-separated model list, trims whitespace and
// removes duplicates while preserving order.
func normalizeModels(raw []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, entry := range raw {
		for _, model := range strings.Split(entry, ",") {
			model = strings.TrimSpace(model)
			if model == "" || seen[model] {
				continue
			}
			seen[model] = true
			out = append(out, model)
		}
	}
	return out
}

func runEval(args []string) error {
	fs := flag.NewFlagSet("eval", flag.ExitOnError)
	dataset := fs.String("dataset", "", "path to dataset file (.json or .jsonl), or - for stdin (JSON)")
	out := fs.String("out", "", "output file path (default stdout)")
	format := fs.String("format", "json", "report format: json | markdown")
	commit := fs.String("commit", "", "version label (V1/V2) recorded in the report")
	wantJudge := fs.Bool("judge", false, "enable LLM-as-Judge metrics (requires LLM_* env)")
	juryModels := fs.String("jury-models", "", "comma-separated models for a multi-model jury (implies --judge; uses LLM_BASE_URL/LLM_API_KEY)")
	juryConfig := fs.String("jury-config", "", "JSON config with per-judge model/base_url/api_key/api_key_env (implies --judge)")
	parallel := fs.Int("parallel", 4, "number of samples evaluated concurrently")
	repeats := fs.Int("repeats", 1, "number of repeated evaluations per sample (judge stability)")
	strict := fs.Bool("strict", false, "validate samples and reject structural errors")
	cacheDir := fs.String("cache", "", "judge cache dir (reproducibility; default .cache/ when --judge)")
	noCache := fs.Bool("no-cache", false, "disable the judge cache (overrides --cache/default)")
	rps := fs.Float64("rps", 0, "rate limit judge calls per second (0 = unlimited)")
	timeout := fs.Duration("timeout", 30*time.Minute, "overall evaluation timeout")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *juryModels != "" {
		*wantJudge = true
	}
	if *juryConfig != "" {
		*wantJudge = true
	}
	if *juryModels != "" && *juryConfig != "" {
		return fmt.Errorf("--jury-models and --jury-config are mutually exclusive")
	}
	if *dataset == "" {
		return fmt.Errorf("--dataset is required")
	}
	if *parallel < 1 {
		return fmt.Errorf("--parallel must be >= 1")
	}
	if *repeats < 1 {
		return fmt.Errorf("--repeats must be >= 1")
	}
	switch *format {
	case "json", "markdown", "md":
	default:
		return fmt.Errorf("unknown format %q (json|markdown)", *format)
	}

	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()

	samples, err := loadDataset(*dataset)
	if err != nil {
		return fmt.Errorf("load dataset: %w", err)
	}
	if len(samples) == 0 {
		return fmt.Errorf("dataset %q contains no samples", *dataset)
	}
	seenNames := map[string]int{}
	for i := range samples {
		if samples[i].Name == "" {
			samples[i].Name = fmt.Sprintf("sample_%d", i)
		}
		if prev, ok := seenNames[samples[i].Name]; ok {
			return fmt.Errorf("duplicate sample name %q at indices %d and %d", samples[i].Name, prev, i)
		}
		seenNames[samples[i].Name] = i
	}
	if *strict {
		if err := ingest.ValidateSamples(samples); err != nil {
			return fmt.Errorf("validate dataset: %w", err)
		}
	}

	// Default cache dir when judge is on.
	cache := *cacheDir
	if *noCache {
		cache = ""
	} else if cache == "" && *wantJudge {
		cache = ".cache"
	}
	meter := &judge.Meter{}
	var j judge.JudgeFunc
	if *juryConfig != "" {
		j, err = buildJudgeFromConfig(*juryConfig, cache, *rps, meter)
	} else {
		j, err = buildJudge(*wantJudge, cache, *rps, meter, []string{*juryModels})
	}
	if err != nil {
		return err
	}

	metricSet := buildMetricSet(j)

	analyzer := attribution.Analyzer{Judge: j}

	// Concurrent evaluation with a worker pool.
	type sampleJob struct {
		idx int
		s   trajectory.Sample
	}
	type sampleResult struct {
		idx             int
		results         []trajectory.Result
		attr            attribution.Attribution
		samplePassCount int
		repeats         int
		err             error
	}

	jobs := make(chan sampleJob)
	resultsCh := make(chan sampleResult, len(samples))

	// Workers.
	var wg sync.WaitGroup
	for w := 0; w < *parallel; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for job := range jobs {
				s := job.s
				runs, err := metrics.RunRepeats(ctx, s, metricSet, *repeats)
				if err != nil {
					resultsCh <- sampleResult{idx: job.idx, err: fmt.Errorf("evaluate %q: %w", s.Name, err)}
					continue
				}
				results := metrics.AggregateRuns(runs)
				a, err := analyzer.Analyze(ctx, s, results)
				if err != nil {
					resultsCh <- sampleResult{idx: job.idx, err: fmt.Errorf("attribute %q: %w", s.Name, err)}
					continue
				}
				samplePasses := 0
				for _, run := range runs {
					passed := true
					for _, r := range run {
						if !r.Passed {
							passed = false
							break
						}
					}
					if passed {
						samplePasses++
					}
				}
				resultsCh <- sampleResult{
					idx: job.idx, results: results, attr: a,
					samplePassCount: samplePasses, repeats: len(runs),
				}
			}
		}()
	}

	// Feed jobs.
	go func() {
		for i := range samples {
			jobs <- sampleJob{idx: i, s: samples[i]}
		}
		close(jobs)
	}()

	// Collect.
	go func() {
		wg.Wait()
		close(resultsCh)
	}()

	perSample := map[string][]trajectory.Result{}
	attribs := map[string]*attribution.Attribution{}
	stepsMap := map[string][]trajectory.Step{}
	sampleStats := map[string]report.SampleStats{}
	var evalErrs []error
	for res := range resultsCh {
		if res.err != nil {
			evalErrs = append(evalErrs, res.err)
			continue
		}
		s := samples[res.idx]
		perSample[s.Name] = res.results
		stepsMap[s.Name] = s.EffectiveSteps()
		sampleStats[s.Name] = report.SampleStats{Repeats: res.repeats, PassCount: res.samplePassCount}
		if len(res.attr.KeyFailures) > 0 || res.attr.RootCause.Category != attribution.CauseUnknown {
			a := res.attr
			attribs[s.Name] = &a
		}
	}
	for _, err := range evalErrs {
		fmt.Fprintf(os.Stderr, "proctor: %v\n", err)
	}

	r := report.Build(*commit, perSample, attribs, stepsMap)
	report.FillMeta(&r, samples)
	report.FillSampleStats(&r, sampleStats)

	// Report usage.
	if calls, totalMS, inTok, outTok, cost := meter.Snapshot(); calls > 0 {
		r.Usage = &report.Usage{
			LLMCalls:     calls,
			InputTokens:  inTok,
			OutputTokens: outTok,
			TotalMS:      totalMS,
			TotalCost:    cost,
		}
		fmt.Fprintf(os.Stderr, "judge: %d LLM calls, %d in + %d out tokens, cost $%.4f\n",
			calls, inTok, outTok, cost)
	}

	var w *os.File
	if *out != "" && *out != "-" {
		f, err := os.Create(*out)
		if err != nil {
			return fmt.Errorf("create output: %w", err)
		}
		defer f.Close()
		w = f
	} else {
		w = os.Stdout
	}

	switch *format {
	case "json":
		err = r.WriteJSON(w)
	case "markdown", "md":
		err = r.WriteMarkdown(w)
	default:
		return fmt.Errorf("unknown format %q (json|markdown)", *format)
	}
	if err != nil {
		return err
	}

	if r.Failed {
		return fmt.Errorf("evaluation FAILED: %d/%d samples passed",
			passedCount(r), len(r.Samples))
	}
	if len(evalErrs) > 0 {
		return fmt.Errorf("%d sample(s) failed to evaluate", len(evalErrs))
	}
	fmt.Fprintf(os.Stderr, "ok: %d samples, %d metrics\n", len(r.Samples), len(metricSet))
	return nil
}

func runDiff(args []string) error {
	fs := flag.NewFlagSet("diff", flag.ExitOnError)
	base := fs.String("base", "", "base report JSON (V1)")
	current := fs.String("current", "", "current report JSON (V2)")
	out := fs.String("out", "", "output file (default stdout)")
	significantOnly := fs.Bool("significant-only", false, "only fail on statistically significant regressions")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *base == "" || *current == "" {
		return fmt.Errorf("--base and --current are required")
	}
	v1, err := report.LoadReport(*base)
	if err != nil {
		return fmt.Errorf("load base: %w", err)
	}
	v2, err := report.LoadReport(*current)
	if err != nil {
		return fmt.Errorf("load current: %w", err)
	}
	items := report.Diff(v1, v2)

	var w *os.File = os.Stdout
	if *out != "" && *out != "-" {
		f, err := os.Create(*out)
		if err != nil {
			return err
		}
		defer f.Close()
		w = f
	}

	fmt.Fprintf(w, "%-24s %-6s -> %-6s %-15s %-10s %-5s %s\n", "Sample", "V1", "V2", "Pass Rate", "Change", "Sig", "RC")
	fmt.Fprintln(w, "------------------------------------------------------------------------")
	for _, it := range items {
		fmt.Fprintf(w, "%-24s %-6s -> %-6s %-15s %-10s %-5v %v\n",
			it.Sample, it.From, it.To,
			fmt.Sprintf("%.0f%% -> %.0f%%", it.FromPassRate*100, it.ToPassRate*100),
			it.Change, it.Significant, it.RootCauseChanged)
	}

	// Summary counts.
	summary := report.SummarizeDiff(items)
	fmt.Fprintf(w, "\n%d regressed (%d significant), %d fixed, %d removed, %d added-and-failing\n",
		summary.Regressed, summary.SignificantRegressed, summary.Fixed, summary.Removed, summary.AddedFailed)
	failRegressed := summary.Regressed
	if *significantOnly {
		failRegressed = summary.SignificantRegressed
	}
	if failRegressed > 0 || summary.Removed > 0 || summary.AddedFailed > 0 {
		return fmt.Errorf("diff: %d regressed, %d removed, %d added-and-failing sample(s)",
			failRegressed, summary.Removed, summary.AddedFailed)
	}
	return nil
}

// runMigrate loads a report (migrating legacy schemas) and rewrites it in the
// current schema.
func runMigrate(args []string) error {
	fs := flag.NewFlagSet("migrate", flag.ExitOnError)
	reportPath := fs.String("report", "", "report JSON file, or a directory of .json reports")
	out := fs.String("out", "", "output file, or output directory when --report is a directory")
	format := fs.String("format", "json", "output format: json | markdown")
	recursive := fs.Bool("recursive", false, "recurse into subdirectories when --report is a directory")
	dryRun := fs.Bool("dry-run", false, "validate reports without writing output")
	workers := fs.Int("workers", 4, "parallel workers for directory migration")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *reportPath == "" {
		return fmt.Errorf("--report is required")
	}
	if *workers < 1 {
		return fmt.Errorf("--workers must be >= 1")
	}
	switch *format {
	case "json", "markdown", "md":
	default:
		return fmt.Errorf("unknown format %q (json|markdown)", *format)
	}

	info, err := os.Stat(*reportPath)
	if err != nil {
		return err
	}
	if info.IsDir() {
		if *out == "" || *out == "-" {
			return fmt.Errorf("--out must be a directory when --report is a directory")
		}
		if !*dryRun {
			if err := os.MkdirAll(*out, 0o755); err != nil {
				return err
			}
		}
		var jobs []migrateJob
		if *recursive {
			err := filepath.WalkDir(*reportPath, func(path string, d iofs.DirEntry, walkErr error) error {
				if walkErr != nil {
					return walkErr
				}
				if d.IsDir() || !strings.HasSuffix(strings.ToLower(d.Name()), ".json") {
					return nil
				}
				rel, err := filepath.Rel(*reportPath, path)
				if err != nil {
					return err
				}
				jobs = append(jobs, migrateJob{
					in:  path,
					out: filepath.Join(*out, migrateOutputName(rel, *format)),
				})
				return nil
			})
			if err != nil {
				return err
			}
		} else {
			entries, err := os.ReadDir(*reportPath)
			if err != nil {
				return err
			}
			for _, entry := range entries {
				if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".json") {
					continue
				}
				jobs = append(jobs, migrateJob{
					in:  filepath.Join(*reportPath, entry.Name()),
					out: filepath.Join(*out, migrateOutputName(entry.Name(), *format)),
				})
			}
		}
		migrated, failed := runMigrateJobs(jobs, *workers, *format, *dryRun)
		if failed > 0 {
			return fmt.Errorf("migrate: %d file(s) failed", failed)
		}
		fmt.Fprintf(os.Stderr, "migrate: %d report(s) -> %s\n", migrated, *out)
		return nil
	}
	return migrateReportFile(*reportPath, *out, *format, *dryRun)
}

type migrateJob struct {
	in  string
	out string
}

func runMigrateJobs(jobs []migrateJob, workers int, format string, dryRun bool) (migrated, failed int) {
	if len(jobs) == 0 {
		return 0, 0
	}
	if workers > len(jobs) {
		workers = len(jobs)
	}
	ch := make(chan migrateJob)
	var wg sync.WaitGroup
	var mu sync.Mutex
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for job := range ch {
				var err error
				if !dryRun {
					if mkErr := os.MkdirAll(filepath.Dir(job.out), 0o755); mkErr != nil {
						err = mkErr
					}
				}
				if err == nil {
					err = migrateReportFile(job.in, job.out, format, dryRun)
				}
				mu.Lock()
				if err != nil {
					failed++
					fmt.Fprintf(os.Stderr, "migrate: %s: %v\n", job.in, err)
				} else {
					migrated++
				}
				mu.Unlock()
			}
		}()
	}
	for _, job := range jobs {
		ch <- job
	}
	close(ch)
	wg.Wait()
	return migrated, failed
}

func migrateOutputName(name, format string) string {
	ext := ".json"
	if format == "markdown" || format == "md" {
		ext = ".md"
	}
	return strings.TrimSuffix(name, filepath.Ext(name)) + ext
}

func migrateReportFile(inPath, outPath, format string, dryRun bool) error {
	r, err := report.LoadReport(inPath)
	if err != nil {
		return fmt.Errorf("load report: %w", err)
	}
	if dryRun {
		fmt.Fprintf(os.Stderr, "migrate: %s (dry-run, schema %s)\n", inPath, report.Schema)
		return nil
	}
	var w *os.File = os.Stdout
	if outPath != "" && outPath != "-" {
		f, err := os.Create(outPath)
		if err != nil {
			return err
		}
		defer f.Close()
		w = f
	}
	switch format {
	case "json":
		if err := r.WriteJSON(w); err != nil {
			return err
		}
	case "markdown", "md":
		if err := r.WriteMarkdown(w); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "migrate: %s -> schema %s\n", inPath, report.Schema)
	return nil
}

func runGate(args []string) error {
	fs := flag.NewFlagSet("gate", flag.ExitOnError)
	current := fs.String("current", "", "current report JSON")
	config := fs.String("config", "", "gate config YAML/JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *current == "" {
		return fmt.Errorf("--current is required")
	}
	r, err := report.LoadReport(*current)
	if err != nil {
		return fmt.Errorf("load report: %w", err)
	}

	var g report.Gate
	if *config != "" {
		data, err := os.ReadFile(*config)
		if err != nil {
			return err
		}
		g, err = report.ParseGateConfig(data)
		if err != nil {
			return fmt.Errorf("parse gate config: %w", err)
		}
	} else {
		g = report.Gate{MinPassRate: 1.0}
	}

	passed, failures := g.Evaluate(r)
	if !passed {
		for _, f := range failures {
			fmt.Fprintln(os.Stderr, "gate:", f)
		}
		return fmt.Errorf("gate FAILED")
	}
	fmt.Fprintln(os.Stderr, "gate: PASS")
	return nil
}

func buildMetricSet(j judge.JudgeFunc) []metrics.Metric {
	ms := []metrics.Metric{
		metrics.Named("tool_correctness", agent.ToolCorrectness{}),
		metrics.Named("agent_loop_detection", agent.NewAgentLoopDetection()),
	}
	if j != nil {
		ms = append(ms,
			metrics.Named("argument_correctness", agent.ArgumentCorrectness{Judge: j, PassThreshold: 0.7}),
			metrics.Named("task_completion", agent.TaskCompletion{Judge: j, PassThreshold: 0.7}),
			metrics.Named("step_efficiency", agent.StepEfficiency{Judge: j, PassThreshold: 0.7}),
			metrics.Named("plan_quality", agent.PlanQuality{Judge: j, PassThreshold: 0.7}),
			metrics.Named("plan_adherence", agent.PlanAdherence{Judge: j, PassThreshold: 0.7}),
			metrics.Named("tool_use", agent.ToolUse{Judge: j, PassThreshold: 0.7}),
		)
	}
	return ms
}

func passedCount(r report.Report) int {
	n := 0
	for _, s := range r.Samples {
		if s.Passed {
			n++
		}
	}
	return n
}
