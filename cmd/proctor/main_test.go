package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/sscodeai/proctor/metrics/judge"
	"github.com/sscodeai/proctor/report"
)

const testDataset = `{
  "samples": [
    {
      "name": "ok",
      "input": "find user",
      "expected_tools": ["get_user"],
      "steps": [
        {"index": 0, "kind": "tool_call", "tool_call": {"name": "get_user"}}
      ]
    },
    {
      "name": "wrong",
      "input": "find user",
      "expected_tools": ["get_user"],
      "steps": [
        {"index": 0, "kind": "tool_call", "tool_call": {"name": "delete_user"}}
      ]
    }
  ]
}`

func TestEvalDiffGateIntegration(t *testing.T) {
	dir := t.TempDir()
	ds := filepath.Join(dir, "data.json")
	reportPath := filepath.Join(dir, "report.json")
	if err := os.WriteFile(ds, []byte(testDataset), 0o644); err != nil {
		t.Fatal(err)
	}

	// The dataset intentionally contains a failing sample, so eval returns an
	// error after writing the report.
	if err := runEval([]string{"--dataset", ds, "--out", reportPath, "--format", "json"}); err == nil {
		t.Fatal("expected eval to report a failed sample")
	}
	if _, err := os.Stat(reportPath); err != nil {
		t.Fatalf("report not written: %v", err)
	}

	// Diff a report against itself: no regression.
	if err := runDiff([]string{"--base", reportPath, "--current", reportPath}); err != nil {
		t.Errorf("self diff should pass: %v", err)
	}

	// A gate with an explicit zero pass-rate floor should pass.
	gatePath := filepath.Join(dir, "gate.json")
	if err := os.WriteFile(gatePath, []byte(`{"min_pass_rate":0}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runGate([]string{"--current", reportPath, "--config", gatePath}); err != nil {
		t.Errorf("gate should pass: %v", err)
	}
}

func TestEvalRejectsDuplicateSampleNames(t *testing.T) {
	dir := t.TempDir()
	ds := filepath.Join(dir, "dup.json")
	data := `{"samples":[{"name":"same","steps":[]},{"name":"same","steps":[]}]}`
	if err := os.WriteFile(ds, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	err := runEval([]string{"--dataset", ds, "--format", "json"})
	if err == nil || !strings.Contains(err.Error(), "duplicate sample name") {
		t.Fatalf("expected duplicate-name error, got %v", err)
	}
}

func TestValidateTLS(t *testing.T) {
	if err := validateTLS("", ""); err != nil {
		t.Errorf("empty TLS config should be valid: %v", err)
	}
	if err := validateTLS("cert.pem", ""); err == nil {
		t.Error("cert without key should fail")
	}
	if err := validateTLS("", "key.pem"); err == nil {
		t.Error("key without cert should fail")
	}
	if err := validateTLS("cert.pem", "key.pem"); err != nil {
		t.Errorf("cert+key should be valid: %v", err)
	}
}

func TestLoadDatasetStdin(t *testing.T) {
	old := os.Stdin
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdin = r
	defer func() {
		os.Stdin = old
		r.Close()
	}()
	go func() {
		_, _ = w.WriteString(`{"samples":[{"name":"stdin_sample"}]}`)
		w.Close()
	}()
	samples, err := loadDataset("-")
	if err != nil {
		t.Fatal(err)
	}
	if len(samples) != 1 || samples[0].Name != "stdin_sample" {
		t.Errorf("unexpected stdin samples: %+v", samples)
	}
}

func TestLoadDatasetStdinJSONL(t *testing.T) {
	old := os.Stdin
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdin = r
	defer func() {
		os.Stdin = old
		r.Close()
	}()
	go func() {
		_, _ = w.WriteString("{\"name\":\"a\"}\n{\"name\":\"b\"}\n")
		w.Close()
	}()
	samples, err := loadDataset("-")
	if err != nil {
		t.Fatal(err)
	}
	if len(samples) != 2 || samples[0].Name != "a" || samples[1].Name != "b" {
		t.Errorf("unexpected JSONL stdin samples: %+v", samples)
	}
}

func TestMigrateCommand(t *testing.T) {
	dir := t.TempDir()
	legacy := filepath.Join(dir, "legacy.json")
	out := filepath.Join(dir, "v1.json")
	data := `{"samples":[{"sample":"s","results":[{"metric":"tool_correctness","passed":true,"score":1,"step_idx":-1}]}],"summary":[]}`
	if err := os.WriteFile(legacy, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runMigrate([]string{"--report", legacy, "--out", out}); err != nil {
		t.Fatal(err)
	}
	r, err := report.LoadReport(out)
	if err != nil {
		t.Fatal(err)
	}
	if r.Schema != report.Schema {
		t.Errorf("schema: %s", r.Schema)
	}
}

func TestMigrateDirectory(t *testing.T) {
	dir := t.TempDir()
	inDir := filepath.Join(dir, "in")
	outDir := filepath.Join(dir, "out")
	if err := os.MkdirAll(inDir, 0o755); err != nil {
		t.Fatal(err)
	}
	legacy := `{"samples":[{"sample":"s","results":[{"metric":"tool_correctness","passed":true,"score":1,"step_idx":-1}]}],"summary":[]}`
	for _, name := range []string{"a.json", "b.json"} {
		if err := os.WriteFile(filepath.Join(inDir, name), []byte(legacy), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(inDir, "ignore.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runMigrate([]string{"--report", inDir, "--out", outDir}); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a.json", "b.json"} {
		r, err := report.LoadReport(filepath.Join(outDir, name))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if r.Schema != report.Schema {
			t.Errorf("%s schema: %s", name, r.Schema)
		}
	}
	if _, err := os.Stat(filepath.Join(outDir, "ignore.txt")); !os.IsNotExist(err) {
		t.Errorf("non-JSON file should be skipped")
	}
}

func TestMigrateDryRun(t *testing.T) {
	dir := t.TempDir()
	legacy := filepath.Join(dir, "legacy.json")
	out := filepath.Join(dir, "out.json")
	data := `{"samples":[{"sample":"s","results":[{"metric":"tool_correctness","passed":true,"score":1,"step_idx":-1}]}],"summary":[]}`
	if err := os.WriteFile(legacy, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runMigrate([]string{"--report", legacy, "--out", out, "--dry-run"}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Errorf("dry-run must not write %s", out)
	}
}

func TestMigrateDirectoryRecursive(t *testing.T) {
	dir := t.TempDir()
	inDir := filepath.Join(dir, "in")
	outDir := filepath.Join(dir, "out")
	nested := filepath.Join(inDir, "nested")
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatal(err)
	}
	legacy := `{"samples":[{"sample":"s","results":[{"metric":"tool_correctness","passed":true,"score":1,"step_idx":-1}]}],"summary":[]}`
	if err := os.WriteFile(filepath.Join(inDir, "a.json"), []byte(legacy), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(nested, "b.json"), []byte(legacy), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runMigrate([]string{"--report", inDir, "--out", outDir, "--recursive"}); err != nil {
		t.Fatal(err)
	}
	for _, rel := range []string{"a.json", filepath.Join("nested", "b.json")} {
		if _, err := report.LoadReport(filepath.Join(outDir, rel)); err != nil {
			t.Errorf("%s: %v", rel, err)
		}
	}
}

func TestRunMigrateJobs(t *testing.T) {
	dir := t.TempDir()
	inDir := filepath.Join(dir, "in")
	outDir := filepath.Join(dir, "out")
	if err := os.MkdirAll(inDir, 0o755); err != nil {
		t.Fatal(err)
	}
	legacy := `{"samples":[{"sample":"s","results":[{"metric":"tool_correctness","passed":true,"score":1,"step_idx":-1}]}],"summary":[]}`
	var jobs []migrateJob
	for i := 0; i < 8; i++ {
		name := fmt.Sprintf("r%d.json", i)
		in := filepath.Join(inDir, name)
		if err := os.WriteFile(in, []byte(legacy), 0o644); err != nil {
			t.Fatal(err)
		}
		jobs = append(jobs, migrateJob{in: in, out: filepath.Join(outDir, name)})
	}

	migrated, failed := runMigrateJobs(jobs, 4, "json", false)
	if migrated != len(jobs) || failed != 0 {
		t.Fatalf("migrated=%d failed=%d", migrated, failed)
	}
	for _, job := range jobs {
		if _, err := report.LoadReport(job.out); err != nil {
			t.Errorf("%s: %v", job.out, err)
		}
	}
}

func TestRunMigrateJobsDryRunAndFailure(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "in.json")
	out := filepath.Join(dir, "out.json")
	legacy := `{"samples":[{"sample":"s","results":[{"metric":"tool_correctness","passed":true,"score":1,"step_idx":-1}]}],"summary":[]}`
	if err := os.WriteFile(in, []byte(legacy), 0o644); err != nil {
		t.Fatal(err)
	}
	migrated, failed := runMigrateJobs([]migrateJob{{in: in, out: out}}, 2, "json", true)
	if migrated != 1 || failed != 0 {
		t.Errorf("dry run: migrated=%d failed=%d", migrated, failed)
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Errorf("dry run wrote %s", out)
	}

	migrated, failed = runMigrateJobs([]migrateJob{{in: filepath.Join(dir, "missing.json"), out: out}}, 1, "json", false)
	if migrated != 0 || failed != 1 {
		t.Errorf("missing input: migrated=%d failed=%d", migrated, failed)
	}
}

func TestMigrateRejectsZeroWorkers(t *testing.T) {
	if err := runMigrate([]string{"--report", "x", "--workers", "0"}); err == nil {
		t.Fatal("expected --workers=0 error")
	}
}

func TestNormalizeModels(t *testing.T) {
	got := normalizeModels([]string{"a,b", " b ", "c,", ""})
	want := []string{"a", "b", "c"}
	if len(got) != len(want) {
		t.Fatalf("got %v want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("got %v want %v", got, want)
			break
		}
	}
}

func TestBuildJudgeJury(t *testing.T) {
	var calls int32
	seenModels := map[string]bool{}
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&calls, 1)
		var req struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		seenModels[req.Model] = true
		mu.Unlock()
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"{\"passed\":true,\"score\":1,\"reason\":\"ok\"}"}}]}`))
	}))
	defer srv.Close()
	t.Setenv("LLM_BASE_URL", srv.URL)
	t.Setenv("LLM_API_KEY", "k")

	j, err := buildJudge(true, "", 0, &judge.Meter{}, []string{"m1,m2"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := j(context.Background(), "prompt"); err != nil {
		t.Fatal(err)
	}
	if calls != 2 {
		t.Errorf("expected 2 jury calls, got %d", calls)
	}
	if !seenModels["m1"] || !seenModels["m2"] {
		t.Errorf("expected both models, got %v", seenModels)
	}
}

func TestParseJuryConfigYAML(t *testing.T) {
	yaml := `judges:
  - model: m1
    base_url: http://a
    api_key_env: K1
    input_price_per_mtok: 0.5
  - model: m2
    base_url: "http://b"
    api_key_file: /tmp/key
`
	cfg, err := parseJuryConfig([]byte(yaml))
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Judges) != 2 {
		t.Fatalf("judges: %+v", cfg.Judges)
	}
	if cfg.Judges[0].Model != "m1" || cfg.Judges[0].InputPricePerMTok != 0.5 {
		t.Errorf("first judge: %+v", cfg.Judges[0])
	}
	if cfg.Judges[1].BaseURL != "http://b" || cfg.Judges[1].APIKeyFile != "/tmp/key" {
		t.Errorf("second judge: %+v", cfg.Judges[1])
	}
}

func TestParseJuryConfigYAMLRejectsUnknownField(t *testing.T) {
	if _, err := parseJuryConfig([]byte("judges:\n  - model: m\n    nope: x\n")); err == nil {
		t.Fatal("expected unknown field error")
	}
}

func TestBuildJudgeFromConfig(t *testing.T) {
	mkServer := func(counter *int32) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(counter, 1)
			_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"{\"passed\":true,\"score\":1,\"reason\":\"ok\"}"}}]}`))
		}))
	}
	var c1, c2 int32
	s1 := mkServer(&c1)
	defer s1.Close()
	s2 := mkServer(&c2)
	defer s2.Close()

	dir := t.TempDir()
	keyPath := filepath.Join(dir, "key2.txt")
	if err := os.WriteFile(keyPath, []byte("k2\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := fmt.Sprintf(`{"judges":[
		{"model":"m1","base_url":%q,"api_key":"k1"},
		{"model":"m2","base_url":%q,"api_key_file":%q}
	]}`, s1.URL, s2.URL, keyPath)
	path := filepath.Join(dir, "jury.json")
	if err := os.WriteFile(path, []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	j, err := buildJudgeFromConfig(path, "", 0, &judge.Meter{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := j(context.Background(), "prompt"); err != nil {
		t.Fatal(err)
	}
	if c1 != 1 || c2 != 1 {
		t.Errorf("expected one call per endpoint, got c1=%d c2=%d", c1, c2)
	}
}

func TestEvalWritesPartialReportOnSampleError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		prompt := ""
		if len(req.Messages) > 0 {
			prompt = req.Messages[len(req.Messages)-1].Content
		}
		content := `{"passed":true,"score":1,"reason":"ok"}`
		if strings.Contains(prompt, "Task: bad") {
			content = "not json"
		} else if strings.Contains(prompt, "verdicts") {
			content = `{"verdicts":[{"step_index":0,"verdict":"yes","reason":"ok"}]}`
		} else if strings.Contains(prompt, "tool_selection") {
			content = `{"tool_selection":{"passed":true,"score":1,"reason":"ok"},"argument_correctness":{"passed":true,"score":1,"reason":"ok"}}`
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "stop",
				"message":       map[string]any{"content": content},
			}},
		})
	}))
	defer srv.Close()
	t.Setenv("LLM_BASE_URL", srv.URL)
	t.Setenv("LLM_API_KEY", "k")
	t.Setenv("LLM_MODEL", "m")

	dir := t.TempDir()
	ds := filepath.Join(dir, "data.json")
	reportPath := filepath.Join(dir, "report.json")
	data := `{"samples":[
		{"name":"good","input":"good","expected_tools":["get_user"],"steps":[{"index":0,"kind":"tool_call","tool_call":{"name":"get_user"}}]},
		{"name":"bad","input":"bad","expected_tools":["get_user"],"steps":[{"index":0,"kind":"tool_call","tool_call":{"name":"get_user"}}]}
	]}`
	if err := os.WriteFile(ds, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	err := runEval([]string{"--dataset", ds, "--out", reportPath, "--format", "json", "--judge", "--no-cache", "--parallel", "1"})
	if err == nil || !strings.Contains(err.Error(), "failed to evaluate") {
		t.Fatalf("expected partial-evaluation error, got %v", err)
	}
	rep, err := report.LoadReport(reportPath)
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Samples) != 1 || rep.Samples[0].Sample != "good" {
		t.Errorf("expected only the successful sample in report, got %+v", rep.Samples)
	}
}
