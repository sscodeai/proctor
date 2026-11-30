package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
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
