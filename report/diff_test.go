package report

import (
	"math"
	"os"
	"testing"

	"github.com/sscodeai/proctor/attribution"
	"github.com/sscodeai/proctor/trajectory"
)

func TestDiffRemovedAndAdded(t *testing.T) {
	v1 := &Report{Samples: []SampleReport{{Sample: "kept", Passed: true}, {Sample: "removed", Passed: false}}}
	v2 := &Report{Samples: []SampleReport{{Sample: "kept", Passed: true}, {Sample: "added_fail", Passed: false}}}
	items := Diff(v1, v2)

	byName := map[string]DiffItem{}
	for _, it := range items {
		byName[it.Sample] = it
	}
	if it, ok := byName["removed"]; !ok || it.Change != "removed" {
		t.Errorf("expected removed item, got %+v", items)
	}
	if it, ok := byName["added_fail"]; !ok || it.Change != "added" || it.To != "FAIL" {
		t.Errorf("expected added failing item, got %+v", items)
	}
}

func TestDiffSignificance(t *testing.T) {
	base := &Report{Samples: []SampleReport{{Sample: "s", Passed: true, Repeats: 10, PassCount: 8, PassRate: 0.8}}}
	current := &Report{Samples: []SampleReport{{Sample: "s", Passed: false, Repeats: 10, PassCount: 2, PassRate: 0.2}}}
	items := Diff(base, current)
	if len(items) != 1 || items[0].Change != "regressed" || !items[0].Significant {
		t.Fatalf("expected significant regression: %+v", items)
	}
	if math.Abs(items[0].PassRateDelta-(-0.6)) > 1e-9 {
		t.Errorf("delta: %f", items[0].PassRateDelta)
	}

	current.Samples[0].PassCount = 5
	current.Samples[0].PassRate = 0.5
	items = Diff(base, current)
	if len(items) != 1 || items[0].Change != "regressed" || items[0].Significant {
		t.Errorf("expected non-significant regression: %+v", items)
	}

	// Single-run reports cannot estimate variance; a status change is
	// treated as significant for backward compatibility.
	items = Diff(
		&Report{Samples: []SampleReport{{Sample: "s", Passed: true}}},
		&Report{Samples: []SampleReport{{Sample: "s", Passed: false}}},
	)
	if len(items) != 1 || !items[0].Significant {
		t.Errorf("expected single-run change to be significant: %+v", items)
	}
}

func TestSummarizeDiff(t *testing.T) {
	s := SummarizeDiff([]DiffItem{
		{Sample: "a", Change: "regressed", To: "FAIL", Significant: true},
		{Sample: "b", Change: "fixed", To: "PASS"},
		{Sample: "c", Change: "removed"},
		{Sample: "d", Change: "added", To: "FAIL"},
	})
	if s.Regressed != 1 || s.SignificantRegressed != 1 || s.Fixed != 1 || s.Removed != 1 || s.Added != 1 || s.AddedFailed != 1 {
		t.Errorf("unexpected summary: %+v", s)
	}
}

func TestFillMeta(t *testing.T) {
	r := &Report{Samples: []SampleReport{{Sample: "s1"}}}
	samples := []trajectory.Sample{{
		Name: "s1", Input: "find order", Expected: "orders",
		Meta: map[string]string{"owner": "qa"},
	}}
	FillMeta(r, samples)
	if r.Samples[0].Meta["input"] != "find order" {
		t.Errorf("input meta missing: %+v", r.Samples[0].Meta)
	}
	if r.Samples[0].Meta["owner"] != "qa" {
		t.Errorf("custom meta missing: %+v", r.Samples[0].Meta)
	}
}

func TestDiffRootCauseChange(t *testing.T) {
	attr := func(c attribution.RootCauseCategory) *attribution.Attribution {
		return &attribution.Attribution{RootCause: attribution.RootCause{Category: c}}
	}
	v1 := &Report{Samples: []SampleReport{{Sample: "s", Passed: false, Attribution: attr(attribution.CauseWrongTool)}}}
	v2 := &Report{Samples: []SampleReport{{Sample: "s", Passed: false, Attribution: attr(attribution.CauseMissingStep)}}}
	items := Diff(v1, v2)
	if len(items) != 1 || !items[0].RootCauseChanged {
		t.Errorf("expected root cause change, got %+v", items)
	}
	if items[0].FromRootCause != string(attribution.CauseWrongTool) ||
		items[0].ToRootCause != string(attribution.CauseMissingStep) {
		t.Errorf("root cause fields: %+v", items[0])
	}
}

func TestLoadReportRejectsUnknownSchema(t *testing.T) {
	path := t.TempDir() + "/report.json"
	if err := os.WriteFile(path, []byte(`{"schema":"other/v9","samples":[],"summary":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadReport(path); err == nil {
		t.Fatal("expected schema validation error")
	}
}

func TestLoadReportRejectsDuplicateSamples(t *testing.T) {
	path := t.TempDir() + "/dup.json"
	data := `{"schema":"proctor-report/v1","samples":[{"sample":"s"},{"sample":"s"}]}`
	if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadReport(path); err == nil {
		t.Fatal("expected duplicate sample error")
	}
}

func TestLoadReportMigratesLegacySchema(t *testing.T) {
	path := t.TempDir() + "/legacy.json"
	legacy := `{"samples":[{"sample":"s","results":[{"metric":"tool_correctness","passed":false,"score":0.3,"step_idx":-1}]}],"summary":[]}`
	if err := os.WriteFile(path, []byte(legacy), 0o644); err != nil {
		t.Fatal(err)
	}
	r, err := LoadReport(path)
	if err != nil {
		t.Fatal(err)
	}
	if r.Schema != Schema {
		t.Errorf("schema not migrated: %s", r.Schema)
	}
	if len(r.Summary) != 1 || r.Summary[0].Total != 1 {
		t.Errorf("summary not recomputed: %+v", r.Summary)
	}
	if !r.Failed || len(r.Samples) != 1 || r.Samples[0].Passed {
		t.Errorf("legacy pass state not recomputed: %+v", r)
	}
}
