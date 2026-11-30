package report

import (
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
