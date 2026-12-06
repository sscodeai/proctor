package report

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
)

// DiffItem is one sample's status change between V1 and V2.
type DiffItem struct {
	Sample           string  `json:"sample"`
	From             string  `json:"from"` // "PASS" | "FAIL"
	To               string  `json:"to"`
	Change           string  `json:"change"` // regressed | fixed | unchanged | added | removed
	FromPassRate     float64 `json:"from_pass_rate,omitempty"`
	ToPassRate       float64 `json:"to_pass_rate,omitempty"`
	PassRateDelta    float64 `json:"pass_rate_delta,omitempty"`
	Significant      bool    `json:"significant,omitempty"`
	FromRootCause    string  `json:"from_root_cause,omitempty"`
	ToRootCause      string  `json:"to_root_cause,omitempty"`
	RootCauseChanged bool    `json:"root_cause_changed,omitempty"`
}

// DiffSummary is the machine-readable result of comparing two reports.
type DiffSummary struct {
	Items                []DiffItem `json:"items"`
	Regressed            int        `json:"regressed"`
	SignificantRegressed int        `json:"significant_regressed"`
	Fixed                int        `json:"fixed"`
	Removed              int        `json:"removed"`
	Added                int        `json:"added"`
	AddedFailed          int        `json:"added_failed"`
}

// SummarizeDiff classifies and counts diff items.
func SummarizeDiff(items []DiffItem) DiffSummary {
	s := DiffSummary{Items: items}
	for _, it := range items {
		switch {
		case it.Change == "regressed":
			s.Regressed++
			if it.Significant {
				s.SignificantRegressed++
			}
		case it.Change == "fixed":
			s.Fixed++
		case it.Change == "removed":
			s.Removed++
		case it.Change == "added":
			s.Added++
			if it.To == "FAIL" {
				s.AddedFailed++
			}
		}
	}
	return s
}

// Diff compares two reports and classifies per-sample changes.
func Diff(v1, v2 *Report) []DiffItem {
	fromName := map[string]SampleReport{}
	for _, s := range v1.Samples {
		fromName[s.Sample] = s
	}
	toName := map[string]SampleReport{}
	for _, s := range v2.Samples {
		toName[s.Sample] = s
	}
	names := map[string]bool{}
	for n := range fromName {
		names[n] = true
	}
	for n := range toName {
		names[n] = true
	}
	ordered := make([]string, 0, len(names))
	for n := range names {
		ordered = append(ordered, n)
	}
	sort.Strings(ordered)

	var out []DiffItem
	for _, name := range ordered {
		s1, in1 := fromName[name]
		s2, in2 := toName[name]
		switch {
		case !in2:
			out = append(out, DiffItem{Sample: name, From: status(s1.Passed), To: "-", Change: "removed"})
		case !in1:
			out = append(out, DiffItem{Sample: name, From: "-", To: status(s2.Passed), Change: "added"})
		default:
			change := "unchanged"
			if s1.Passed != s2.Passed {
				if s2.Passed {
					change = "fixed"
				} else {
					change = "regressed"
				}
			}
			fromRC, toRC := "", ""
			if s1.Attribution != nil {
				fromRC = string(s1.Attribution.RootCause.Category)
			}
			if s2.Attribution != nil {
				toRC = string(s2.Attribution.RootCause.Category)
			}
			fromX, fromN := samplePassStats(s1)
			toX, toN := samplePassStats(s2)
			fromRate := float64(fromX) / float64(fromN)
			toRate := float64(toX) / float64(toN)
			sig := change != "unchanged" && significantRateChange(fromX, fromN, toX, toN)
			out = append(out, DiffItem{
				Sample: name, From: status(s1.Passed), To: status(s2.Passed),
				Change:       change,
				FromPassRate: fromRate, ToPassRate: toRate,
				PassRateDelta: toRate - fromRate,
				Significant:   sig,
				FromRootCause: fromRC, ToRootCause: toRC,
				RootCauseChanged: fromRC != "" && toRC != "" && fromRC != toRC,
			})
		}
	}
	return out
}

// Gate is a CI gate definition.
type Gate struct {
	Metrics     []string           `json:"metrics,omitempty"`    // must all pass; empty = all
	MinScores   map[string]float64 `json:"min_scores,omitempty"` // per-metric minimum score
	MinPassRate float64            `json:"min_pass_rate"`        // global pass rate floor
}

// Evaluate returns whether the report passes the gate, plus failure reasons.
func (g Gate) Evaluate(r *Report) (bool, []string) {
	var failures []string
	// Global pass rate.
	passedSamples := 0
	for _, s := range r.Samples {
		if s.Passed {
			passedSamples++
		}
	}
	rate := 0.0
	if len(r.Samples) > 0 {
		rate = float64(passedSamples) / float64(len(r.Samples))
	}
	if rate < g.MinPassRate {
		failures = append(failures, fmt.Sprintf("pass rate %.0f%% < min %.0f%%", rate*100, g.MinPassRate*100))
	}

	byMetric := map[string]MetricSummary{}
	for _, ms := range r.Summary {
		byMetric[ms.Metric] = ms
	}

	// Metrics explicitly listed must exist and pass every sample.
	for _, name := range g.Metrics {
		ms, ok := byMetric[name]
		if !ok {
			failures = append(failures, fmt.Sprintf("%s missing from report", name))
			continue
		}
		if ms.PassRate < 1.0 {
			failures = append(failures, fmt.Sprintf("%s pass rate %.0f%%", ms.Metric, ms.PassRate*100))
		}
	}

	// Per-metric minimum mean scores are independent of the Metrics list.
	for name, min := range g.MinScores {
		ms, ok := byMetric[name]
		if !ok {
			failures = append(failures, fmt.Sprintf("%s missing from report (min score %.2f)", name, min))
			continue
		}
		if ms.MeanScore < min {
			failures = append(failures, fmt.Sprintf("%s mean score %.2f < %.2f", ms.Metric, ms.MeanScore, min))
		}
	}
	return len(failures) == 0, failures
}

// LoadReport reads a report JSON file.
func LoadReport(path string) (*Report, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var r Report
	if err := json.Unmarshal(data, &r); err != nil {
		return nil, err
	}
	switch r.Schema {
	case Schema, SchemaV0, "":
		r.Schema = Schema
		normalizeReport(&r)
	default:
		return nil, fmt.Errorf("unexpected report schema %q (want %q)", r.Schema, Schema)
	}
	if err := validateSampleNames(&r); err != nil {
		return nil, err
	}
	return &r, nil
}

func validateSampleNames(r *Report) error {
	seen := map[string]bool{}
	for _, s := range r.Samples {
		if s.Sample == "" {
			continue
		}
		if seen[s.Sample] {
			return fmt.Errorf("duplicate sample name %q in report", s.Sample)
		}
		seen[s.Sample] = true
	}
	return nil
}

func status(passed bool) string {
	if passed {
		return "PASS"
	}
	return "FAIL"
}

func samplePassStats(s SampleReport) (passed, total int) {
	if s.Repeats > 0 {
		return s.PassCount, s.Repeats
	}
	if s.Passed {
		return 1, 1
	}
	return 0, 1
}

// significantRateChange uses a two-proportion z-test at roughly 95%
// confidence. With fewer than two runs per side we cannot estimate variance,
// so a status change is treated as significant for compatibility.
func significantRateChange(x1, n1, x2, n2 int) bool {
	p1 := float64(x1) / float64(n1)
	p2 := float64(x2) / float64(n2)
	if n1 < 2 || n2 < 2 {
		return p1 != p2
	}
	pooled := float64(x1+x2) / float64(n1+n2)
	se := math.Sqrt(pooled * (1 - pooled) * (1/float64(n1) + 1/float64(n2)))
	if se == 0 {
		return p1 != p2
	}
	z := math.Abs(p2-p1) / se
	return z >= 1.96
}
