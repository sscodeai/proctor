package metrics

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/sscodeai/proctor/trajectory"
)

type seqMetric struct {
	results []trajectory.Result
	calls   int
	failAt  int
}

func (m *seqMetric) Name() string { return "seq" }

func (m *seqMetric) Evaluate(ctx context.Context, s trajectory.Sample) (trajectory.Result, error) {
	if m.failAt > 0 && m.calls == m.failAt {
		m.calls++
		return trajectory.Result{}, errors.New("boom")
	}
	r := m.results[m.calls%len(m.results)]
	m.calls++
	return r, nil
}

func TestAggregateRunsMajorityAndStats(t *testing.T) {
	m := &seqMetric{results: []trajectory.Result{
		{Metric: "seq", Passed: true, Score: 1, Reason: "ok", StepIdx: -1},
		{Metric: "seq", Passed: false, Score: 0, Reason: "bad", StepIdx: 2, Located: true},
		{Metric: "seq", Passed: true, Score: 1, Reason: "ok", StepIdx: -1},
	}}
	runs, err := RunRepeats(context.Background(), trajectory.Sample{}, []Metric{m}, 3)
	if err != nil {
		t.Fatal(err)
	}
	out := AggregateRuns(runs)
	if len(out) != 1 {
		t.Fatalf("got %d results", len(out))
	}
	r := out[0]
	if !r.Passed || r.PassCount != 2 || r.PassRate != 2.0/3.0 {
		t.Errorf("majority stats: %+v", r)
	}
	if math.Abs(r.Score-2.0/3.0) > 1e-9 {
		t.Errorf("mean score: %.6f", r.Score)
	}
	if r.StepIdx != 2 || !r.Located {
		t.Errorf("failure location: %+v", r)
	}
	if !strings.Contains(r.Reason, "2/3 repeats passed") {
		t.Errorf("reason: %q", r.Reason)
	}
}

func TestAggregateRunsSkipAndEmpty(t *testing.T) {
	if got := AggregateRuns(nil); got != nil {
		t.Errorf("empty aggregate: %+v", got)
	}
	runs := [][]trajectory.Result{{
		{Metric: "m", Passed: true, Score: 1, Skipped: true, StepIdx: -1},
	}}
	out := AggregateRuns(runs)
	if len(out) != 1 || !out[0].Skipped || !out[0].Passed {
		t.Errorf("skip aggregate: %+v", out)
	}
}

func TestRunRepeatsError(t *testing.T) {
	m := &seqMetric{results: []trajectory.Result{{Metric: "seq", Passed: true, Score: 1}}, failAt: 1}
	if _, err := RunRepeats(context.Background(), trajectory.Sample{}, []Metric{m}, 3); err == nil {
		t.Fatal("expected error")
	}
}
