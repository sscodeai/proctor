package ingest

import (
	"testing"

	"github.com/sscodeai/proctor/trajectory"
)

func TestValidateSamples(t *testing.T) {
	good := trajectory.Sample{
		Name: "s",
		Steps: []trajectory.Step{
			{Index: 0, Kind: trajectory.StepReasoning, Text: "think"},
			{Index: 1, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "search"}},
			{Index: 2, Kind: trajectory.StepObservation, Text: "ok"},
		},
		Turns:  []trajectory.Turn{{Role: "user", Content: "hi"}},
		Labels: map[string]float64{"tool_correctness": 1},
	}
	if err := ValidateSamples([]trajectory.Sample{good}); err != nil {
		t.Fatal(err)
	}

	bad := []struct {
		name string
		s    trajectory.Sample
	}{
		{"missing name", trajectory.Sample{}},
		{"duplicate step", trajectory.Sample{Name: "s", Steps: []trajectory.Step{
			{Index: 0, Kind: trajectory.StepReasoning},
			{Index: 0, Kind: trajectory.StepObservation},
		}}},
		{"nil tool call", trajectory.Sample{Name: "s", Steps: []trajectory.Step{
			{Index: 0, Kind: trajectory.StepToolCall},
		}}},
		{"bad kind", trajectory.Sample{Name: "s", Steps: []trajectory.Step{
			{Index: 0, Kind: "bogus"},
		}}},
		{"bad label", trajectory.Sample{Name: "s", Labels: map[string]float64{"m": 2}}},
		{"bad turn", trajectory.Sample{Name: "s", Turns: []trajectory.Turn{{Role: "system"}}}},
	}
	for _, tc := range bad {
		if err := ValidateSamples([]trajectory.Sample{tc.s}); err == nil {
			t.Errorf("%s: expected error", tc.name)
		}
	}

	if err := ValidateSamples([]trajectory.Sample{good, good}); err == nil {
		t.Error("expected duplicate sample error")
	}
}
