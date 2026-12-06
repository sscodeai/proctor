package ingest

import (
	"fmt"

	"github.com/sscodeai/proctor/trajectory"
)

// ValidateSample checks one sample for structural errors.
func ValidateSample(s trajectory.Sample) error {
	if s.Name == "" {
		return fmt.Errorf("sample has no name")
	}
	seenSteps := map[int]bool{}
	for i, st := range s.Steps {
		if st.Index < 0 {
			return fmt.Errorf("%s: step[%d] has negative index %d", s.Name, i, st.Index)
		}
		if seenSteps[st.Index] {
			return fmt.Errorf("%s: duplicate step index %d", s.Name, st.Index)
		}
		seenSteps[st.Index] = true
		switch st.Kind {
		case trajectory.StepReasoning, trajectory.StepObservation:
		case trajectory.StepToolCall:
			if st.ToolCall == nil {
				return fmt.Errorf("%s: tool_call step %d has no tool_call", s.Name, st.Index)
			}
			if st.ToolCall.Name == "" {
				return fmt.Errorf("%s: tool_call step %d has empty name", s.Name, st.Index)
			}
		default:
			return fmt.Errorf("%s: step %d has invalid kind %q", s.Name, st.Index, st.Kind)
		}
	}
	for i, turn := range s.Turns {
		if turn.Role != "user" && turn.Role != "assistant" {
			return fmt.Errorf("%s: turn[%d] has invalid role %q", s.Name, i, turn.Role)
		}
	}
	for metric, v := range s.Labels {
		if v < 0 || v > 1 {
			return fmt.Errorf("%s: label %q=%g is outside 0..1", s.Name, metric, v)
		}
	}
	return nil
}

// ValidateSamples checks all samples and rejects duplicate names.
func ValidateSamples(samples []trajectory.Sample) error {
	seen := map[string]bool{}
	for _, s := range samples {
		if err := ValidateSample(s); err != nil {
			return err
		}
		if seen[s.Name] {
			return fmt.Errorf("duplicate sample name %q", s.Name)
		}
		seen[s.Name] = true
	}
	return nil
}
