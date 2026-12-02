package trajectory

import "testing"

func TestEffectiveStepsFromTurns(t *testing.T) {
	s := Sample{
		Turns: []Turn{
			{Role: "user", Content: "find order"},
			{Role: "assistant", Content: "looking", ToolCalls: []ToolCall{{Name: "get_order"}}},
			{Role: "assistant", Content: "done"},
		},
	}
	steps := s.EffectiveSteps()
	if len(steps) != 4 {
		t.Fatalf("expected 4 synthesized steps, got %d: %+v", len(steps), steps)
	}
	if steps[1].Kind != StepToolCall || steps[1].ToolCall == nil || steps[1].ToolCall.Name != "get_order" {
		t.Errorf("expected tool call at step 1, got %+v", steps[1])
	}
	if got := s.AllToolCalls(); len(got) != 1 || got[0].Name != "get_order" {
		t.Errorf("AllToolCalls from turns: %+v", got)
	}
}

func TestEffectiveStepsFromToolCalls(t *testing.T) {
	s := Sample{ToolCalls: []ToolCall{{Name: "a"}, {Name: "b"}}}
	steps := s.EffectiveSteps()
	if len(steps) != 2 || steps[0].Index != 0 || steps[1].Index != 1 {
		t.Fatalf("unexpected synthesized steps: %+v", steps)
	}
	if got := s.AllToolCalls(); len(got) != 2 || got[1].Name != "b" {
		t.Errorf("AllToolCalls: %+v", got)
	}
}

func TestAllToolCallsPrefersSteps(t *testing.T) {
	// Ingest adapters populate both Steps and ToolCalls with the same calls;
	// merging would double-count.
	s := Sample{
		Steps:     []Step{{Index: 0, Kind: StepToolCall, ToolCall: &ToolCall{Name: "a"}}},
		ToolCalls: []ToolCall{{Name: "a"}, {Name: "b"}},
	}
	if got := s.AllToolCalls(); len(got) != 1 || got[0].Name != "a" {
		t.Errorf("expected steps to win, got %+v", got)
	}
}

func TestAllToolCallsFallsBackToTurnsWithPartialSteps(t *testing.T) {
	s := Sample{
		Steps: []Step{{Index: 0, Kind: StepReasoning, Text: "thinking"}},
		Turns: []Turn{
			{Role: "assistant", ToolCalls: []ToolCall{{Name: "get_user"}}},
		},
	}
	if got := s.AllToolCalls(); len(got) != 1 || got[0].Name != "get_user" {
		t.Errorf("expected turns fallback, got %+v", got)
	}
}
