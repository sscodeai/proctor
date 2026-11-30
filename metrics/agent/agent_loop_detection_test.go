package agent

import (
	"context"
	"testing"

	"github.com/sscodeai/proctor/trajectory"
)

func TestLoopToolRepetition(t *testing.T) {
	m := NewAgentLoopDetection()
	// Same tool + same args called 3 times.
	steps := []trajectory.Step{}
	for i := 0; i < 3; i++ {
		steps = append(steps, mkStep(i, trajectory.StepToolCall, "", toolCall("search", map[string]any{"q": "same"})))
	}
	s := trajectory.Sample{Steps: steps}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed {
		t.Errorf("expected loop detected, got %+v", r)
	}
	if r.Score != 1-m.ToolRepeatWeight {
		t.Errorf("expected score %.2f (loop-free score), got %.2f", 1-m.ToolRepeatWeight, r.Score)
	}
	if r.StepIdx != 0 {
		t.Errorf("expected step 0 located, got %d", r.StepIdx)
	}
}

func TestLoopNoRepetition(t *testing.T) {
	m := NewAgentLoopDetection()
	steps := []trajectory.Step{}
	for i := 0; i < 3; i++ {
		steps = append(steps, mkStep(i, trajectory.StepToolCall, "", toolCall("search", map[string]any{"q": "query" + string(rune('a'+i))})))
	}
	s := trajectory.Sample{Steps: steps}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Passed {
		t.Errorf("expected no loop (different args), got %+v", r)
	}
}

func TestLoopReasoningStall(t *testing.T) {
	m := NewAgentLoopDetection()
	// Two nearly identical reasoning steps.
	s := trajectory.Sample{Steps: []trajectory.Step{
		mkStep(0, trajectory.StepReasoning, "I need to search for the order details first", nil),
		mkStep(1, trajectory.StepReasoning, "I need to search for the order details first", nil),
	}}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed {
		t.Errorf("expected reasoning stall detected, got %+v", r)
	}
	if r.Score != 1-m.ReasoningStallWeight {
		t.Errorf("expected score %.2f, got %.2f", 1-m.ReasoningStallWeight, r.Score)
	}
	if r.StepIdx != 1 {
		t.Errorf("expected step 1 located, got %d", r.StepIdx)
	}
}

func TestLoopGraphCycle(t *testing.T) {
	m := NewAgentLoopDetection()
	// A span label repeated on its own ancestor path is a cycle.
	root := trajectory.Span{
		Type: "agent", Name: "main", Input: "task",
		Children: []trajectory.Span{
			{Type: "agent", Name: "main", Input: "task"},
		},
	}
	s := trajectory.Sample{Spans: &root, Steps: []trajectory.Step{
		mkStep(0, trajectory.StepToolCall, "", toolCall("search", nil)),
	}}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed {
		t.Errorf("expected graph cycle detected, got %+v", r)
	}
	if r.Score != 1-m.GraphCycleWeight {
		t.Errorf("expected score %.2f, got %.2f", 1-m.GraphCycleWeight, r.Score)
	}
}

func TestLoopGraphSiblingDuplicateIsNotCycle(t *testing.T) {
	m := NewAgentLoopDetection()
	child := trajectory.Span{Type: "tool", Name: "search", Input: "q=orders"}
	root := trajectory.Span{
		Type: "agent", Name: "main", Input: "task",
		Children: []trajectory.Span{
			{Type: "agent", Name: "sub", Input: "step", Children: []trajectory.Span{child}},
			child, // same label, but a sibling branch -> not a cycle
		},
	}
	s := trajectory.Sample{Spans: &root, Steps: []trajectory.Step{
		mkStep(0, trajectory.StepToolCall, "", toolCall("search", nil)),
	}}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Passed {
		t.Errorf("sibling duplicate must not be a cycle, got %+v", r)
	}
}

func TestLoopNone(t *testing.T) {
	m := NewAgentLoopDetection()
	s := trajectory.Sample{Steps: []trajectory.Step{
		mkStep(0, trajectory.StepReasoning, "first", nil),
		mkStep(1, trajectory.StepToolCall, "", toolCall("a", map[string]any{"x": 1})),
		mkStep(2, trajectory.StepObservation, "done", nil),
	}}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Passed || r.Score != 1 {
		t.Errorf("expected clean pass with score 1, got %+v", r)
	}
	if r.StepIdx != -1 {
		t.Errorf("expected no step, got %d", r.StepIdx)
	}
}
