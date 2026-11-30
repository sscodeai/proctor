package agent

import (
	"context"
	"strconv"
	"strings"
	"testing"

	"github.com/sscodeai/proctor/metrics/judge"
	"github.com/sscodeai/proctor/trajectory"
)

func fakeVerdict(passed bool, score float64, reason string) judge.JudgeFunc {
	return func(ctx context.Context, prompt string) (string, error) {
		return `{"passed": ` + strconv.FormatBool(passed) + `, "score": ` + strconv.FormatFloat(score, 'f', -1, 64) + `, "reason": "` + reason + `"}`, nil
	}
}

func TestArgumentCorrectness(t *testing.T) {
	j := func(ctx context.Context, prompt string) (string, error) {
		return `{"verdicts": [
			{"step_index": 1, "verdict": "yes", "reason": "ok"},
			{"step_index": 3, "verdict": "no", "reason": "missing order_id"}
		]}`, nil
	}
	m := ArgumentCorrectness{Judge: j, PassThreshold: 0.7}
	s := trajectory.Sample{
		Input: "find order",
		Steps: []trajectory.Step{
			{Index: 1, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "get_order", Args: map[string]any{"id": 5}}},
			{Index: 3, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "search_orders"}},
		},
	}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if r.Score != 0.5 {
		t.Errorf("expected score 0.5, got %.2f", r.Score)
	}
	if r.Passed {
		t.Error("expected fail (0.5 < 0.7)")
	}
	if r.StepIdx != 3 {
		t.Errorf("expected fail step 3, got %d", r.StepIdx)
	}
}

func TestArgumentCorrectnessAllPass(t *testing.T) {
	j := func(ctx context.Context, prompt string) (string, error) {
		return `{"verdicts": [{"step_index": 0, "verdict": "yes", "reason": "ok"}]}`, nil
	}
	m := ArgumentCorrectness{Judge: j, PassThreshold: 0.7}
	s := trajectory.Sample{
		Input: "x",
		Steps: []trajectory.Step{
			{Index: 0, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "t"}},
		},
	}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Passed || r.Score != 1.0 {
		t.Errorf("expected pass, got %+v", r)
	}
}

func TestArgumentCorrectnessMissingVerdictFails(t *testing.T) {
	// Judge only evaluates the first of two calls. The omitted call must count
	// as a failure, not silently disappear from the denominator.
	j := func(ctx context.Context, prompt string) (string, error) {
		return `{"verdicts": [{"step_index": 0, "verdict": "yes", "reason": "ok"}]}`, nil
	}
	m := ArgumentCorrectness{Judge: j, PassThreshold: 0.7}
	s := trajectory.Sample{
		Input: "x",
		Steps: []trajectory.Step{
			{Index: 0, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "a"}},
			{Index: 1, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "b"}},
		},
	}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed || r.Score != 0.5 {
		t.Errorf("expected 0.5 and fail, got %+v", r)
	}
	if r.StepIdx != 1 {
		t.Errorf("expected missing verdict at step 1, got %d", r.StepIdx)
	}
}

func TestTaskCompletion(t *testing.T) {
	m := TaskCompletion{Judge: fakeVerdict(true, 0.9, "done"), PassThreshold: 0.7}
	s := trajectory.Sample{Input: "do it", Steps: []trajectory.Step{{Index: 0, Kind: trajectory.StepReasoning, Text: "ok"}}}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Passed || r.Score != 0.9 {
		t.Errorf("expected pass 0.9, got %+v", r)
	}
}

func TestStepEfficiencyRedundantPrecheck(t *testing.T) {
	// Judge says pass, but deterministic pre-check finds repeated calls.
	m := StepEfficiency{Judge: fakeVerdict(true, 0.9, "efficient"), PassThreshold: 0.7}
	s := trajectory.Sample{
		Input: "search",
		Steps: []trajectory.Step{
			{Index: 0, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "s", Args: map[string]any{"q": "x"}}},
			{Index: 1, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "s", Args: map[string]any{"q": "x"}}},
		},
	}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed {
		t.Errorf("expected fail due to deterministic redundancy, got %+v", r)
	}
}

func TestPlanAdherenceDeviationLocated(t *testing.T) {
	j := fakeVerdict(true, 0.9, "followed")
	m := PlanAdherence{Judge: j, PassThreshold: 0.7}
	s := trajectory.Sample{
		Input: "do task",
		Plan:  "1. search\n2. summarize",
		Steps: []trajectory.Step{
			{Index: 0, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "search"}},
			// plan step 2 "summarize" never executed
		},
	}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed {
		t.Errorf("expected fail due to plan deviation, got %+v", r)
	}
	if r.StepIdx < 0 {
		t.Errorf("expected deviation step located, got %d", r.StepIdx)
	}
}

func TestPlanAdherenceEmptyPlanSkipsJudge(t *testing.T) {
	called := false
	j := func(ctx context.Context, prompt string) (string, error) {
		called = true
		return `{"passed": false, "score": 0, "reason": "no plan"}`, nil
	}
	m := PlanAdherence{Judge: j, PassThreshold: 0.7}
	s := trajectory.Sample{Input: "do task", Steps: []trajectory.Step{{Index: 0, Kind: trajectory.StepReasoning, Text: "x"}}}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if called {
		t.Error("judge must not be called for an empty plan")
	}
	if !r.Passed || r.Score != 1 {
		t.Errorf("expected skip-pass, got %+v", r)
	}
}

func TestPlanAdherenceReturnsActualStepIndex(t *testing.T) {
	j := fakeVerdict(true, 0.9, "followed")
	m := PlanAdherence{Judge: j, PassThreshold: 0.7}
	s := trajectory.Sample{
		Input: "do task",
		Plan:  "search\nsummarize",
		Steps: []trajectory.Step{
			{Index: 10, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "search"}},
			{Index: 20, Kind: trajectory.StepObservation, Text: "done"},
		},
	}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if r.StepIdx != 20 {
		t.Errorf("expected actual Step.Index 20, got %d", r.StepIdx)
	}
}

func TestToolUse(t *testing.T) {
	j := func(ctx context.Context, prompt string) (string, error) {
		return `{"tool_selection": {"passed": true, "score": 0.9, "reason": "right tools"},
		        "argument_correctness": {"passed": true, "score": 0.8, "reason": "good args"}}`, nil
	}
	m := ToolUse{Judge: j, PassThreshold: 0.7}
	s := trajectory.Sample{
		Input: "multi-turn",
		Turns: []trajectory.Turn{
			{Role: "user", Content: "find order"},
			{Role: "assistant", Content: "looking", ToolCalls: []trajectory.ToolCall{{Name: "search"}}},
		},
	}
	r, err := m.Evaluate(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Passed || r.Score < 0.84 || r.Score > 0.86 {
		t.Errorf("expected pass ~0.85, got %+v", r)
	}
}

func TestToolUseStepsFallbackSendsTrajectory(t *testing.T) {
	var prompt string
	j := func(ctx context.Context, p string) (string, error) {
		prompt = p
		return `{"tool_selection": {"passed": true, "score": 1, "reason": "ok"},
		        "argument_correctness": {"passed": true, "score": 1, "reason": "ok"}}`, nil
	}
	m := ToolUse{Judge: j, PassThreshold: 0.7}
	s := trajectory.Sample{
		Input: "single-turn",
		Steps: []trajectory.Step{
			{Index: 0, Kind: trajectory.StepToolCall, ToolCall: &trajectory.ToolCall{Name: "search"}},
		},
	}
	if _, err := m.Evaluate(context.Background(), s); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(prompt, "search") {
		t.Errorf("expected steps in fallback prompt, got %q", prompt)
	}
}
