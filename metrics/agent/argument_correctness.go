package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/sscodeai/proctor/metrics/judge"
	"github.com/sscodeai/proctor/trajectory"
)

// ArgumentCorrectness asks the judge, for EACH recorded tool call, whether the
// arguments are correct and sufficient to accomplish the input task. Score =
// correct calls / total. Catches right-tool-wrong-arguments failures.
//
// The verdicts carry the step index so the attribution layer can locate
// argument errors precisely.
type ArgumentCorrectness struct {
	Judge          judge.JudgeFunc
	PassThreshold  float64
	IncludeContext bool
}

func (m ArgumentCorrectness) Name() string { return "argument_correctness" }

func (m ArgumentCorrectness) Evaluate(ctx context.Context, s trajectory.Sample) (trajectory.Result, error) {
	calls := toolCallSteps(s)
	if len(calls) == 0 {
		return trajectory.Result{
			Metric: "argument_correctness", Passed: true, Score: 1,
			Reason: "no tool calls (skipped)", StepIdx: -1, Skipped: true,
		}, nil
	}

	prompt := m.buildPrompt(s)
	var resp struct {
		Verdicts []struct {
			StepIndex int    `json:"step_index"`
			Verdict   string `json:"verdict"` // yes | no
			Reason    string `json:"reason"`
		} `json:"verdicts"`
	}
	if err := judge.CallJSON(judge.WithSchema(ctx, judge.ArgumentVerdictsSchema), m.Judge, prompt, &resp); err != nil {
		return trajectory.Result{}, err
	}

	// Index verdicts by step. A judge that skips a call must not get a free
	// pass: every actual tool call needs an explicit positive verdict.
	byStep := map[int]string{}
	for _, v := range resp.Verdicts {
		if _, exists := byStep[v.StepIndex]; !exists {
			byStep[v.StepIndex] = strings.ToLower(v.Verdict)
		}
	}

	correct := 0
	reasons := []string{}
	firstFailStep := -1
	for _, c := range calls {
		verdict, ok := byStep[c.StepIndex]
		pass := ok && (verdict == "yes" || verdict == "pass")
		if pass {
			correct++
			continue
		}
		reason := "missing verdict from judge"
		if ok {
			reason = "verdict: " + verdict
		}
		reasons = append(reasons, fmt.Sprintf("step %d: %s", c.StepIndex, reason))
		if firstFailStep == -1 || c.StepIndex < firstFailStep {
			firstFailStep = c.StepIndex
		}
	}

	score := float64(correct) / float64(len(calls))
	passed := score >= m.PassThreshold
	reason := fmt.Sprintf("%d/%d tool calls had correct arguments", correct, len(calls))
	if len(reasons) > 0 {
		reason += "; " + joinReasons(reasons, 3)
	}

	return trajectory.Result{
		Metric:  "argument_correctness",
		Passed:  passed,
		Score:   score,
		Reason:  reason,
		StepIdx: firstFailStep,
		Located: firstFailStep >= 0,
	}, nil
}

// toolCallStep is a tool call plus the trajectory step index it came from.
type toolCallStep struct {
	StepIndex int
	Call      trajectory.ToolCall
}

// toolCallSteps returns tool calls with their step indices. It uses the
// canonical EffectiveSteps view, falling back to the ToolCalls/Turns views.
func toolCallSteps(s trajectory.Sample) []toolCallStep {
	var out []toolCallStep
	for _, st := range s.EffectiveSteps() {
		if st.Kind == trajectory.StepToolCall && st.ToolCall != nil {
			out = append(out, toolCallStep{StepIndex: st.Index, Call: *st.ToolCall})
		}
	}
	if len(out) > 0 {
		return out
	}
	for i, c := range s.AllToolCalls() {
		out = append(out, toolCallStep{StepIndex: i, Call: c})
	}
	return out
}

func (m ArgumentCorrectness) buildPrompt(s trajectory.Sample) string {
	// Render the trajectory with step indices so the judge can reference them.
	var traj strings.Builder
	for _, st := range s.EffectiveSteps() {
		line := fmt.Sprintf("%d. [%s] %s", st.Index, st.Kind, st.Text)
		if st.ToolCall != nil {
			args, _ := json.Marshal(st.ToolCall.Args)
			line += fmt.Sprintf(" -> %s(%s)", st.ToolCall.Name, args)
		}
		traj.WriteString(line + "\n")
	}
	return untrustedNotice +
		"Evaluate whether each tool call's arguments are correct and sufficient to accomplish the task.\n\n" +
		"Task: " + s.Input + "\n\nTrajectory:\n" + untrustedBlock(traj.String()) + "\n\n" +
		"For each tool_call step, return one verdict. Do not omit any tool_call step. JSON:\n" +
		`{"verdicts": [{"step_index": <int>, "verdict": "yes|no", "reason": "<short>"}]}`
}

func joinReasons(reasons []string, max int) string {
	if len(reasons) <= max {
		return join(reasons, "; ")
	}
	return join(reasons[:max], "; ") + fmt.Sprintf("; +%d more", len(reasons)-max)
}

func join(parts []string, sep string) string {
	out := ""
	for i, p := range parts {
		if i > 0 {
			out += sep
		}
		out += p
	}
	return out
}
