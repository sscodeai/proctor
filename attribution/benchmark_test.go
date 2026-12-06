package attribution

import (
	"testing"

	"github.com/sscodeai/proctor/trajectory"
)

func TestBenchmarkRootCauses(t *testing.T) {
	cases := []BenchmarkCase{
		{
			Name:     "wrong_tool",
			Expected: CauseWrongTool,
			Results: []trajectory.Result{{
				Metric: "tool_correctness", Passed: false, Score: 0.5,
				Reason:  "1/2 expected tools called; unexpected: delete_order",
				StepIdx: 2, Located: true,
			}},
		},
		{
			Name:     "missing_step",
			Expected: CauseMissingStep,
			Results: []trajectory.Result{{
				Metric: "tool_correctness", Passed: false, Score: 0.5,
				Reason:  "1/2 expected tools called; missing: search_orders",
				StepIdx: 1, Located: true,
			}},
		},
		{
			Name:     "bad_arguments",
			Expected: CauseBadArguments,
			Results: []trajectory.Result{{
				Metric: "argument_correctness", Passed: false, Score: 0,
				Reason: "step 1: missing order_id", StepIdx: 1, Located: true,
			}},
		},
		{
			Name:     "plan_deviation",
			Expected: CausePlanDeviation,
			Results: []trajectory.Result{{
				Metric: "plan_adherence", Passed: false, Score: 0.3,
				Reason: "plan step not followed", StepIdx: 2, Located: true,
			}},
		},
		{
			Name:     "redundant_loop",
			Expected: CauseRedundantLoop,
			Results: []trajectory.Result{{
				Metric: "agent_loop_detection", Passed: false, Score: 0.6,
				Reason: "tool repeated >= 3 times", StepIdx: 0, Located: true,
			}},
		},
		{
			Name:     "insufficient_info",
			Expected: CauseInsufficientInfo,
			Results: []trajectory.Result{{
				Metric: "task_completion", Passed: false, Score: 0.2,
				Reason:  "insufficient information to complete the task",
				StepIdx: 0, Located: true,
			}},
		},
		{
			Name:     "unknown",
			Expected: CauseUnknown,
			Results: []trajectory.Result{{
				Metric: "task_completion", Passed: false, Score: 0.1,
				Reason: "task not completed", StepIdx: 0, Located: true,
			}},
		},
	}

	res, err := Benchmark(cases, Analyzer{})
	if err != nil {
		t.Fatal(err)
	}
	if res.Cases != len(cases) || res.Accuracy != 1 {
		t.Fatalf("accuracy: %+v", res)
	}
	for cat, score := range res.PerCategory {
		if score.Support > 0 && (score.Precision != 1 || score.Recall != 1 || score.F1 != 1) {
			t.Errorf("%s: %+v", cat, score)
		}
	}
	if res.Confusion[string(CauseWrongTool)][string(CauseWrongTool)] != 1 {
		t.Errorf("confusion: %+v", res.Confusion)
	}
}
