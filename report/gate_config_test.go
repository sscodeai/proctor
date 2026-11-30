package report

import (
	"testing"
)

func TestParseGateConfigJSON(t *testing.T) {
	g, err := ParseGateConfig([]byte(`{"metrics": ["tool_correctness"], "min_pass_rate": 0.9, "min_scores": {"tool_correctness": 0.8}}`))
	if err != nil {
		t.Fatal(err)
	}
	if g.MinPassRate != 0.9 {
		t.Errorf("min_pass_rate: %.2f", g.MinPassRate)
	}
	if len(g.Metrics) != 1 || g.Metrics[0] != "tool_correctness" {
		t.Errorf("metrics: %v", g.Metrics)
	}
	if g.MinScores["tool_correctness"] != 0.8 {
		t.Errorf("min_scores: %v", g.MinScores)
	}
}

func TestParseGateConfigYAML(t *testing.T) {
	yaml := `# gate config
min_pass_rate: 0.9
metrics:
  - tool_correctness
  - agent_loop_detection
min_scores:
  tool_correctness: 0.8
  agent_loop_detection: 0.5
`
	g, err := ParseGateConfig([]byte(yaml))
	if err != nil {
		t.Fatal(err)
	}
	if g.MinPassRate != 0.9 {
		t.Errorf("min_pass_rate: %.2f", g.MinPassRate)
	}
	if len(g.Metrics) != 2 {
		t.Errorf("metrics: %v", g.Metrics)
	}
	if g.MinScores["tool_correctness"] != 0.8 || g.MinScores["agent_loop_detection"] != 0.5 {
		t.Errorf("min_scores: %v", g.MinScores)
	}
}

func TestParseGateConfigYAMLSimple(t *testing.T) {
	g, err := ParseGateConfig([]byte("min_pass_rate: 1.0\n"))
	if err != nil {
		t.Fatal(err)
	}
	if g.MinPassRate != 1.0 {
		t.Errorf("min_pass_rate: %.2f", g.MinPassRate)
	}
}

func TestParseGateConfigYAMLMinScoresBeforePassRate(t *testing.T) {
	// Regression: a scalar after min_scores used to be parsed as another
	// min_scores entry.
	yaml := `min_scores:
  tool_correctness: 0.8
min_pass_rate: 0.9
`
	g, err := ParseGateConfig([]byte(yaml))
	if err != nil {
		t.Fatal(err)
	}
	if g.MinPassRate != 0.9 {
		t.Errorf("min_pass_rate: %.2f", g.MinPassRate)
	}
	if _, ok := g.MinScores["min_pass_rate"]; ok {
		t.Errorf("min_pass_rate leaked into min_scores: %v", g.MinScores)
	}
	if g.MinScores["tool_correctness"] != 0.8 {
		t.Errorf("min_scores: %v", g.MinScores)
	}
}

func TestParseGateConfigUnknownKey(t *testing.T) {
	if _, err := ParseGateConfig([]byte("min_pass_rat: 0.9\n")); err == nil {
		t.Fatal("expected error for unknown key")
	}
}

func TestGateMinScoresWithoutMetricsList(t *testing.T) {
	r := &Report{
		Samples: []SampleReport{{Sample: "a", Passed: true}, {Sample: "b", Passed: true}},
		Summary: []MetricSummary{{Metric: "tool_correctness", PassRate: 1, MeanScore: 0.5}},
	}
	g := Gate{MinScores: map[string]float64{"tool_correctness": 0.8}}
	if passed, failures := g.Evaluate(r); passed || len(failures) == 0 {
		t.Errorf("expected min_scores to fail without a metrics list, passed=%v failures=%v", passed, failures)
	}
}

func TestGateMissingMetricFails(t *testing.T) {
	r := &Report{Samples: []SampleReport{{Sample: "a", Passed: true}}, Summary: nil}
	g := Gate{Metrics: []string{"tool_correctness"}}
	if passed, _ := g.Evaluate(r); passed {
		t.Error("expected missing requested metric to fail the gate")
	}
}

func TestParseGateConfigEmpty(t *testing.T) {
	_, err := ParseGateConfig([]byte(""))
	if err == nil {
		t.Fatal("expected error for empty config")
	}
}
