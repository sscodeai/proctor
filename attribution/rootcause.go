package attribution

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// classify maps located failures to a root cause category via deterministic
// rules. Falls back to CauseUnknown when no rule matches.
func classify(failures []FailureStep) RootCause {
	if len(failures) == 0 {
		return RootCause{Category: CauseUnknown, Detail: "no failure located", Confidence: 0}
	}

	// Earliest failure wins: attribution is a causal-chain problem, so the
	// first violated constraint is the primary root cause.
	ordered := append([]FailureStep(nil), failures...)
	sort.SliceStable(ordered, func(i, j int) bool {
		return ordered[i].StepIndex < ordered[j].StepIndex
	})

	distinct := map[string]bool{}
	for _, f := range ordered {
		distinct[f.Constraint] = true
	}
	confidence := 1.0
	if len(distinct) > 1 {
		confidence = 0.9
	}

	for _, f := range ordered {
		switch f.Constraint {
		case constraintToolSet:
			if strings.Contains(f.Summary, "missing:") && !strings.Contains(f.Summary, "unexpected:") {
				return RootCause{Category: CauseMissingStep, Detail: "required tool call missing", Confidence: confidence}
			}
			return RootCause{Category: CauseWrongTool, Detail: "expected tool set mismatch", Confidence: confidence}
		case constraintArguments:
			return RootCause{Category: CauseBadArguments, Detail: "tool argument error", Confidence: confidence}
		case constraintPlanAdherence, constraintPlanQuality:
			return RootCause{Category: CausePlanDeviation, Detail: "execution/plan mismatch", Confidence: confidence}
		case constraintNoLoop:
			return RootCause{Category: CauseRedundantLoop, Detail: "loop or repeated work detected", Confidence: confidence}
		case constraintMinimalSteps:
			if strings.Contains(strings.ToLower(f.Summary), "repeat") {
				return RootCause{Category: CauseRedundantLoop, Detail: "redundant repeated work", Confidence: confidence}
			}
			return RootCause{Category: CauseUnknown, Detail: "inefficient but not necessarily a loop", Confidence: 0.5}
		case constraintTaskComplete:
			lower := strings.ToLower(f.Summary)
			if strings.Contains(lower, "insufficient") || strings.Contains(lower, "not enough") || strings.Contains(lower, "missing information") {
				return RootCause{Category: CauseInsufficientInfo, Detail: "insufficient information to complete task", Confidence: confidence}
			}
			return RootCause{Category: CauseUnknown, Detail: "task not completed", Confidence: 0.5}
		case constraintToolUse:
			return RootCause{Category: CauseWrongTool, Detail: "incorrect tool selection/use", Confidence: confidence}
		}
	}

	firstIdx := ordered[0].StepIndex
	return RootCause{Category: CauseUnknown, Detail: fmt.Sprintf("failed at step %d", firstIdx), Confidence: 0.5}
}

// parseJudgeJSON parses the judge fallback JSON response.
// Expected shape: {"step_index": int, "summary": string, "confidence": float,
// "category": string}.
func parseJudgeJSON(s string) (int, string, float64, RootCauseCategory, error) {
	s = strings.TrimSpace(s)
	if strings.HasPrefix(s, "```") {
		lines := strings.Split(s, "\n")
		if len(lines) > 2 {
			s = strings.Join(lines[1:len(lines)-1], "\n")
		}
	}
	// Tolerate prose around the object, like the metric judge parser does.
	start := strings.Index(s, "{")
	end := strings.LastIndex(s, "}")
	if start < 0 || end < start {
		return 0, "", 0, CauseUnknown, fmt.Errorf("no JSON object in judge response")
	}
	s = s[start : end+1]

	var out struct {
		StepIndex  *int    `json:"step_index"`
		Summary    string  `json:"summary"`
		Confidence float64 `json:"confidence"`
		Category   string  `json:"category"`
	}
	if err := json.Unmarshal([]byte(s), &out); err != nil {
		return 0, "", 0, CauseUnknown, fmt.Errorf("parse judge JSON: %w", err)
	}
	if out.StepIndex == nil {
		return 0, "", 0, CauseUnknown, fmt.Errorf("judge JSON missing step_index")
	}
	if *out.StepIndex < -1 {
		return 0, "", 0, CauseUnknown, fmt.Errorf("judge JSON invalid step_index %d", *out.StepIndex)
	}
	conf := out.Confidence
	if conf < 0 {
		conf = 0
	}
	if conf > 1 {
		conf = 1
	}
	return *out.StepIndex, out.Summary, conf, parseCategory(out.Category), nil
}

func parseCategory(s string) RootCauseCategory {
	switch RootCauseCategory(strings.TrimSpace(strings.ToLower(s))) {
	case CauseWrongTool:
		return CauseWrongTool
	case CauseBadArguments:
		return CauseBadArguments
	case CausePlanDeviation:
		return CausePlanDeviation
	case CauseMissingStep:
		return CauseMissingStep
	case CauseRedundantLoop:
		return CauseRedundantLoop
	case CauseInsufficientInfo:
		return CauseInsufficientInfo
	case CauseUnknown:
		return CauseUnknown
	default:
		return CauseUnknown
	}
}
