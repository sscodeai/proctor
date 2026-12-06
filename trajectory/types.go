// Package trajectory defines the core data model for agent trajectory
// evaluation: the Sample under test, structured steps, tool calls, and the
// result of running metrics against a sample.
//
// The package is stdlib-only (no third-party dependencies), following the
// philosophy of the eval-go skeleton this project is built on.
package trajectory

// StepKind enumerates the kinds of steps that can appear in an agent
// trajectory.
type StepKind string

const (
	// StepReasoning is a reasoning / thought step (no external side effect).
	StepReasoning StepKind = "reasoning"
	// StepToolCall is a tool invocation step.
	StepToolCall StepKind = "tool_call"
	// StepObservation is a step recording the observation after a tool call
	// (tool output, retrieved context, etc.).
	StepObservation StepKind = "observation"
)

// ToolCall is a single tool invocation recorded from an agent run.
type ToolCall struct {
	Name   string         `json:"name"`             // tool / function name invoked
	Args   map[string]any `json:"args,omitempty"`   // arguments passed to the tool
	Output string         `json:"output,omitempty"` // tool return value (for judge / attribution)
	Type   string         `json:"type,omitempty"`   // tool type (function / mcp / ...)
}

// Step is one ordered step in a trajectory. Unlike eval-go's flat []string,
// Step is structured so the attribution layer can locate "which step" failed.
type Step struct {
	Index    int       `json:"index"`
	Kind     StepKind  `json:"kind"` // reasoning | tool_call | observation
	Text     string    `json:"text,omitempty"`
	ToolCall *ToolCall `json:"tool_call,omitempty"`
	SpanID   string    `json:"span_id,omitempty"` // passthrough from tracing systems
}

// Span is an optional tree model of a trajectory, used by agent loop
// detection for call-graph cycle detection. Aligns with DeepEval's trace
// dict children tree.
type Span struct {
	Type     string `json:"type"` // llm | tool | agent | ...
	Name     string `json:"name"`
	Input    any    `json:"input,omitempty"`
	Output   string `json:"output,omitempty"`
	Children []Span `json:"children,omitempty"`
}

// Turn is one message in a multi-turn conversation (for tool_use metric).
type Turn struct {
	Role      string     `json:"role"`                 // "user" | "assistant"
	Content   string     `json:"content"`              // message text
	ToolCalls []ToolCall `json:"tool_calls,omitempty"` // tool calls made in this turn
}

// Sample is one row of a golden dataset plus the system's actual trajectory.
// It is the record-then-evaluate model: any framework can emit these fields
// and be scored the same way.
type Sample struct {
	Name     string            `json:"name"`
	Input    string            `json:"input"`
	Output   string            `json:"output,omitempty"`
	Expected string            `json:"expected,omitempty"`
	Context  []string          `json:"context,omitempty"`
	Rubric   string            `json:"rubric,omitempty"`
	Meta     map[string]string `json:"meta,omitempty"`

	// --- trajectory (structured) ---
	Plan          string     `json:"plan,omitempty"`           // the agent's stated plan
	Steps         []Step     `json:"steps,omitempty"`          // ordered trajectory steps
	ToolCalls     []ToolCall `json:"tool_calls,omitempty"`     // convenience view (projection of tool_call steps)
	ExpectedTools []string   `json:"expected_tools,omitempty"` // ground-truth tool names for tool_correctness
	Spans         *Span      `json:"spans,omitempty"`          // tree for loop detection

	// --- multi-turn tool-use ---
	Turns   []Turn `json:"turns,omitempty"`
	Persona string `json:"persona,omitempty"`

	// Labels carries human gold judgments per metric name, normalized 0..1
	// (binary: 1=pass, 0=fail). Used by the align command to measure
	// judge-vs-human agreement.
	Labels map[string]float64 `json:"labels,omitempty"`
}

// ToolCallsFromSteps projects the tool_call steps of a trajectory into a
// flat []ToolCall in order. Used by metrics that only care about tool calls.
func (s Sample) ToolCallsFromSteps() []ToolCall {
	return toolCallsFromSteps(s.Steps)
}

// EffectiveSteps returns the trajectory steps metrics should evaluate.
//
// Steps is the canonical representation, but datasets may carry only the
// convenience ToolCalls view or a multi-turn Turns conversation. To keep every
// metric consistent (and to avoid silently scoring an empty trajectory), we
// synthesize steps from those views when Steps is absent.
func (s Sample) EffectiveSteps() []Step {
	if len(s.Steps) > 0 {
		return s.Steps
	}
	if len(s.Turns) > 0 {
		return stepsFromTurns(s.Turns)
	}
	if len(s.ToolCalls) > 0 {
		return stepsFromToolCalls(s.ToolCalls)
	}
	return nil
}

// AllToolCalls returns the tool calls of a sample in execution order.
//
// Precedence: tool_call steps > explicit ToolCalls > Turn.ToolCalls. Steps win
// because ingest adapters populate both Steps and ToolCalls as a projection of
// the same calls; merging them would double-count.
func (s Sample) AllToolCalls() []ToolCall {
	if calls := toolCallsFromSteps(s.EffectiveSteps()); len(calls) > 0 {
		return calls
	}
	if len(s.ToolCalls) > 0 {
		return s.ToolCalls
	}
	// Mixed inputs may carry partial Steps plus a separate Turns view; fall
	// back to Turns when Steps had no tool calls.
	var calls []ToolCall
	for _, t := range s.Turns {
		calls = append(calls, t.ToolCalls...)
	}
	return calls
}

func toolCallsFromSteps(steps []Step) []ToolCall {
	var out []ToolCall
	for _, st := range steps {
		if st.Kind == StepToolCall && st.ToolCall != nil {
			out = append(out, *st.ToolCall)
		}
	}
	return out
}

func stepsFromToolCalls(calls []ToolCall) []Step {
	out := make([]Step, 0, len(calls))
	for i := range calls {
		c := calls[i]
		out = append(out, Step{Index: i, Kind: StepToolCall, ToolCall: &c})
	}
	return out
}

func stepsFromTurns(turns []Turn) []Step {
	var out []Step
	idx := 0
	for _, t := range turns {
		switch t.Role {
		case "assistant":
			for i := range t.ToolCalls {
				c := t.ToolCalls[i]
				out = append(out, Step{Index: idx, Kind: StepToolCall, ToolCall: &c})
				idx++
			}
			if t.Content != "" {
				out = append(out, Step{Index: idx, Kind: StepReasoning, Text: t.Content})
				idx++
			}
		case "user":
			if t.Content != "" {
				out = append(out, Step{Index: idx, Kind: StepObservation, Text: t.Content})
				idx++
			}
		}
	}
	return out
}

// Result is the outcome of one metric against one sample.
type Result struct {
	Metric      string  `json:"metric"`
	Passed      bool    `json:"passed"`
	Score       float64 `json:"score"`                // normalized 0..1
	Reason      string  `json:"reason,omitempty"`     // human-readable explanation
	StepIdx     int     `json:"step_idx"`             // step located by a metric, -1 when none
	Located     bool    `json:"located,omitempty"`    // true when StepIdx was explicitly set by a locating metric
	Skipped     bool    `json:"skipped,omitempty"`    // metric had no applicable input; excluded from summaries
	Repeats     int     `json:"repeats,omitempty"`    // repeated evaluations in this aggregate
	PassCount   int     `json:"pass_count,omitempty"` // number of repeated runs that passed
	PassRate    float64 `json:"pass_rate,omitempty"`  // PassCount / Repeats
	ScoreStdDev float64 `json:"score_stddev,omitempty"`
}

// Report is the top-level outcome of evaluating a dataset with a set of
// metrics. Kept minimal here; the report package renders it.
type Report struct {
	Schema  string              `json:"schema"` // fixed "proctor-report/v1"
	Commit  string              `json:"commit,omitempty"`
	Samples []Sample            `json:"samples"`
	Results map[string][]Result `json:"results"` // sample name -> results
}
