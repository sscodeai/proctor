package ingest

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/sscodeai/proctor/trajectory"
)

// LangGraph / LangSmith trace format (simplified): a graph run with nodes
// that may be tool calls or LLM steps, plus edges.
//
//	{
//	  "name": "agent_run_1",
//	  "input": "find orders for user 42",
//	  "expected_tools": ["get_user", "search_orders"],
//	  "nodes": [
//	    {"id": "node_0", "type": "llm", "name": "ChatOpenAI", "input": "...", "output": "I'll look that up"},
//	    {"id": "node_1", "type": "tool", "name": "get_user", "input": {"user_id": 42}, "output": "{\"id\": 42}"},
//	    {"id": "node_2", "type": "tool", "name": "search_orders", "input": {"user_id": 42}, "output": "[...]"}
//	  ],
//	  "edges": [["node_0", "node_1"], ["node_1", "node_2"]]
//	}

type langGraphNode struct {
	ID     string          `json:"id"`
	Type   string          `json:"type"` // llm | tool | agent
	Name   string          `json:"name"`
	Input  any             `json:"input"`
	Output json.RawMessage `json:"output"`
}

// langGraphEdge accepts both the common [from, to] array form and the
// {source,target} / {from,to} object form emitted by different exporters.
type langGraphEdge struct {
	From string
	To   string
}

func (e *langGraphEdge) UnmarshalJSON(data []byte) error {
	var pair []string
	if err := json.Unmarshal(data, &pair); err == nil {
		if len(pair) >= 2 {
			e.From, e.To = pair[0], pair[1]
			return nil
		}
		return fmt.Errorf("edge array needs two elements")
	}
	var obj struct {
		Source string `json:"source"`
		Target string `json:"target"`
		From   string `json:"from"`
		To     string `json:"to"`
	}
	if err := json.Unmarshal(data, &obj); err != nil {
		return err
	}
	e.From = firstNonEmptyString(obj.Source, obj.From)
	e.To = firstNonEmptyString(obj.Target, obj.To)
	if e.From == "" || e.To == "" {
		return fmt.Errorf("edge object needs source/target or from/to")
	}
	return nil
}

func firstNonEmptyString(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

// rawText converts an arbitrary JSON output value into a display string.
func rawText(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	return string(raw)
}

// inputArgs accepts either an object or a JSON-string-encoded object.
func inputArgs(v any) map[string]any {
	switch t := v.(type) {
	case map[string]any:
		return t
	case string:
		var m map[string]any
		if json.Unmarshal([]byte(t), &m) == nil {
			return m
		}
	}
	return map[string]any{}
}

func rawFromAny(v any) json.RawMessage {
	if v == nil {
		return nil
	}
	b, _ := json.Marshal(v)
	return b
}

// flattenRuns converts a nested run tree into the flat node/edge model used by
// the rest of the pipeline.
func flattenRuns(runs []langGraphRun) ([]langGraphNode, []langGraphEdge) {
	var nodes []langGraphNode
	var edges []langGraphEdge
	used := map[string]bool{}
	next := 0

	var walk func(run langGraphRun, parent string)
	walk = func(run langGraphRun, parent string) {
		id := run.ID
		if id == "" || used[id] {
			for {
				id = fmt.Sprintf("run_%d", next)
				next++
				if !used[id] {
					break
				}
			}
		}
		used[id] = true
		nodes = append(nodes, langGraphNode{
			ID:     id,
			Type:   normalizeRunType(run.RunType),
			Name:   run.Name,
			Input:  run.Inputs,
			Output: rawFromAny(run.Outputs),
		})
		if parent != "" {
			edges = append(edges, langGraphEdge{From: parent, To: id})
		}
		children := run.ChildRuns
		if len(children) == 0 {
			children = run.Children
		}
		for _, child := range children {
			walk(child, id)
		}
	}

	for _, run := range runs {
		walk(run, "")
	}
	return nodes, edges
}

func normalizeRunType(t string) string {
	switch strings.ToLower(t) {
	case "tool", "tools", "function":
		return "tool"
	case "llm", "chat", "chat_model":
		return "llm"
	case "agent", "chain", "graph", "workflow":
		return "agent"
	case "":
		return "agent"
	default:
		return t
	}
}

// runInputText extracts a useful task string from common run input shapes.
func runInputText(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case map[string]any:
		for _, key := range []string{"input", "query", "prompt", "question", "task"} {
			if val, ok := t[key]; ok {
				switch x := val.(type) {
				case string:
					return x
				default:
					return string(rawFromAny(x))
				}
			}
		}
		if msgs, ok := t["messages"]; ok {
			return string(rawFromAny(msgs))
		}
	}
	return ""
}

type langGraphTrace struct {
	Name          string          `json:"name"`
	Input         string          `json:"input"`
	ExpectedTools []string        `json:"expected_tools"`
	Expected      string          `json:"expected"`
	Nodes         []langGraphNode `json:"nodes"`
	Edges         []langGraphEdge `json:"edges"`
	Runs          []langGraphRun  `json:"runs"`
}

// langGraphRun is the nested run shape emitted by LangSmith-style exports.
type langGraphRun struct {
	ID        string         `json:"id"`
	Name      string         `json:"name"`
	RunType   string         `json:"run_type"`
	Inputs    any            `json:"inputs"`
	Outputs   any            `json:"outputs"`
	ChildRuns []langGraphRun `json:"child_runs"`
	Children  []langGraphRun `json:"children"`
}

// ParseLangGraphTrace converts a LangGraph-format trajectory export into
// Samples. Returns ok=false when the input is not a LangGraph envelope.
func ParseLangGraphTrace(data []byte) ([]trajectory.Sample, bool, error) {
	var tr langGraphTrace
	if err := json.Unmarshal(data, &tr); err != nil {
		return nil, false, nil
	}

	// A single LangSmith run (with child_runs) is also a valid envelope.
	if len(tr.Nodes) == 0 && len(tr.Runs) == 0 {
		var run langGraphRun
		if err := json.Unmarshal(data, &run); err == nil && (run.RunType != "" || run.ID != "" || len(run.ChildRuns) > 0) {
			tr.Runs = []langGraphRun{run}
			if tr.Name == "" {
				tr.Name = run.Name
			}
			if tr.Input == "" {
				tr.Input = runInputText(run.Inputs)
			}
		}
	}

	if len(tr.Nodes) == 0 && len(tr.Runs) > 0 {
		tr.Nodes, tr.Edges = flattenRuns(tr.Runs)
	}
	if len(tr.Nodes) == 0 {
		return nil, false, nil
	}
	s := langGraphTraceToSample(tr)
	return []trajectory.Sample{s}, true, nil
}

func langGraphTraceToSample(tr langGraphTrace) trajectory.Sample {
	s := trajectory.Sample{
		Name:          tr.Name,
		Input:         tr.Input,
		Expected:      tr.Expected,
		ExpectedTools: tr.ExpectedTools,
	}

	idx := 0
	for _, n := range tr.Nodes {
		output := rawText(n.Output)
		switch n.Type {
		case "tool":
			args := inputArgs(n.Input)
			call := trajectory.ToolCall{Name: n.Name, Args: args, Output: output}
			s.Steps = append(s.Steps, trajectory.Step{
				Index:    idx,
				Kind:     trajectory.StepToolCall,
				ToolCall: &call,
			})
			s.ToolCalls = append(s.ToolCalls, call)
			idx++
			// Tool output as observation. Use a monotonic counter: deriving it
			// from the node index collides with the next node.
			if output != "" {
				s.Steps = append(s.Steps, trajectory.Step{
					Index:  idx,
					Kind:   trajectory.StepObservation,
					Text:   output,
					SpanID: n.ID,
				})
				idx++
			}
		default: // llm / agent → reasoning step
			text := output
			if text == "" {
				text = n.Name
			}
			s.Steps = append(s.Steps, trajectory.Step{
				Index:  idx,
				Kind:   trajectory.StepReasoning,
				Text:   text,
				SpanID: n.ID,
			})
			idx++
		}
	}

	s.Spans = buildLangGraphSpans(tr)
	if s.Name == "" {
		s.Name = "langgraph_trace"
	}
	return s
}

// buildLangGraphSpans reconstructs the node/edge graph for call-graph cycle
// detection. Without edges, nodes are attached under a synthetic root.
func buildLangGraphSpans(tr langGraphTrace) *trajectory.Span {
	if len(tr.Nodes) == 0 {
		return nil
	}
	byID := map[string]langGraphNode{}
	for _, n := range tr.Nodes {
		byID[n.ID] = n
	}
	children := map[string][]string{}
	hasParent := map[string]bool{}
	for _, e := range tr.Edges {
		if _, ok := byID[e.From]; !ok {
			continue
		}
		if _, ok := byID[e.To]; !ok {
			continue
		}
		children[e.From] = append(children[e.From], e.To)
		hasParent[e.To] = true
	}

	var roots []string
	for _, n := range tr.Nodes {
		if !hasParent[n.ID] {
			roots = append(roots, n.ID)
		}
	}
	if len(roots) == 0 {
		roots = []string{tr.Nodes[0].ID}
	}

	var build func(id string, path map[string]bool, depth int) trajectory.Span
	build = func(id string, path map[string]bool, depth int) trajectory.Span {
		n := byID[id]
		sp := trajectory.Span{Type: n.Type, Name: n.Name, Input: n.Input, Output: rawText(n.Output)}
		if depth > 100 || path[id] {
			return sp
		}
		path[id] = true
		defer delete(path, id)
		for _, childID := range children[id] {
			sp.Children = append(sp.Children, build(childID, path, depth+1))
		}
		return sp
	}

	if len(roots) == 1 && len(tr.Edges) > 0 {
		root := build(roots[0], map[string]bool{}, 0)
		return &root
	}
	root := trajectory.Span{Type: "graph", Name: tr.Name}
	for _, id := range roots {
		root.Children = append(root.Children, build(id, map[string]bool{}, 0))
	}
	return &root
}

// traceToSampleError is a helper for consistent errors (kept for tests).
func traceToSampleError(format string) error {
	return fmt.Errorf("invalid %s trace", format)
}
