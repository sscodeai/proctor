package ingest

import (
	"strings"
	"testing"

	"github.com/sscodeai/proctor/trajectory"
)

func TestParseOpenAITrace(t *testing.T) {
	data := []byte(`{
		"name": "order_run",
		"input": "find orders for user 42",
		"expected_tools": ["get_user", "search_orders"],
		"messages": [
			{"role": "user", "content": "find orders for user 42"},
			{"role": "assistant", "content": "I'll look that up",
			 "tool_calls": [{"id": "c1", "type": "function",
			   "function": {"name": "get_user", "arguments": "{\"user_id\": 42}"}}]},
			{"role": "tool", "tool_call_id": "c1", "content": "{\"id\": 42, \"name\": \"Alice\"}"},
			{"role": "assistant", "content": "Alice found"}
		]
	}`)

	samples, ok, err := ParseOpenAITrace(data)
	if err != nil {
		t.Fatal(err)
	}
	if !ok || len(samples) != 1 {
		t.Fatalf("expected 1 sample, ok=%v got %d", ok, len(samples))
	}
	s := samples[0]
	if s.Input != "find orders for user 42" {
		t.Errorf("input: %s", s.Input)
	}
	// Steps: assistant tool_call (get_user) + observation + reasoning.
	if len(s.ToolCalls) != 1 || s.ToolCalls[0].Name != "get_user" {
		t.Errorf("tool calls: %+v", s.ToolCalls)
	}
	if s.ToolCalls[0].Args["user_id"] != float64(42) {
		t.Errorf("args parsed: %+v", s.ToolCalls[0].Args)
	}
	// Steps should contain tool_call, observation, reasoning.
	kinds := map[trajectory.StepKind]bool{}
	for _, st := range s.Steps {
		kinds[st.Kind] = true
	}
	if !kinds[trajectory.StepToolCall] || !kinds[trajectory.StepObservation] {
		t.Errorf("expected tool_call + observation steps, got kinds %v", kinds)
	}
	// Turns view built.
	if len(s.Turns) == 0 {
		t.Error("expected turns view")
	}
}

func TestParseOpenAITraceMultimodalContent(t *testing.T) {
	data := []byte(`{
		"messages": [
			{"role": "user", "content": [
				{"type": "text", "text": "what is this? "},
				{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}
			]},
			{"role": "assistant", "content": [{"type": "text", "text": "a cat"}]}
		]
	}`)
	samples, ok, err := ParseOpenAITrace(data)
	if err != nil || !ok {
		t.Fatalf("parse: ok=%v err=%v", ok, err)
	}
	s := samples[0]
	if !strings.Contains(s.Input, "what is this?") || !strings.Contains(s.Input, "[image: https://example.com/x.png]") {
		t.Errorf("multimodal user content not flattened: %q", s.Input)
	}
	if len(s.Turns) != 2 || s.Turns[1].Content != "a cat" {
		t.Errorf("assistant multimodal content: %+v", s.Turns)
	}
}

func TestParseOpenAITraceNotTrace(t *testing.T) {
	// A plain samples array should not be treated as an OpenAI trace.
	data := []byte(`{"samples": [{"name": "a", "input": "x"}]}`)
	_, ok, err := ParseOpenAITrace(data)
	if err != nil {
		t.Fatal(err)
	}
	if ok {
		t.Error("expected ok=false for non-trace envelope")
	}
}

func TestParseOpenAITraceObjectArgsAndCallIDs(t *testing.T) {
	data := []byte(`{
		"name": "parallel",
		"input": "lookup",
		"messages": [
			{"role": "assistant", "content": "first", "tool_calls": [
				{"id": "c1", "type": "function", "function": {"name": "get_user", "arguments": {"user_id": 42}}}
			]},
			{"role": "assistant", "content": "second", "tool_calls": [
				{"id": "c2", "type": "function", "function": {"name": "search_orders", "arguments": "{\"user_id\": 42}"}}
			]},
			{"role": "tool", "tool_call_id": "c2", "content": "orders"},
			{"role": "tool", "tool_call_id": "c1", "content": "alice"}
		]
	}`)
	samples, ok, err := ParseOpenAITrace(data)
	if err != nil || !ok {
		t.Fatalf("parse: ok=%v err=%v", ok, err)
	}
	s := samples[0]
	if s.ToolCalls[0].Args["user_id"] != float64(42) {
		t.Errorf("object arguments not parsed: %+v", s.ToolCalls[0].Args)
	}
	// Results must attach to the turn that made the corresponding call.
	if !strings.Contains(s.Turns[0].Content, "alice") || strings.Contains(s.Turns[0].Content, "orders") {
		t.Errorf("c1 result attached to wrong turn: %+v", s.Turns)
	}
	if !strings.Contains(s.Turns[1].Content, "orders") || strings.Contains(s.Turns[1].Content, "alice") {
		t.Errorf("c2 result attached to wrong turn: %+v", s.Turns)
	}
	// Observation steps carry the tool_call_id.
	ids := map[string]bool{}
	for _, st := range s.Steps {
		if st.Kind == trajectory.StepObservation {
			ids[st.SpanID] = true
		}
	}
	if !ids["c1"] || !ids["c2"] {
		t.Errorf("observations missing call IDs: %+v", s.Steps)
	}
}

func TestParseLangGraphTrace(t *testing.T) {
	data := []byte(`{
		"name": "lg_run",
		"input": "find orders",
		"expected_tools": ["get_user"],
		"nodes": [
			{"id": "n0", "type": "llm", "name": "Chat", "output": "searching"},
			{"id": "n1", "type": "tool", "name": "get_user", "input": {"user_id": 42}, "output": "{\"id\": 42}"}
		],
		"edges": [["n0", "n1"]]
	}`)

	samples, ok, err := ParseLangGraphTrace(data)
	if err != nil {
		t.Fatal(err)
	}
	if !ok || len(samples) != 1 {
		t.Fatalf("expected 1 sample, ok=%v got %d", ok, len(samples))
	}
	s := samples[0]
	if len(s.ToolCalls) != 1 || s.ToolCalls[0].Name != "get_user" {
		t.Errorf("tool calls: %+v", s.ToolCalls)
	}
	if s.ToolCalls[0].Args["user_id"] != float64(42) {
		t.Errorf("args: %+v", s.ToolCalls[0].Args)
	}
	// Has reasoning (llm node) + tool_call + observation.
	found := map[trajectory.StepKind]bool{}
	for _, st := range s.Steps {
		found[st.Kind] = true
	}
	if !found[trajectory.StepReasoning] || !found[trajectory.StepToolCall] || !found[trajectory.StepObservation] {
		t.Errorf("expected all step kinds, got %v", found)
	}
	// Step indices must be unique and monotonic.
	seen := map[int]bool{}
	for _, st := range s.Steps {
		if seen[st.Index] {
			t.Errorf("duplicate step index %d: %+v", st.Index, s.Steps)
		}
		seen[st.Index] = true
	}
	if s.Spans == nil {
		t.Fatal("expected spans built from edges")
	}
	if s.Spans.Name != "Chat" || len(s.Spans.Children) != 1 || s.Spans.Children[0].Name != "get_user" {
		t.Errorf("unexpected span tree: %+v", s.Spans)
	}
}

func TestParseLangGraphNestedRuns(t *testing.T) {
	data := []byte(`{
		"name": "lg_nested",
		"input": "find user",
		"runs": [{
			"id": "r0", "name": "agent", "run_type": "agent",
			"child_runs": [
				{"id": "r1", "name": "get_user", "run_type": "tool", "inputs": {"user_id": 42}, "outputs": {"id": 42}},
				{"id": "r2", "name": "Chat", "run_type": "chat_model", "outputs": "done"}
			]
		}]
	}`)
	samples, ok, err := ParseLangGraphTrace(data)
	if err != nil || !ok {
		t.Fatalf("parse nested runs: ok=%v err=%v", ok, err)
	}
	s := samples[0]
	if len(s.ToolCalls) != 1 || s.ToolCalls[0].Name != "get_user" {
		t.Fatalf("tool calls: %+v", s.ToolCalls)
	}
	if s.ToolCalls[0].Args["user_id"] != float64(42) {
		t.Errorf("args: %+v", s.ToolCalls[0].Args)
	}
	if s.Spans == nil || len(s.Spans.Children) != 2 {
		t.Errorf("nested run span tree: %+v", s.Spans)
	}
}

func TestParseLangGraphSingleRun(t *testing.T) {
	data := []byte(`{"id":"r0","name":"get_user","run_type":"tool","inputs":{"user_id":7},"outputs":"ok"}`)
	samples, ok, err := ParseLangGraphTrace(data)
	if err != nil || !ok {
		t.Fatalf("parse single run: ok=%v err=%v", ok, err)
	}
	if len(samples[0].ToolCalls) != 1 || samples[0].ToolCalls[0].Args["user_id"] != float64(7) {
		t.Errorf("single run: %+v", samples[0])
	}
}

func TestParseLangGraphNotTrace(t *testing.T) {
	data := []byte(`[{"name": "a"}]`)
	_, ok, err := ParseLangGraphTrace(data)
	if err != nil {
		t.Fatal(err)
	}
	if ok {
		t.Error("expected ok=false for array")
	}
}

func TestParseLangGraphObjectEdgesAndFlexibleValues(t *testing.T) {
	data := []byte(`{
		"name": "lg_flex",
		"nodes": [
			{"id": "n0", "type": "tool", "name": "get_user", "input": "{\"user_id\": 42}", "output": {"id": 42}},
			{"id": "n1", "type": "llm", "name": "Chat", "output": "done"}
		],
		"edges": [
			{"source": "n0", "target": "n1"}
		]
	}`)
	samples, ok, err := ParseLangGraphTrace(data)
	if err != nil || !ok {
		t.Fatalf("parse: ok=%v err=%v", ok, err)
	}
	s := samples[0]
	if s.ToolCalls[0].Args["user_id"] != float64(42) {
		t.Errorf("string-encoded input args not parsed: %+v", s.ToolCalls[0].Args)
	}
	if s.ToolCalls[0].Output != `{"id": 42}` {
		t.Errorf("non-string output not preserved: %q", s.ToolCalls[0].Output)
	}
	if s.Spans == nil || s.Spans.Name != "get_user" || len(s.Spans.Children) != 1 {
		t.Errorf("object edge not used for span tree: %+v", s.Spans)
	}
}

func TestParseSamplesDetectsTraces(t *testing.T) {
	// OpenAI trace content with .json extension should route to the converter.
	openai := []byte(`{"input": "q", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "tool_calls": [{"function": {"name": "t", "arguments": "{}"}}]}]}`)
	samples, err := ParseSamples(openai, "run.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(samples) != 1 || len(samples[0].ToolCalls) != 1 {
		t.Errorf("expected 1 sample with 1 tool call, got %+v", samples)
	}
}
