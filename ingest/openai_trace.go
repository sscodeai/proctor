package ingest

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/sscodeai/proctor/trajectory"
)

// OpenAI trace format (chat.completions message list, e.g. from a recorded
// OpenAI / compatible agent run):
//
//	{
//	  "input": "find orders for user 42",
//	  "messages": [
//	    {"role": "user", "content": "find orders for user 42"},
//	    {"role": "assistant", "content": "I'll look that up",
//	     "tool_calls": [{"id": "call_1", "type": "function",
//	       "function": {"name": "get_user", "arguments": "{\"user_id\": 42}"}}]},
//	    {"role": "tool", "tool_call_id": "call_1", "content": "{\"id\": 42, \"name\": \"Alice\"}"},
//	    {"role": "assistant", "content": "Alice found"}
//	  ],
//	  "expected_tools": ["get_user", "search_orders"],
//	  "expected": "the orders list"
//	}
//
// The converter flattens the message list into Steps (reasoning for assistant
// text, tool_call for tool invocations, observation for tool results) and
// builds the Turns view for multi-turn metrics.

type openAIMessage struct {
	Role      string        `json:"role"`
	Content   openAIContent `json:"content"`
	ToolCalls []struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"function"`
	} `json:"tool_calls"`
	ToolCallID string `json:"tool_call_id"`
}

// openAIContent accepts a plain string or the multimodal parts array used by
// chat-completion exports. Images are rendered as a short marker so the
// trajectory remains text-only for metrics.
type openAIContent string

func (c *openAIContent) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*c = openAIContent(s)
		return nil
	}
	var texts []string
	if err := json.Unmarshal(data, &texts); err == nil {
		*c = openAIContent(strings.Join(texts, ""))
		return nil
	}
	var parts []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		ImageURL *struct {
			URL string `json:"url"`
		} `json:"image_url"`
	}
	if err := json.Unmarshal(data, &parts); err == nil {
		var b strings.Builder
		for _, p := range parts {
			switch p.Type {
			case "text", "input_text", "output_text":
				b.WriteString(p.Text)
			case "image_url", "input_image":
				if p.ImageURL != nil && p.ImageURL.URL != "" {
					b.WriteString("[image: " + p.ImageURL.URL + "]")
				} else {
					b.WriteString("[image]")
				}
			default:
				if p.Text != "" {
					b.WriteString(p.Text)
				} else {
					b.WriteString("[" + p.Type + "]")
				}
			}
		}
		*c = openAIContent(b.String())
		return nil
	}
	var raw any
	if err := json.Unmarshal(data, &raw); err == nil {
		*c = openAIContent(fmt.Sprint(raw))
	}
	return nil
}

type openAITrace struct {
	Input         string          `json:"input"`
	Messages      []openAIMessage `json:"messages"`
	ExpectedTools []string        `json:"expected_tools"`
	Expected      string          `json:"expected"`
	Name          string          `json:"name"`
}

// ParseOpenAITrace converts an OpenAI-format trajectory export into Samples.
// Returns ok=false when the input is not an OpenAI trace envelope.
func ParseOpenAITrace(data []byte) ([]trajectory.Sample, bool, error) {
	var tr openAITrace
	if err := json.Unmarshal(data, &tr); err != nil {
		return nil, false, nil // not our shape; let other parsers try
	}
	// Envelope detection: OpenAI trace has "messages" with role/tool_calls.
	if len(tr.Messages) == 0 {
		return nil, false, nil
	}
	s, err := openAITraceToSample(tr)
	if err != nil {
		return nil, true, err
	}
	return []trajectory.Sample{s}, true, nil
}

func openAITraceToSample(tr openAITrace) (trajectory.Sample, error) {
	s := trajectory.Sample{
		Name:          tr.Name,
		Input:         tr.Input,
		Expected:      tr.Expected,
		ExpectedTools: tr.ExpectedTools,
	}

	stepIdx := 0
	for _, msg := range tr.Messages {
		switch msg.Role {
		case "user":
			if s.Input == "" {
				s.Input = string(msg.Content)
			}
		case "assistant":
			// Tool calls in the assistant message become tool_call steps.
			for _, tc := range msg.ToolCalls {
				args := parseToolArgs(tc.Function.Arguments)
				call := trajectory.ToolCall{
					Name: tc.Function.Name,
					Args: args,
					Type: tc.Type,
				}
				s.Steps = append(s.Steps, trajectory.Step{
					Index:    stepIdx,
					Kind:     trajectory.StepToolCall,
					ToolCall: &call,
					SpanID:   tc.ID,
				})
				s.ToolCalls = append(s.ToolCalls, call)
				stepIdx++
			}
			// Free text becomes a reasoning step (if any, after tool calls
			// so the ordering reads naturally).
			if msg.Content != "" {
				s.Steps = append(s.Steps, trajectory.Step{
					Index: stepIdx,
					Kind:  trajectory.StepReasoning,
					Text:  string(msg.Content),
				})
				stepIdx++
			}
		case "tool":
			// Tool result becomes an observation step. SpanID carries the
			// originating tool_call_id so it can be matched back to the call.
			s.Steps = append(s.Steps, trajectory.Step{
				Index:  stepIdx,
				Kind:   trajectory.StepObservation,
				Text:   string(msg.Content),
				SpanID: msg.ToolCallID,
			})
			stepIdx++
		}
	}

	// Build Turns view.
	turnByCallID := map[string]int{}
	currentTurn := -1
	for _, msg := range tr.Messages {
		switch msg.Role {
		case "system":
			if s.Meta == nil {
				s.Meta = map[string]string{}
			}
			if s.Meta["system"] != "" {
				s.Meta["system"] += "\n"
			}
			s.Meta["system"] += string(msg.Content)
		case "user":
			s.Turns = append(s.Turns, trajectory.Turn{Role: "user", Content: string(msg.Content)})
			currentTurn = -1
		case "assistant":
			t := trajectory.Turn{Role: "assistant", Content: string(msg.Content)}
			for _, tc := range msg.ToolCalls {
				args := parseToolArgs(tc.Function.Arguments)
				t.ToolCalls = append(t.ToolCalls, trajectory.ToolCall{Name: tc.Function.Name, Args: args, Type: tc.Type})
			}
			s.Turns = append(s.Turns, t)
			currentTurn = len(s.Turns) - 1
			for _, tc := range msg.ToolCalls {
				if tc.ID != "" {
					turnByCallID[tc.ID] = currentTurn
				}
			}
		case "tool":
			// Attach the result to the assistant turn that made the call, not
			// blindly to the most recent turn (parallel/interleaved calls).
			idx := currentTurn
			if mapped, ok := turnByCallID[msg.ToolCallID]; ok {
				idx = mapped
			}
			if idx >= 0 && idx < len(s.Turns) {
				s.Turns[idx].Content += " [tool: " + string(msg.Content) + "]"
			}
		}
	}

	if s.Name == "" {
		s.Name = "openai_trace"
	}
	if len(s.Steps) == 0 {
		return s, fmt.Errorf("OpenAI trace has no tool calls or text to evaluate")
	}
	return s, nil
}

// parseToolArgs accepts both the standard JSON-string arguments and the
// object form some exporters emit.
func parseToolArgs(raw json.RawMessage) map[string]any {
	out := map[string]any{}
	if len(raw) == 0 || string(raw) == "null" {
		return out
	}
	if json.Unmarshal(raw, &out) == nil {
		return out
	}
	var s string
	if json.Unmarshal(raw, &s) == nil && s != "" {
		_ = json.Unmarshal([]byte(s), &out)
	}
	return out
}
