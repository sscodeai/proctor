package judge

import (
	"context"
	"encoding/json"
)

type schemaKey struct{}

// WithSchema attaches an OpenAI json_schema definition to a judge call.
func WithSchema(ctx context.Context, schema json.RawMessage) context.Context {
	if len(schema) == 0 {
		return ctx
	}
	return context.WithValue(ctx, schemaKey{}, schema)
}

// SchemaFromContext returns the json_schema attached to ctx, if any.
func SchemaFromContext(ctx context.Context) json.RawMessage {
	if ctx == nil {
		return nil
	}
	schema, _ := ctx.Value(schemaKey{}).(json.RawMessage)
	return schema
}

const verdictProperties = `"passed":{"type":"boolean"},"score":{"type":"number","minimum":0,"maximum":1},"reason":{"type":"string"}`

// VerdictSchema is the {passed,score,reason} shape.
var VerdictSchema = json.RawMessage(`{
  "name": "verdict",
  "strict": true,
  "schema": {
    "type": "object",
    "properties": {` + verdictProperties + `},
    "required": ["passed", "score", "reason"],
    "additionalProperties": false
  }
}`)

// ArgumentVerdictsSchema is the per-tool-call verdict list.
var ArgumentVerdictsSchema = json.RawMessage(`{
  "name": "argument_verdicts",
  "strict": true,
  "schema": {
    "type": "object",
    "properties": {
      "verdicts": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "step_index": {"type": "integer"},
            "verdict": {"type": "string", "enum": ["yes", "no"]},
            "reason": {"type": "string"}
          },
          "required": ["step_index", "verdict", "reason"],
          "additionalProperties": false
        }
      }
    },
    "required": ["verdicts"],
    "additionalProperties": false
  }
}`)

// ToolUseSchema is the two-part multi-turn tool-use verdict.
var ToolUseSchema = json.RawMessage(`{
  "name": "tool_use",
  "strict": true,
  "schema": {
    "type": "object",
    "properties": {
      "tool_selection": {
        "type": "object",
        "properties": {` + verdictProperties + `},
        "required": ["passed", "score", "reason"],
        "additionalProperties": false
      },
      "argument_correctness": {
        "type": "object",
        "properties": {` + verdictProperties + `},
        "required": ["passed", "score", "reason"],
        "additionalProperties": false
      }
    },
    "required": ["tool_selection", "argument_correctness"],
    "additionalProperties": false
  }
}`)

// AttributionSchema is the judge-fallback root-cause shape.
var AttributionSchema = json.RawMessage(`{
  "name": "attribution",
  "strict": true,
  "schema": {
    "type": "object",
    "properties": {
      "step_index": {"type": "integer"},
      "summary": {"type": "string"},
      "confidence": {"type": "number", "minimum": 0, "maximum": 1},
      "category": {
        "type": "string",
        "enum": ["wrong_tool", "bad_arguments", "plan_deviation", "missing_step", "redundant_loop", "insufficient_info", "unknown"]
      }
    },
    "required": ["step_index", "summary", "confidence", "category"],
    "additionalProperties": false
  }
}`)
