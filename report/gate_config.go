package report

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// ParseGateConfig parses a gate config from either JSON or a minimal YAML
// subset. The YAML subset covers the Gate shape:
//
//	min_pass_rate: 0.9
//	metrics:
//	  - tool_correctness
//	  - agent_loop_detection
//	min_scores:
//	  tool_correctness: 0.8
//
// Indentation-based nesting is flattened to one level (the Gate shape needs
// at most two levels). This keeps the core stdlib-only.
func ParseGateConfig(data []byte) (Gate, error) {
	trimmed := strings.TrimSpace(string(data))
	if trimmed == "" {
		return Gate{}, fmt.Errorf("empty config")
	}
	// JSON first (it's also valid YAML, but our subset parser would mangle it).
	if strings.HasPrefix(trimmed, "{") {
		var g Gate
		if err := jsonUnmarshalGate([]byte(trimmed), &g); err != nil {
			return Gate{}, err
		}
		return g, nil
	}
	return parseYAMLGate(trimmed)
}

// jsonUnmarshalGate parses JSON into a Gate.
func jsonUnmarshalGate(data []byte, g *Gate) error {
	return json.Unmarshal(data, g)
}

// parseYAMLGate parses the minimal YAML subset into a Gate.
func parseYAMLGate(s string) (Gate, error) {
	var g Gate
	section := ""

	for lineNo, raw := range strings.Split(s, "\n") {
		line := strings.TrimRight(raw, " \t")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		if strings.HasPrefix(line, "\t") {
			return Gate{}, fmt.Errorf("line %d: tabs are not supported for indentation", lineNo+1)
		}
		indent := len(line) - len(strings.TrimLeft(line, " "))

		if indent == 0 {
			section = ""
			idx := strings.Index(trimmed, ":")
			if idx < 0 {
				return Gate{}, fmt.Errorf("line %d: expected key: value", lineNo+1)
			}
			key := strings.TrimSpace(trimmed[:idx])
			val := strings.TrimSpace(trimmed[idx+1:])
			switch key {
			case "metrics":
				if val != "" {
					return Gate{}, fmt.Errorf("line %d: metrics must be a block list", lineNo+1)
				}
				section = "metrics"
			case "min_scores":
				if val != "" {
					return Gate{}, fmt.Errorf("line %d: min_scores must be a block mapping", lineNo+1)
				}
				section = "min_scores"
			case "min_pass_rate":
				if val == "" {
					return Gate{}, fmt.Errorf("line %d: min_pass_rate needs a value", lineNo+1)
				}
				f, err := strconv.ParseFloat(val, 64)
				if err != nil {
					return Gate{}, fmt.Errorf("line %d: min_pass_rate: %v", lineNo+1, err)
				}
				g.MinPassRate = f
			default:
				return Gate{}, fmt.Errorf("line %d: unknown key %q", lineNo+1, key)
			}
			continue
		}

		switch section {
		case "metrics":
			if !strings.HasPrefix(trimmed, "- ") {
				return Gate{}, fmt.Errorf("line %d: metrics entries must start with '- '", lineNo+1)
			}
			name := strings.TrimSpace(strings.TrimPrefix(trimmed, "- "))
			if name == "" {
				return Gate{}, fmt.Errorf("line %d: empty metric name", lineNo+1)
			}
			g.Metrics = append(g.Metrics, name)
		case "min_scores":
			idx := strings.Index(trimmed, ":")
			if idx < 0 {
				return Gate{}, fmt.Errorf("line %d: expected metric: score", lineNo+1)
			}
			key := strings.TrimSpace(trimmed[:idx])
			val := strings.TrimSpace(trimmed[idx+1:])
			if key == "" || val == "" {
				return Gate{}, fmt.Errorf("line %d: expected metric: score", lineNo+1)
			}
			f, err := strconv.ParseFloat(val, 64)
			if err != nil {
				return Gate{}, fmt.Errorf("line %d: min_scores.%s: %v", lineNo+1, key, err)
			}
			if g.MinScores == nil {
				g.MinScores = map[string]float64{}
			}
			g.MinScores[key] = f
		default:
			return Gate{}, fmt.Errorf("line %d: unexpected indented line %q", lineNo+1, trimmed)
		}
	}
	return g, nil
}
