package ingest

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/sscodeai/proctor/trajectory"
)

// StreamSamples calls fn for each sample without retaining the full dataset.
// JSONL files are read line by line; other formats fall back to LoadSamples.
func StreamSamples(path string, fn func(trajectory.Sample) error) error {
	if !strings.HasSuffix(strings.ToLower(path), ".jsonl") {
		samples, err := LoadSamples(path)
		if err != nil {
			return err
		}
		for _, s := range samples {
			if err := fn(s); err != nil {
				return err
			}
		}
		return nil
	}

	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open dataset: %w", err)
	}
	defer f.Close()

	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 || line[0] == '#' {
			continue
		}
		var s trajectory.Sample
		if err := json.Unmarshal(line, &s); err != nil {
			return fmt.Errorf("parse jsonl line %d: %w", lineNo, err)
		}
		if err := fn(s); err != nil {
			return err
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	return nil
}
