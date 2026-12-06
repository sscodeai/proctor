package ingest

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/sscodeai/proctor/trajectory"
)

func TestStreamSamplesJSONL(t *testing.T) {
	path := filepath.Join(t.TempDir(), "data.jsonl")
	data := "# comment\n{\"name\":\"a\"}\n\n{\"name\":\"b\"}\n"
	if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	var names []string
	if err := StreamSamples(path, func(s trajectory.Sample) error {
		names = append(names, s.Name)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 || names[0] != "a" || names[1] != "b" {
		t.Errorf("names: %v", names)
	}
}

func TestStreamSamplesCallbackError(t *testing.T) {
	path := filepath.Join(t.TempDir(), "data.jsonl")
	if err := os.WriteFile(path, []byte("{\"name\":\"a\"}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	want := errors.New("stop")
	if err := StreamSamples(path, func(s trajectory.Sample) error { return want }); !errors.Is(err, want) {
		t.Errorf("got %v", err)
	}
}

func TestStreamSamplesInvalidJSONL(t *testing.T) {
	path := filepath.Join(t.TempDir(), "data.jsonl")
	if err := os.WriteFile(path, []byte("not json\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := StreamSamples(path, func(s trajectory.Sample) error { return nil }); err == nil {
		t.Fatal("expected parse error")
	}
}
