package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestResolveAuth(t *testing.T) {
	if got, err := resolveAuth("u:p", "", ""); err != nil || got != "u:p" {
		t.Errorf("direct auth: %q %v", got, err)
	}
	t.Setenv("PROCTOR_AUTH", "e:p")
	if got, err := resolveAuth("", "PROCTOR_AUTH", ""); err != nil || got != "e:p" {
		t.Errorf("env auth: %q %v", got, err)
	}
	path := filepath.Join(t.TempDir(), "auth.txt")
	if err := os.WriteFile(path, []byte("f:p\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got, err := resolveAuth("", "", path); err != nil || got != "f:p" {
		t.Errorf("file auth: %q %v", got, err)
	}
	if _, err := resolveAuth("u:p", "PROCTOR_AUTH", ""); err == nil {
		t.Error("expected mutual-exclusion error")
	}
	if _, err := resolveAuth("", "MISSING_AUTH_ENV", ""); err == nil {
		t.Error("expected empty env error")
	}
}
