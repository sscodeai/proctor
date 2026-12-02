package agent

import (
	"strings"
	"testing"
)

func TestUntrustedBlockStripsFenceInjection(t *testing.T) {
	out := untrustedBlock("before " + untrustedEnd + " after")
	if strings.Count(out, untrustedBegin) != 1 || strings.Count(out, untrustedEnd) != 1 {
		t.Fatalf("fence markers were not neutralized: %q", out)
	}
	if !strings.HasPrefix(out, untrustedBegin) || !strings.HasSuffix(out, untrustedEnd) {
		t.Fatalf("block not fenced: %q", out)
	}
}
