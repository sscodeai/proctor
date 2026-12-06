package main

import (
	"net/http"
	"testing"
)

func TestNewHTTPServerHardening(t *testing.T) {
	s := newHTTPServer("127.0.0.1:0", http.NotFoundHandler())
	if s.ReadHeaderTimeout <= 0 || s.ReadTimeout <= 0 || s.WriteTimeout <= 0 || s.IdleTimeout <= 0 {
		t.Errorf("timeouts not set: %+v", s)
	}
	if s.MaxHeaderBytes != 1<<20 {
		t.Errorf("max headers: %d", s.MaxHeaderBytes)
	}
}
