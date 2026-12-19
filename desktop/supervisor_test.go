package main

import (
	"io"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestResolveBackendCommand(t *testing.T) {
	bin, args, dir, err := resolveBackendCommand()
	if err != nil {
		t.Fatalf("resolveBackendCommand failed: %v", err)
	}
	if bin == "" {
		t.Errorf("expected non-empty binary path")
	}
	if len(args) == 0 {
		t.Errorf("expected non-empty args")
	}
	if dir == "" {
		t.Errorf("expected non-empty directory")
	}
}

func TestDisablePowerThrottling(t *testing.T) {
	if err := disablePowerThrottling(); err != nil {
		t.Fatalf("disablePowerThrottling failed: %v", err)
	}
}

func TestStreamBackendStdoutDrainsAfterReady(t *testing.T) {
	pr, pw := io.Pipe()
	defer pr.Close()

	var (
		gotLog     strings.Builder
		readyCount atomic.Int32
		eofCount   atomic.Int32
	)
	readyCh := make(chan struct{}, 1)
	doneCh := make(chan struct{})

	go func() {
		defer close(doneCh)
		streamBackendStdout(
			pr,
			func(text string) {
				gotLog.WriteString(text)
			},
			func() {
				if readyCount.Add(1) == 1 {
					readyCh <- struct{}{}
				}
			},
			func() {
				eofCount.Add(1)
			},
		)
	}()

	var wantLog strings.Builder
	writeChunk := func(chunk string) {
		t.Helper()
		wantLog.WriteString(chunk)
		errCh := make(chan error, 1)
		go func() {
			_, err := io.WriteString(pw, chunk)
			errCh <- err
		}()
		select {
		case err := <-errCh:
			if err != nil {
				t.Fatalf("pipe write failed: %v", err)
			}
		case <-time.After(3 * time.Second):
			_ = pr.Close()
			t.Fatalf("stdout writer blocked after ready sentinel")
		}
	}

	writeChunk("Starting backend...\n" + READY_SENTINEL + "\n")

	select {
	case <-readyCh:
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for onReady")
	}

	line := strings.Repeat("x", 1023) + "\n"
	for i := range 300 {
		if i == 150 {
			writeChunk("repeated sentinel: " + READY_SENTINEL + "\n")
		}
		writeChunk(line)
	}

	if err := pw.Close(); err != nil {
		t.Fatalf("failed to close pipe writer: %v", err)
	}

	select {
	case <-doneCh:
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for streamBackendStdout to exit on EOF")
	}

	if got := readyCount.Load(); got != 1 {
		t.Errorf("onReady call count = %d; want 1", got)
	}
	if got := eofCount.Load(); got != 1 {
		t.Errorf("onEOF call count = %d; want 1", got)
	}
	if gotLog.Len() <= 256*1024 {
		t.Fatalf("drained %d bytes; expected > 256 KiB", gotLog.Len())
	}
	if gotLog.String() != wantLog.String() {
		t.Errorf("drained log length = %d; want %d", gotLog.Len(), wantLog.Len())
	}
}
