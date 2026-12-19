package main

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"

	"github.com/wailsapp/wails/v3/pkg/application"
)

// startLocalBackend launches the bundled or local Python backend process.
func startLocalBackend(
	app *application.App,
	window *application.WebviewWindow,
	cleanupMu *sync.Mutex,
	cleanup *func(),
	showFatalError func(string),
) {
	binPath, args, workDir, err := resolveBackendCommand()
	if err != nil {
		showFatalError(fmt.Sprintf("Failed to resolve backend command: %v", err))
		return
	}

	c := createCommand(binPath, args...)
	c.Dir = workDir
	c.Env = append(os.Environ(),
		"PYTHONUNBUFFERED=1",
		"PYTHONIOENCODING=utf-8",
	)

	stdout, err := c.StdoutPipe()
	if err != nil {
		showFatalError(fmt.Sprintf("Failed to open stdout pipe: %v", err))
		return
	}
	stderr, err := c.StderrPipe()
	if err != nil {
		showFatalError(fmt.Sprintf("Failed to open stderr pipe: %v", err))
		return
	}

	if err := c.Start(); err != nil {
		showFatalError(fmt.Sprintf("Failed to spawn backend process: %v", err))
		return
	}

	cleanupMu.Lock()
	*cleanup = func() {
		stopProcess(c)
	}
	cleanupMu.Unlock()

	// Stream stdout & monitor readiness
	go streamBackendStdout(
		stdout,
		func(text string) {
			app.Event.Emit("backend-log", text)
		},
		func() {
			app.Event.Emit("backend-log", "\r\n\x1b[32m>>> Backend is ready! Navigating...\x1b[0m\r\n")
			app.Event.Emit("backend-ready", true)
			window.SetURL(backendPageURL)
		},
		func() {
			app.Event.Emit("backend-log", "\r\n\x1b[31m>>> Backend process exited\x1b[0m\r\n")
		},
	)

	// Stream stderr
	go func() {
		buf := make([]byte, STDIO_BUF_LEN)
		for {
			n, err := stderr.Read(buf)
			if n > 0 {
				app.Event.Emit("backend-log", string(buf[:n]))
			}
			if err != nil {
				return
			}
		}
	}()
}

func streamBackendStdout(stdout io.Reader, emitLog func(string), onReady func(), onEOF func()) {
	buf := make([]byte, STDIO_BUF_LEN)
	slideBuf := make([]byte, STDIO_BUF_LEN*2)
	slideLen := 0
	ready := false
	for {
		n, err := stdout.Read(buf)
		if n > 0 {
			emitLog(string(buf[:n]))
			if !ready {
				copy(slideBuf[slideLen:cap(slideBuf)], buf[:n])
				slideLen += n
				if bytes.Contains(slideBuf[:slideLen], []byte(READY_SENTINEL)) {
					ready = true
					onReady()
				} else if slideLen > STDIO_BUF_LEN {
					copy(slideBuf, slideBuf[slideLen-STDIO_BUF_LEN:slideLen])
					slideLen -= STDIO_BUF_LEN
				}
			}
		}
		if err != nil {
			if err == io.EOF {
				onEOF()
			}
			return
		}
	}
}

// resolveBackendCommand returns the path to the executable and its initial arguments.
func resolveBackendCommand() (string, []string, string, error) {
	// Look for executable directory first
	exePath, err := os.Executable()
	if err != nil {
		return "", nil, "", fmt.Errorf("resolving executable path: %w", err)
	}
	exeDir := filepath.Dir(exePath)

	// Check if running from a distribution bundle (main.exe / main exists beside desktop binary)
	prodBinary := "main"
	if runtime.GOOS == "windows" {
		prodBinary = "main.exe"
	}
	prodPath := filepath.Join(exeDir, prodBinary)
	if _, err := os.Stat(prodPath); err == nil {
		return prodPath, []string{"--host=127.0.0.1", "--port=18888"}, exeDir, nil
	}

	// Otherwise, check for development workspace root
	// We might be run from `desktop/` or repository root
	candidates := []string{
		".",
		"..",
		filepath.Dir(exeDir),
		filepath.Dir(filepath.Dir(exeDir)),
	}

	for _, cand := range candidates {
		absCand, err := filepath.Abs(cand)
		if err != nil {
			continue
		}
		pyScript := filepath.Join(absCand, "backend", "main.py")
		if _, err := os.Stat(pyScript); err == nil {
			// Found workspace root!
			var pythonExe string
			if runtime.GOOS == "windows" {
				pythonExe = filepath.Join(absCand, "backend", ".venv", "Scripts", "python.exe")
			} else {
				pythonExe = filepath.Join(absCand, "backend", ".venv", "bin", "python")
			}
			if _, err := os.Stat(pythonExe); err != nil {
				return "", nil, "", fmt.Errorf("Python venv not found at %s. Run uv sync --project backend.", pythonExe)
			}
			args := []string{"-u", pyScript, "--host=127.0.0.1", "--port=18888"}
			return pythonExe, args, absCand, nil
		}
	}

	return "", nil, "", fmt.Errorf("cannot locate backend executable or source tree")
}
