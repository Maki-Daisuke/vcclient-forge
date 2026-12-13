---
title: "Inversion of Control: Client-Driven Architecture and Process Lifecycle"
date: "2026-10-22"
author: "VCClient Forge Team"
category: "Architecture & Engineering Decisions"
tags:
  - architecture
  - inversion-of-control
  - process-lifecycle
  - backend
  - wails
  - desktop
  - signal-handling
  - simplification
---

# Inversion of Control: Client-Driven Architecture and Process Lifecycle

## Executive Summary

VCClient Forge fundamentally redesigns the relationship between the client UI and the Python backend. In legacy `w-okada/voice-changer`, the Python backend was the monolithic master: it launched web browsers, spawned desktop shells, monitored standard input loops, and attempted to manage its own client's lifecycle.

Forge **inverts this control hierarchy**:

1. **Pure HTTP/WebSocket Server**: The Python backend serves voice-conversion endpoints and audio streaming (plus an isolated `export-onnx` CLI subcommand used in a short-lived subprocess during `.pth` import). It never launches browsers, spawns UIs, or monitors `stdin`.
2. **Client-Driven Lifecycle**: The user-facing launcher—the Wails v3 desktop binary (`vcclient-forge.exe` on Windows, `vcclient-forge` / `MacStart.command` on Linux and macOS) or `start.bat` / `start.sh` for web-browser and headless workflows—owns and manages the backend process.
3. **Standard OS Signals and Two-Stage Shutdown**: Custom stdin polling loops are replaced by standard OS signals (`SIGINT`, `SIGTERM`, and Windows `SIGBREAK`), backed by a two-stage Ctrl+C handler that forces immediate process exit via `os._exit(1)` if cleanup hangs.

This architectural inversion removed hundreds of lines of dead weight, eliminated unneeded external dependencies (`fire`), and established clean, standardized process lifecycle management.

---

## 1. Background: The Legacy "Python-Centric" Anti-Pattern

In legacy `w-okada/voice-changer` v2.0.78-beta, the Python entry point (`main.py`) had accumulated excessive and tangled responsibilities:

```
[Legacy Master/Slave Model]
                   ┌───────────────────────────┐
                   │   Python backend (main)   │
                   │  - Launches web server    │
                   │  - Spawns browser / UI    │
                   │  - Polls stdin loop       │
                   └─────────────┬─────────────┘
                                 │
           ┌─────────────────────┴─────────────────────┐
           ▼                                           ▼
┌──────────────────┐                        ┌──────────────────┐
│ client_launcher  │                        │ desktop_control  │
│ (opens browser / │                        │ (polls stdin for │
│  native shell)   │                        │  shutdown string)│
└──────────────────┘                        └──────────────────┘
```

This design suffered from several architectural defects:

1. **Responsibility Inversion**: A web server should never be responsible for opening user browsers or supervising desktop windows. Doing so required complex flags (`--launch_client`, `--desktop_control`) and messy process-spawning logic.
2. **Fragile Shutdown Mechanism (`desktop_control.py`)**: To let external callers stop the server, legacy code spun up a dedicated background thread polling `sys.stdin.readline()` for `q\n` or `close\n`. If stdin was closed, redirected, or detached (common in GUI runners or background services), the thread spun out of control or blocked process termination.
3. **Extraneous Dependencies and Dead CLI Commands**: `main.py` relied on Google's `fire` library to expose subcommands (`rest_client`, `convert_file`, `cui`, `module_download`). Several of these were unimplemented stubs, yet they added startup overhead and dependency baggage.

---

## 2. Inversion of Control: Separation of Concerns

Forge establishes strict boundaries: **Python is strictly a server; launchers are clients.**

```
[Forge Architecture: Client-Driven Lifecycle]

    Desktop App User (Win / macOS / Linux)        Web Browser / Headless User
  ┌─────────────────────────────────┐           ┌──────────────────────────┐
  │ vcclient-forge(.exe) (Wails v3) │           │   start.sh / start.bat   │
  └────────────────┬────────────────┘           └────────────┬─────────────┘
                   │ Spawns & monitors                       │ Spawns backend &
                   │ child process                           │ opens default browser
                   ▼                                         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │                     Python Backend (main.py)                     │
  │       - Parses CLI with standard argparse (--host, --port)       │
  │       - Listens for OS termination signals (SIGINT/SIGTERM)      │
  │       - Serves pure HTTP REST API and WebSocket audio/status streams │
  └──────────────────────────────────────────────────────────────────┘
```

### Architectural Responsibilities

| Component | Responsibility | Does NOT Do |
| :--- | :--- | :--- |
| **Wails Desktop (`vcclient-forge.exe` / `vcclient-forge`)** | Supervise backend child process (or proxy `--remote`); display bootstrap loading screen with xterm.js terminal; navigate WebView to server URL upon readiness; terminate child on window close. | Implement audio DSP or model inference directly. |
| **Shell Launchers (`start.bat`, `start.sh`)** | Start backend binary; wait briefly; launch system default browser pointing to `http://127.0.0.1:18888/`. | Contain application logic or Python wrappers. |
| **Python Backend (`main.py`)** | Initialize audio devices; load ONNX pipelines; bind HTTP/WebSocket server; handle graceful OS signals; run isolated `export-onnx` subprocesses on `.pth` import. | Launch browsers; manage UI windows; poll stdin; generate SSL keys. |

---

## 3. User Entry Points

With control inverted, each launch mode has a single entry point:

### Desktop App (Windows / macOS / Linux)
- **Action**: Double-click `vcclient-forge.exe` (Windows), run `MacStart.command` (macOS), or run `./vcclient-forge` (Linux).
- **What happens**:
  1. Wails launches immediately and shows a lightweight native bootstrap screen with an embedded xterm.js terminal.
  2. Wails spawns the backend process (`python backend/main.py` in dev or `main.exe` / `main` in package) with stdout/stderr pipes.
  3. Wails captures stdout/stderr, pushes real-time `backend-log` events, and displays them via xterm.js with ANSI formatting.
  4. Once stdout outputs `Application: http://localhost:18888`, Wails triggers `backend-ready` and navigates its WebView to the application.

### Web Browser Workflow (Windows / macOS / Linux)
- **Action**: Run `start.bat` (Windows) or `./start.sh` (Linux / macOS).
- **What happens**:
  1. The script initiates background browser opening (`start`, `open`, or `xdg-open` targeting `http://localhost:18888/`).
  2. The script executes the bundled backend executable (`main.exe` or `main`).
  3. The launcher opens the browser at the default URL. If the backend is still initializing, reload the page once the server is ready.

### Developers / Advanced Automation
- **Action**: `uv run --project backend python backend/main.py [--host 0.0.0.0] [--port 18888]`
- Standard CLI argument parsing (`argparse`) without external CLI framework dependencies (also providing `main.py export-onnx` for isolated `.pth` conversion).

### Headless Linux

Run the packaged `./main` or the source backend directly. Use Client Mode to handle audio on the client when the server has no local audio devices. See [remote desktop access](./remote-backend-tcp-proxy-architecture.md) for the desktop proxy option.

---

## 4. Process Lifecycle and Shutdown Architecture

Terminating a real-time voice changer requires releasing audio hardware devices (PortAudio / WASAPI / CoreAudio streams) and stopping inference threads without crashing or leaving orphaned processes.

Forge replaces custom stdin loops with standard OS signals and introduces a **two-stage shutdown protocol**:

```
                                [Shutdown Triggered]
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
   [Graceful Shutdown Signals]                        [Direct Process Kill]
   - Terminal 1st Ctrl+C (SIGINT)                     - Wails window close (`CTRL_C_EVENT` / `taskkill`)
   - Process termination (SIGTERM)                    - OS SIGKILL / TerminateProcess
   - Windows supervisor (SIGBREAK)                               │
                 │                                               │
                 ▼                                               │
  ┌──────────────────────────────────────────────┐               │
  │          Graceful Shutdown Initiated         │               │
  │  - Reset signal handlers (SIG_DFL)           │               │
  │  - Stop audio callback queue (PortAudio)     │               │
  │  - Stop VCServer / uvicorn                   │               │
  │  - Release ONNX sessions & memory            │               │
  └──────────────────────┬───────────────────────┘               │
                         │                                       │
           ┌─────────────┴─────────────┐                         │
           │ Normal completion         │ 2nd Ctrl+C pressed      │
           ▼                           ▼                         │
  [Clean Process Exit (0)]    ┌─────────────────┐                │
                              │ KeyboardInterrupt│               │
                              │  -> os._exit(1) │                │
                              └────────┬────────┘                │
                                       │                         │
                                       ▼                         ▼
                                ┌───────────────────────────────────┐
                                │           Process Exits           │
                                └───────────────────────────────────┘
```

### Signal Handling Matrix

1. **`SIGINT` (Ctrl+C)**:
   - Handled on all platforms. Triggers `app_status.stop_app()`, which cleanly drains audio buffers, shuts down uvicorn, and stops the conversion loop.
2. **`SIGTERM` (Termination request)**:
   - Handled on POSIX platforms (Linux, macOS, container stops, systemd). While Windows MSVC CRT defines `SIGTERM` as a constant, Windows provides no OS-level mechanism to deliver `SIGTERM` across processes (on Windows, Python's `os.kill(pid, signal.SIGTERM)` maps directly to Win32 `TerminateProcess`, which immediately halts the process without running signal handlers).
3. **`SIGBREAK` (`CTRL_BREAK_EVENT`)**:
   - Registered on Windows. Because Windows cannot deliver cross-process `SIGTERM`, Windows process supervisors rely on `CTRL_BREAK_EVENT` to request cooperative, graceful child termination.

### Fail-Safe Two-Stage Ctrl+C

In terminal environments, if a background device driver or thread deadlocks during shutdown, a script that catches `SIGINT` can leave the user trapped. Forge implements a resilient two-stage approach:

1. **Stage 1 (Normal Ctrl+C)**: The signal handler resets signals to `SIG_DFL` and flags `stop_app()`. The console prints:
   ```text
   terminate vcclient... (press Ctrl+C again to force exit)
   ```
2. **Stage 2 (Emergency Force Exit)**: If the user presses Ctrl+C a second time while `stop_app()`, `vcserver.stop()`, or PortAudio cleanup is executing, the `except KeyboardInterrupt` block catches it immediately and calls `os._exit(1)`:
   ```python
   try:
       app_status.stop_app()
       vcserver.stop()
       VoiceChanger.get_instance().stop_convert_chunk_bulk()
   except KeyboardInterrupt:
       print("\nforce exit vcclient.")
       os._exit(1)
   ```

### Windows Background Scheduling & Audio Priority

To prevent Windows from throttling conversion threads when the Wails desktop window is minimized or occluded:

1. **Power Throttling Opt-Out on Startup**: Both the Wails desktop host (`disablePowerThrottling()` in [`desktop/sys_windows.go`](../desktop/sys_windows.go), called from [`desktop/main.go`](../desktop/main.go)) and the Python backend (`disable_power_throttling()` in [`process_priority.py`](../backend/vcclient/process_priority.py), called from [`backend/main.py`](../backend/main.py)) invoke `SetProcessInformation(ProcessPowerThrottling)` separately for `PROCESS_POWER_THROTTLING_EXECUTION_SPEED` (`0x1`) and `PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION` (`0x4`).
2. **Backend Process Priority**: `set_above_normal_priority()` in [`process_priority.py`](../backend/vcclient/process_priority.py) raises the Windows backend process to `ABOVE_NORMAL_PRIORITY_CLASS` (`0x00008000`) at startup without downgrading already-higher classes (`HIGH_PRIORITY_CLASS`, `REALTIME_PRIORITY_CLASS`).
3. **Conversion Worker MMCSS & Timer Resolution**: `realtime_audio_thread()` wraps the active conversion worker loop (`VoiceChanger.convert_chunk_bulk_internal()` in [`voice_changer.py`](../backend/vcclient/voice_changer/voice_change_manager/voice_changer.py)) with Windows MMCSS `"Pro Audio"` thread registration (`AvSetMmThreadCharacteristicsW`) and `timeBeginPeriod(1)`, reverting both cleanly on exit.

---

## 5. Acceptance Criteria & Verification

The inversion of control and lifecycle refactoring is verified through automated test suites across all target operating systems:

- **Signal and Argument Verification**: `test_main_starts_server_with_parsed_arguments` validates that `main.py` accepts CLI options without `fire` and correctly dispatches host/port parameters.
- **Desktop Process Supervision**: `desktop/supervisor_test.go` validates Wails's bootstrap lifecycle, readiness reporting, and error handling.
- **Readiness Detection**: `desktop/supervisor_test.go` unit tests verify that output stream monitoring reliably detects readiness from stdout lines matching `Application: http://localhost:18888` without capturing stderr or deadlocking.
- **Windows Priority & Power Throttling**: `backend/tests/test_process_priority.py` and `TestDisablePowerThrottling` in `desktop/supervisor_test.go` verify power throttling opt-out, process priority guards, and `realtime_audio_thread()` wrapping around conversion execution.
