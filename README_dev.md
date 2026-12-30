# VCClient Forge - Developer & Build Guide

This guide covers setting up the development environment, running from source, building standalone distributions, and running the automated test suite.

---

## 1. Development Environment Setup

This project uses [uv](https://docs.astral.sh/uv/) for fast, deterministic Python environment and dependency management.

### Prerequisites

1. **[uv](https://docs.astral.sh/uv/)**: Fast, deterministic Python package and environment manager.
   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

   # Linux & macOS
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **[Node.js](https://nodejs.org/) & npm**: Unified task runner and workspace management.
   * Node.js 26 is used in CI.
   * Verified via `node -v` and `npm -v`.

3. **[7-Zip](https://www.7-zip.org/) (`7z`)**: Required for creating standalone `.7z` distributions.
   * **Windows**: `winget install 7zip.7zip` (or install from [7-zip.org](https://www.7-zip.org/)). Ensure `7z` is added to `PATH`.
   * **Ubuntu/Debian**: `sudo apt-get install 7zip`
   * **macOS**: `brew install sevenzip`

4. **System Audio & Desktop Dependencies (Linux only)**: Required by `sounddevice` for host audio I/O and by Wails v3 for GTK4/WebKitGTK 6.0 compilation.
   ```bash
   sudo apt-get update && sudo apt-get install -y libportaudio2 build-essential pkg-config libgtk-4-dev libwebkitgtk-6.0-dev
   ```

5. **Wails v3 Desktop Toolchain**: Required by `npm run build`, `npm run build:desktop`, `npm run dev:desktop`, and `npm run test:desktop`.
   * **Go 1.27+**: Install from [go.dev](https://go.dev/dl/). Verify with `go version`.
   * **Wails v3 CLI**:
     ```bash
     go install github.com/wailsapp/wails/v3/cmd/wails3@v3.1.0
     ```
   * **Desktop Frontend Dependencies**: Installed by `npm run setup:dev` below.
   * **Windows**: Uses pure Go (`CGO_ENABLED=0`) and Microsoft Edge WebView2 Runtime (pre-installed on Windows 10/11). No MSVC or Windows SDK is required.
   * **Linux / macOS**: Compiles with `CGO_ENABLED=1` against GTK4 + WebKitGTK 6.0 (`libgtk-4-dev` and `libwebkitgtk-6.0-dev` on Ubuntu 24.04) or macOS Cocoa/WebKit frameworks.

### Clone and Build Environment

Clone the repository and build the workspace for your target hardware accelerator:

```bash
git clone https://github.com/Maki-Daisuke/vcclient-forge.git
cd vcclient-forge
npm run setup:dev -- --edition nvidia  # Or --edition standard (the default)

# Choose ONE edition matching your development/testing target:
npm run build -- --edition standard  # See README.md for the platform-specific providers
npm run build -- --edition nvidia     # NVIDIA Turing or newer (CUDA 13.x / cuDNN 9)
```

* `npm run build` builds all supported components (`standard` by default): synchronizes locked frontend and desktop frontend npm dependencies when missing or outdated, downloads Go modules as needed, synchronizes Python backend dependencies, builds the Svelte UI in `frontend/dist`, and builds the Wails v3 desktop executable in `desktop/bin/`.
* `npm run setup:dev` installs the locked root, Svelte frontend, and desktop frontend npm dependencies, downloads Go modules, and synchronizes backend dependencies for the selected edition. It does not install system prerequisites such as Node.js, uv, Go, Wails, or Linux system libraries.
* `npm run build -- --edition <edition>` selects the hardware edition (`standard` or `nvidia`). `npm run build:frontend`, `npm run build:desktop`, and `npm run build:backend -- --edition <edition>` synchronize dependencies and build individual components. `npm run build:backend` (also invoked by `npm run setup:dev` and `npm run build`) exports the bundled `backend/vcclient/assets/astraf0.onnx` pitch-estimator asset via `scripts/export_astraf0.py` after synchronizing Python dependencies.
* `npm run clean` removes generated build artifacts, virtual environments (`backend/.venv`, `.venv`), `node_modules` directories (`node_modules`, `frontend/node_modules`, `desktop/frontend/node_modules`), generated assets (`backend/vcclient/assets`), downloaded `modules/`, and caches while preserving `model_dir/`.
* Python 3.14 is automatically downloaded, isolated, and pinned via `.python-version`.
* The lockfile (`backend/uv.lock`) records dependency versions for supported platforms and editions.
* Advanced: You can also synchronize the Python backend directly using `uv sync --project backend --extra <edition> --group build`, then run `uv run --project backend --no-sync python scripts/export_astraf0.py --output backend/vcclient/assets/astraf0.onnx` (or use `npm run build:backend -- --edition <edition>`) to generate `backend/vcclient/assets/astraf0.onnx` before using AstraF0 from source.

---

## 2. Running from Source

You can run the application directly from the repository using npm or the `uv` CLI:

* **npm (Unified)**: Run `npm start`.
* **CLI (Direct)**:
  ```bash
  uv run --project backend python backend/main.py
  ```

Once launched, the Web UI is served at:
```text
http://localhost:18888/
```

On startup Forge downloads missing RVC modules into `modules/`. The UI offers optional samples when the model catalog starts empty and from the Model Upload dialog. [Sample import design](okf/optional-sample-model-import.md)

### Svelte Frontend Development

The UI in `frontend/` uses Svelte 5, TypeScript, and Vite. Its dependencies
are managed separately from the root and desktop frontend packages. From the
repository root, install the locked dependencies and start the Vite server:

```bash
npm --prefix frontend ci
npm run dev:frontend
```

Open the URL printed by Vite, normally `http://127.0.0.1:5173`. For model data
and audio features, start the backend in another terminal. If its dependencies
have not been installed, synchronize the edition for your hardware first:

```bash
npm run build:backend -- --edition standard  # Or nvidia; syncs deps and exports astraf0.onnx
npm start
```

In development and preview, Vite proxies `/api` (including WebSocket connections) to `http://127.0.0.1:18888`.
To use another backend, set `VCCLIENT_BACKEND_URL`
before starting Vite. For example, in PowerShell:

```powershell
$env:VCCLIENT_BACKEND_URL = 'http://127.0.0.1:18889'
npm run dev:frontend
```

The UI reads and updates the backend configuration and models; changes made in
the development UI affect the backend it connects to. Client Mode also requires
browser microphone permission for audio capture.

Run `npm run check:frontend` to check types and `npm run build:frontend` to
build `frontend/dist`. The backend serves that directory, packaging includes it,
and `npm --prefix frontend run preview` serves it through Vite.

For browser tests, install Playwright's Chromium once and run:

```bash
npm --prefix frontend exec -- playwright install chromium
npm run test:frontend
```

Playwright builds the UI and starts Vite preview on port 5174 by default. Set
`PLAYWRIGHT_PORT` if the port is in use, or `PLAYWRIGHT_CHANNEL` to `msedge` or
`chrome` to use an installed browser. Most checks mock API calls. The full-stack
checks start `backend/main.py` with real RVC modules and models and use
Chromium's fake media device for browser capture. They skip when backend
dependencies are missing. Run `npm run build:backend -- --edition standard`
(or `nvidia`) to install them. The native audio case also requires suitable
PortAudio input and output devices.

See the [frontend architecture](okf/frontend-architecture-and-roadmap.md) for the source layout and API integration.

### Desktop Host (Wails v3)

The desktop host lives in `desktop/`. Complete the Wails v3 toolchain setup under [Prerequisites](#prerequisites) before running these commands.

```bash
npm ci
npm --prefix frontend ci
npm --prefix desktop/frontend ci
uv sync --project backend --extra standard   # Or nvidia; choose one hardware edition
npm run dev:desktop
```

In development, the host uses the Python interpreter in `backend/.venv`.
See the [desktop host architecture](okf/migrating-desktop-host-from-tauri-to-wails.md#current-desktop-host) for startup, navigation, and WebView behavior.

`npm run test:desktop` builds the bootstrap UI and runs the desktop Go tests (covering backend supervision and the `--remote` TCP proxy). To run the Go tests directly after building the bootstrap UI, use `go -C desktop test -v ./...`. `npm run build:desktop` produces the desktop executable (`desktop/bin/vcclient-forge.exe` on Windows, `desktop/bin/vcclient-forge` on Linux/macOS).

---

## 3. Building Standalone Portable Packages

Build commands are defined once in `package.json`. `npm run build` uses `scripts/build.js` to invoke `build:frontend`, `build:desktop`, and `build:backend` in order, forwarding `--edition` to the backend task. `scripts/build_backend.py` synchronizes backend dependencies for the target edition during development. Standalone distribution packaging is handled by `npm run package` (via `scripts/build_package.py`), which freezes the backend with PyInstaller **onedir** mode, validates prerequisites, bundles desktop/frontend assets, and optionally archives the package:

```bash
# Build all components, then package the SAME edition:
npm run build -- --edition standard
npm run package -- --edition standard

# NVIDIA example:
npm run build -- --edition nvidia
npm run package -- --edition nvidia

# Standalone packaging CLI:
uv run --no-project --python 3.14 python scripts/build_package.py --edition standard
uv run --no-project --python 3.14 python scripts/build_package.py --edition nvidia
```

* `--edition <edition>`: Target edition (`standard`, `nvidia`, default: `standard`).
* `--output-dir <path>`: Destination directory for artifacts (default: `dist/`).
* `--skip-archive`: Create the uncompressed package folder without archiving to `.7z`.
* `--python-version <version>`: Build-environment version (default: `3.14`). Use the same value when building and packaging.

Packages always include the compiled desktop binary (`desktop/bin/vcclient-forge.exe` on Windows, `desktop/bin/vcclient-forge` on Linux/macOS). Missing desktop/backend executables, runtime files, UI assets (including split JavaScript and images), launchers, or license/readme files abort packaging **before creating the output directory**. The backend build records file names and sizes in `backend-manifest.json`; missing or truncated recorded files require rebuilding. Existing pre-split build outputs without this manifest also need rebuilding.

Build environments and PyInstaller analysis files live under `build/packaging/<platform>-<edition>_<python>/`. PyInstaller and its hooks are locked in the backend's `build` dependency group, separate from production and development dependencies. Build on each target operating system; PyInstaller does not cross-compile these distributions.

Archives are created as `dist/vcclient-<os>-<arch>-<edition>-v<VERSION>.7z` on all supported platforms:

The version comes from the root `package.json`'s `version` field. An optional leading `v` is removed before constructing the name so the filename contains only one `v` prefix.

```text
vcclient-<os>-<arch>-<edition>-v<VERSION>/
   vcclient-forge(.exe)     # Desktop host executable (vcclient-forge.exe on Windows, vcclient-forge on Linux/macOS)
   main(.exe)               # Frozen backend executable (main.exe on Windows, main on Linux/macOS)
   _internal/               # Python, stdlib, extension modules, shared libraries
   frontend/dist/           # Web UI and license notices
   modules/                 # Downloaded inference modules (initially empty)
   model_dir/               # User models (initially empty)
   start.bat / start.sh    # Backend launchers
   MacStart.command        # macOS desktop launcher
   README.md / README.txt / README_ja.txt / LICENSE
```

End users extract the **entire directory** and launch `vcclient-forge.exe` (Windows) or `./vcclient-forge` (Linux/macOS), without installing Python or CUDA toolkits. Backend-only entry points (`main.exe` / `main`, `start.bat`, or `start.sh`) remain available. Frozen startup sets the working directory to the executable's directory, keeping downloaded models, settings, and logs beside the executable, outside `_internal`. The launchers run only the bundled backend (`main.exe` on Windows, `main` on Linux/macOS); developers use `npm start`.

Existing package folders and archives are never overwritten: use a new `--output-dir` for another build. Archive creation fails when the result is 2 GiB or larger.

For an import/startup check without starting a server or downloading models, use `main.exe --help` (`./main --help` on Linux/macOS). Real-time audio conversion has been verified on physical hardware across Windows (NVIDIA TensorRT-RTX and CUDA, Intel Arc GPU via OpenVINO, AMD via DirectML, and AVX-512 CPU) and macOS (Apple Silicon M2 via MLX).

---

## 4. Automated Testing & Code Quality

### Running Tests

Automated tests cover frontend (type checking + Playwright browser tests), backend (type checking + pytest), and desktop suites, with a unified `npm test` runner:

```bash
# Run all tests (frontend typecheck/Playwright, backend typecheck/pytest, desktop Go):
# Locally skips Playwright if Chromium is absent and PLAYWRIGHT_CHANNEL is unset.
npm test

# Run frontend checks or Playwright tests explicitly:
npm run check:frontend
npm run test:frontend

# Run backend tests only (mypy type checking + pytest):
npm run test:backend

# Run desktop bootstrap tests only:
npm run test:desktop

# Or run pytest directly via uv:
uv run --project backend pytest backend/tests
```

Test coverage includes:
* Import verification across server modules and inferencers.
* Graceful shutdown and WebSocket connection/disconnection lifecycle (`/api/ws/status`, `/api/ws/audio`).
* Domain REST API endpoints, concurrency/state guards, and unsupported-route handling.
* Web frontend static file delivery (`/`) and full-stack Playwright E2E checks against `backend/main.py`.
* Isolated `export-onnx` conversion, RVC embedder metadata/selection, RNNoise and passthrough input DSP, and pitch estimation pipelines (RMVPE, FCPE).
* Desktop bootstrap supervision, `--remote` TCP proxy, Windows power-throttling opt-out, and navigation handling.

### Static Type Checking

Static type analysis is powered by [mypy](https://mypy.readthedocs.io/) configured via `backend/pyproject.toml` (targeting Python 3.14):

```bash
# Run type checks across configured modules
npm run typecheck:backend

# Or directly via uv:
uv run --project backend mypy --config-file backend/pyproject.toml
```

### Linting & Formatting

Backend formatting and linting are powered by [Ruff](https://docs.astral.sh/ruff/) configured via `backend/pyproject.toml` (targeting Python 3.14):

```bash
# Check for lint issues
npm run lint

# Automatically fix lint issues
npm run lint:fix

# Format code
npm run format

# Verify formatting without modifying files
npm run format:check
gofmt -l desktop
```

---

## 5. CI/CD Architecture

Continuous integration and automated release workflows are configured in `.github/workflows/`:

* **`ci.yml`**: Runs Ruff linting, Ruff/Go formatting checks, the unified `npm test` suite (frontend checks, Playwright Chromium browser tests, backend `mypy`/`pytest`, and desktop Go tests), and the desktop build on pushes and pull requests. The main matrix covers Ubuntu 24.04, Ubuntu 26.04, Windows, and macOS; the NVIDIA job runs `npm run test:backend` on a self-hosted Linux ARM64 runner.
* **`release.yml`**: Builds portable packages for all matrix editions when a version tag (`v*`) is pushed, attaching the archives to GitHub Releases. It can also be started manually from the GitHub Actions **Release Builds** page by selecting a branch, or with `gh workflow run release.yml --ref forge`. A branch run uploads the packages as workflow artifacts without publishing a release; artifacts are retained for seven days.

---

## 6. Project Structure Overview

```text
vcclient-forge/
├── backend/                    # Python / uv workspace
│   ├── main.py                 # Backend application entry point (FastAPI REST + WebSocket)
│   ├── pyproject.toml          # Python package metadata, dependencies, extras, and tool configs
│   ├── uv.lock                 # Deterministic dependency lockfile (Python 3.14)
│   ├── .python-version         # Pinned Python version (3.14)
│   ├── tests/                  # Pytest test suite
│   └── vcclient/               # Core application package
│       ├── device/             # Unified hardware discovery, execution providers, and runtime initialization
│       ├── server/             # FastAPI REST and WebSocket servers (graceful shutdown)
│       └── voice_changer/      # Audio pipeline, inferencers, and model management
├── desktop/                    # Wails v3 (Go) cross-platform desktop host
│   ├── main.go                 # Application window, asset server, and startup orchestration
│   ├── backend.go              # Local Python backend process resolution and supervision
│   ├── proxy.go                # Layer-4 localhost TCP proxy (--remote <host:port>)
│   ├── sys_windows.go          # Windows power-throttling opt-out, hidden console & process-tree termination
│   ├── sys_other.go            # Linux / macOS signal-based process termination
│   ├── supervisor_test.go      # Go unit tests for backend discovery, readiness, and priority helpers
│   ├── proxy_test.go           # Go unit tests for the --remote TCP proxy
│   ├── Taskfile.yml            # Wails v3 cross-platform task definitions
│   ├── build/                  # Platform-specific Taskfiles (windows, linux, darwin), icons, and config
│   └── frontend/               # Embedded bootstrap UI (Vite + TypeScript + xterm.js)
├── frontend/                   # Frontend workspace
│   └── dist/                   # Built Web UI assets (.gitignored)
├── okf/                        # Open Knowledge Format architectural documentation
├── scripts/
│   ├── build.js                # Invokes component npm tasks without duplicating their commands
│   ├── build_backend.py        # Synchronizes backend dependencies for the selected edition
│   ├── build_package.py        # Freezes the backend and packages all components (under 2 GiB)
│   ├── clean.js                # Workspace cleaning script
│   ├── sync_npm_deps.js        # Synchronizes locked npm dependencies when missing or outdated
│   └── test.js                 # Runs frontend, backend, and desktop test suites for npm test
├── package.json                # Root task runner (npm start, npm test, etc.)
└── start.bat / start.sh        # Portable-package executable launchers
```
