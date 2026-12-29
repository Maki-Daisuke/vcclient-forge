---
type: concept
title: "Modern Runtime, Toolchain, and Build System"
description: "How VCClient Forge establishes deterministic builds, modern Python tooling, and cross-platform workflows."
tags: [uv, python, toolchain, packaging, onnxruntime, cuda]
timestamp: 2026-10-14T12:28:00Z
---

# Modern Runtime, Toolchain, and Build System

## 1. Deterministic Python Management with `uv`

Upstream distributions relied on bundled standalone Python embeds or instructions requiring manual Anaconda/virtual environment setup. VCClient Forge standardizes on [`uv`](https://docs.astral.sh/uv/):

- **Python Version**: Strictly pinned to a specific Python version for each development/runtime baseline; update the pin as the project deliberately moves to newer Python releases.
- **Lockfile Integrity**: All dependency trees are locked deterministically in `uv.lock`.
- **Fast Virtualenvs**: `uv sync` provisions an isolated environment from the cross-platform lockfile. Installed artifacts remain platform- and Python-specific.

## 2. Modern Python & NumPy 2.x Audio Pipeline

VCClient Forge moves beyond the original distribution's Python 3.10 stack and uses NumPy 2.x. Runtime versions are pinned in project configuration and the lockfile. These upgrades modernize the supported toolchain; performance and latency benefits should be established with application-specific benchmarks:

- **NumPy 2.x**: Provides optimized array kernels, including CPU SIMD implementations where supported. Measure the operations and target platforms used by the audio pipeline before attributing end-to-end latency improvements.
- **Current CPython**: Use the project's pinned Python release and validate compatibility/performance as that pin advances.
- **CPU Inference**: ONNX Runtime CPUExecutionProvider is available as a backend; its throughput and scheduling impact depend on model, thread settings, and hardware.

### Why Keep the Backend in Python Instead of Another Language

Forge inherits Python from upstream `w-okada/voice-changer`, and keeps the audio/inference backend in Python rather than rewriting it in a systems language such as Rust or C++. In an RVC pipeline, performance depends primarily on running ONNX models efficiently inside native ONNX Runtime and accelerator Execution Providers rather than on host-language execution speed. Tracking the newest ONNX Runtime and provider optimizations without maintaining custom per-platform binaries requires official prebuilt upstream distribution; C++ and Python are ONNX Runtime's primary ecosystems for this, whereas rewriting the Python orchestration layer in C++ raises multi-platform portability and maintenance costs with limited gain once the heavy math executes inside ONNX Runtime. Using Python with official PyPI binaries and Execution Provider wheels lets Forge adopt upstream runtime and hardware optimizations directly while keeping cross-platform packaging manageable.

## 3. Pure-ONNX Architecture and CUDA 13 Support

VCClient Forge runs real-time inference on ONNX Runtime without PyTorch in the audio path:

- **NVIDIA Edition (`nvidia` extra)**: Combines `onnxruntime-gpu` (`CUDAExecutionProvider` for Turing and newer GPUs) and `onnxruntime-ep-nv-tensorrt-rtx-cu13` (`NvTensorRTRTXExecutionProvider` with CUDA Graph acceleration for RTX 30 series / Ampere and newer GPUs) with unified CUDA 13 runtime wheels (`nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-cufft`, `nvidia-cuda-runtime`, `nvidia-curand`) across Windows x64, Linux x64, and Linux ARM64.
- **Hardware Acceleration Runtime Hook**: [`runtime_env.py`](../backend/vcclient/device/runtime_env.py) delegates to [`vcclient.device.providers`](../backend/vcclient/device/providers/) (`tensorrt_rtx.py`, `cuda.py`, `openvino.py`, `directml.py`, `mlx.py`, `webgpu.py`) to locate and preload CUDA/cuDNN runtime libraries and register TensorRT-RTX, OpenVINO, macOS MLX, and Linux WebGPU Execution Provider plugins via `os.add_dll_directory`, `onnxruntime.preload_dlls`, and `onnxruntime.register_execution_provider_library`, avoiding manual system-wide CUDA or OpenVINO installations.
- **Hardware Backends & Native Input DSP**: Supports TensorRT-RTX, CUDA, OpenVINO (CPU/GPU/NPU), DirectML (Windows), MLX (macOS 14+ Apple Silicon via `onnxruntime-ep-mlx`), Linux WebGPU over Vulkan (`onnxruntime-ep-webgpu`, requiring system `libvulkan.so.1` and a Vulkan GPU driver), and CPU (`CPUExecutionProvider`). Optional RNNoise input noise suppression loads `pyrnnoise`'s native shared library (`rnnoise.dll` / `librnnoise.so` / `librnnoise.dylib`) directly via `ctypes`.

## 4. Hybrid Task Runner via `package.json`

To bridge developer experience between the Node.js/Web frontend ecosystem and Python backend services, `package.json` acts as the unified task runner:

| Command                  | Action                                                 | Implementation                                                      |
| ------------------------ | ------------------------------------------------------ | ------------------------------------------------------------------- |
| `npm run setup:dev`      | Install locked npm/Go/Python dependencies for dev      | `npm ci && npm --prefix frontend ci && npm --prefix desktop/frontend ci && go -C desktop mod download && npm run build:backend --` |
| `npm start`              | Launch VCClient from source                            | `uv run --project backend python backend/main.py`                   |
| `npm test`               | Run frontend, backend, and desktop tests (skips Playwright locally if Chromium is absent) | `node scripts/test.js`                                              |
| `npm run lint`           | Lint with Ruff                                         | `uv run --project backend ruff check backend`                       |
| `npm run lint:fix`       | Auto-fix lints                                         | `uv run --project backend ruff check --fix backend`                 |
| `npm run format`         | Format backend Python and desktop Go                   | `uv run --project backend ruff format backend && gofmt -w desktop`  |
| `npm run format:check`   | Check backend Python formatting without modifying      | `uv run --project backend ruff format --check backend`              |
| `npm run clean`          | Clean build artifacts, venv, `node_modules`, and caches | `node scripts/clean.js`                                             |
| `npm run build`          | Invoke frontend, desktop, and backend npm tasks        | `node scripts/build.js`                                             |
| `npm run build:frontend` | Sync locked frontend deps when needed and build Svelte 5 assets | `node scripts/sync_npm_deps.js frontend && npm --prefix frontend run build --` |
| `npm run check:frontend` | Run Svelte / TypeScript type checking                  | `npm --prefix frontend run check`                                   |
| `npm run test:frontend`  | Run Playwright browser tests                           | `npm --prefix frontend test`                                        |
| `npm run build:desktop`  | Build Wails v3 desktop executable                      | `wails3 task --dir desktop build`                                   |
| `npm run test:desktop`   | Build desktop bootstrap UI and run Go tests            | `npm --prefix desktop/frontend run build && cd desktop && go test .` |
| `npm run build:backend`  | Sync backend deps and export bundled `astraf0.onnx`    | `uv run --no-project --python 3.14 python scripts/build_backend.py` |
| `npm run test:backend`   | Run backend `mypy` typecheck and `pytest` suite        | `uv run --project backend mypy --config-file backend/pyproject.toml && uv run --project backend pytest backend/tests` |
| `npm run package`        | Freeze backend (onedir) and package standalone archive | `uv run --no-project --python 3.14 python scripts/build_package.py` |

## 5. Portable Packaging Pipeline (`scripts/build_package.py`)

Build and sync artifacts first, then package into standalone distributions:

```bash
# Build standard components (default), then package:
npm run build
npm run package

# Build standalone NVIDIA package (under 2 GiB):
npm run build -- --edition nvidia
npm run package -- --edition nvidia
```

Build command definitions live only in `package.json`; `scripts/build.js` invokes the named component tasks rather than maintaining another set of frontend/desktop commands in Python. The backend development task `scripts/build_backend.py` synchronizes backend dependencies for the target edition and runs `scripts/export_astraf0.py` to generate the bundled `backend/vcclient/assets/astraf0.onnx` asset. The standalone packaging pipeline `scripts/build_package.py` synchronizes an isolated edition-specific build environment under `build/packaging/<platform>-<edition>_<python>/`, exports `astraf0.onnx` into `build_dir/assets/astraf0.onnx` and bundles it via PyInstaller `--add-data` under `vcclient/assets/`, runs PyInstaller in **onedir** mode (bundling only `pyrnnoise`'s native RNNoise shared library while excluding `pyrnnoise`, `audiolab`, `av`, and `matplotlib`), validates prerequisites, and packages the desktop binary (`vcclient-forge.exe` on Windows, `vcclient-forge` on Linux/macOS) and frozen backend into a `.7z` archive. The distribution contains `main.exe` (or `main`) and `_internal/` with Python, its standard library, and required dependencies; it does not ship a virtual environment. Frontend assets and writable model/settings directories stay beside the executable, with `vcclient-forge.exe` / `vcclient-forge` alongside them. The optional `.7z` archive is written to `dist/` and must be smaller than 2 GiB. Existing artifacts are protected; select a new `--output-dir` when repackaging instead of cleaning user data.

For the full architectural analysis on achieving a sub-2GB portable distribution for direct GitHub Releases hosting, see **[Sub-2GB Portable Distribution and Packaging Architecture](./sub-2gb-portable-distribution-and-packaging.md)**.
