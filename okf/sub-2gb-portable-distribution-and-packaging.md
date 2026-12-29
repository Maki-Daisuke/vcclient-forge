---
title: "Sub-2GB Portable Distribution and Packaging Architecture"
date: "2026-10-16"
author: "VCClient Forge Team"
category: "Architecture & Engineering Decisions"
tags:
  - packaging
  - distribution
  - github-releases
  - cuda
  - onnxruntime
  - optimization
  - ux
---

# Sub-2GB Portable Distribution and Packaging Architecture

## Executive Summary

One of the foundational design objectives of **VCClient Forge** is to deliver a standalone portable distribution that can be run directly after extraction.

Crucially, VCClient Forge establishes a strict engineering constraint: **every portable distribution package (including the `nvidia` edition's CUDA and TensorRT-RTX runtime dependencies) must remain strictly under 2.00 GiB (2,147,483,648 bytes)**. This constraint enables direct hosting and automated release deployments on GitHub Releases, eliminating the multi-gigabyte bloat that likely drove upstream to rely on third-party hosting platforms like Hugging Face.

Through pure-ONNX inference, CPU-only PyTorch relegation, selected NVIDIA runtime dependencies, selective native binary extraction, and multi-threaded 7z (LZMA2) packaging, the historical Windows `cuda` **PyInstaller onedir** distribution measured on 2026-10-19 (prior to adding the `~105.7 MB` `onnxruntime-ep-nv-tensorrt-rtx-cu13` wheel in the `nvidia` edition and the native RNNoise shared library) was **1,318,130,525 bytes (1257.1 MiB / 1.228 GiB)**, including the Python interpreter and standard library. [`scripts/build_package.py`](../scripts/build_package.py) enforces `MAX_ARCHIVE_BYTES = 2 * 1024**3` on every release build and rejects archives at or above 2 GiB.

---

## 1. Context: The "2GB Barrier" & Upstream Bloat

### Upstream Distribution via Hugging Face: The Presumed Reason

The original `w-okada/voice-changer` distributions were provided primarily via Hugging Face rather than GitHub Releases. It is presumed that the technical reason behind that choice was the package size:

- Upstream bundled a full CUDA-enabled PyTorch distribution (`torch`, `torchaudio`, and comprehensive NVIDIA CUDA/cuDNN shared libraries). The CUDA-enabled PyTorch runtime alone (especially monolithic shared libraries like `torch_cuda.dll` exceeding 1.5 GB uncompressed) generated an enormous disk footprint.
- As a result, distribution archives consistently ballooned over **3 GiB**.
- Because **GitHub Releases enforces a strict 2.00 GiB per-asset limit**, hosting these massive binaries directly on GitHub Releases was technically impossible, making external hosting on Hugging Face the practical necessity.

### The Downside of External Hosting

External hosting introduced substantial UX friction and maintenance overhead:

1. **User Confusion**: Non-technical users often struggled to identify the correct file to download amidst numerous branches, model checkpoints, and fragmented versions on Hugging Face.
2. **Broken CI/CD Automation**: Release pipelines could not publish standard GitHub Release assets automatically via straightforward GitHub Actions workflows.
3. **Bandwidth & Storage Inefficiency**: Users were forced to download gigabytes of unused PyTorch training kernels and redundant framework binaries just to perform real-time inference.

**VCClient Forge Core Directive:**

> _"If a feature or library is not strictly required for real-time inference, it must not be in the runtime bundle. Distribution must fit within standard GitHub Releases."_

---

## 2. Core Architectural Breakthroughs for Sub-2GB Packaging

Achieving a sub-2GB NVIDIA portable distribution is built on five architectural decisions:

```
+-------------------------------------------------------------------------------+
|                       Core Architectural Pillars                              |
+-------------------------------------------------------------------------------+
|  1. Pure-ONNX Inference & Native C DSP  --> No Torch or heavy AV stacks       |
|  2. CPU-Only PyTorch Subprocess         --> ~118 MB vs 2.5 GB+ CUDA Torch     |
|  3. Surgical NVIDIA & Native Extraction --> Only required ORT/TRT/RNNoise libs|
|  4. Native Wails v3 Desktop Binary      --> ~10 MB Go host via OS webview     |
|  5. PyInstaller onedir + 7z (LZMA2)     --> Self-contained archive < 2 GiB    |
+-------------------------------------------------------------------------------+
```

### 1. Pure-ONNX Inference Pipeline & Native C DSP (Torch-Free)

All runtime neural inference components—RVC voice conversion, RMVPE/FCPE/AstraF0 pitch estimation (with `astraf0.onnx` bundled at ~4.46 MiB), and ContentVec / Japanese HuBERT feature extraction—run on **ONNX Runtime and NumPy**, while sinc resampling (`samplerate`) and RNNoise input noise suppression run directly against native C libraries. Not a single runtime inference tensor passes through PyTorch.

### 2. CPU-Only PyTorch for In-Place Model Export

PyTorch is retained strictly as an offline utility for the automatic `.pth` ➡ `.onnx` in-place exporter. Because model export is run only once upon importing a voice slot and is not latency-critical:

- PyTorch is pinned to its **CPU-only build (`torch==2.*+cpu`)**, requiring only ~118 MB.
- Heavy companion libraries (`torchaudio`, `torchfcpe`, `torchvision`) are removed.
- The server process never imports PyTorch; `.pth` conversion runs in an isolated `main export-onnx` CLI subprocess so PyTorch's bundled OpenMP runtime (`libomp`) does not conflict with FAISS in the server process and exporter memory is released when conversion completes.

### 3. Surgical NVIDIA & Native Library Selection

ONNX Runtime GPU (`onnxruntime-gpu`) and TensorRT-RTX (`onnxruntime-ep-nv-tensorrt-rtx-cu13`) require specific CUDA/cuDNN and TensorRT-RTX libraries rather than the full PyTorch CUDA toolkit, and `pyrnnoise` pulls transitive Python audio/plotting packages (`audiolab`, `av`, `matplotlib`) that are unneeded when calling the native RNNoise C ABI directly:

- **NVIDIA edition (`--edition nvidia`)**: Bundles unified CUDA 13 wheels (`nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-cufft`, `nvidia-cuda-runtime`, `nvidia-curand`) plus `onnxruntime-ep-nv-tensorrt-rtx-cu13` across Windows x64, Linux x64, and Linux ARM64, omitting non-inference CUDA packages (`cusparse`, `cusolver`, `nccl`, etc.). `backend/vcclient/device/runtime_env.py` delegates runtime preparation to `backend/vcclient/device/providers/cuda.py` and `tensorrt_rtx.py`.
- **RNNoise binary-only bundling**: `scripts/build_package.py` extracts only `rnnoise.dll` / `librnnoise.dylib` / `librnnoise.so` (`--add-binary ...:pyrnnoise`) while excluding `pyrnnoise`, `audiolab`, `av`, and `matplotlib` via `--exclude-module`, keeping FFmpeg/PyAV and plotting libraries out of all packages.

### 4. Standardized 7z (LZMA2) Multi-Threaded Packaging

Rather than standard Deflate compression used in `.zip`, VCClient Forge standardizes distribution packaging entirely on **7z (LZMA2)**:

- **Binary Compression**: The measured Windows CUDA onedir payload contains **3,343,350,748 bytes** before compression; the resulting LZMA2 archive contains **1,318,130,525 bytes (1.228 GiB)**. These measurements include Python, unlike the earlier virtual-environment packaging experiment.
- **High-Speed Parallelization**: Built with `7z` native CLI integration configured for balanced thread and dictionary limits (`-mx=5 -md=32m -mmt=4`), avoiding out-of-memory errors on high-core CPUs while compressing multi-gigabyte runtimes in seconds.

### 5. Self-Contained Python via PyInstaller Onedir

A virtual environment is not a portable Python installation: its `python.exe` can still depend on a base installation outside the package. Forge therefore uses `uv` only to prepare isolated edition-specific **build environments**, and PyInstaller to collect the actual interpreter, standard library, application modules, and native dependencies.

- **Onedir layout**: `main.exe` (or `main`) sits next to `_internal/`. Unlike `onefile`, startup does not unpack the multi-gigabyte runtime into a temporary directory.
- **Explicit dynamic dependencies**: Collect Uvicorn submodules, the native RNNoise shared library, platform-specific OpenVINO, WebGPU, TensorRT-RTX, and MLX (`onnxruntime_ep_mlx`) plugins when present, and the `nvidia` edition's `nvidia` packages and shared libraries. Existing PyInstaller hooks collect scientific/audio dependencies.
- **Native Wails v3 desktop host**: Packages include the compiled Wails v3 desktop executable (`vcclient-forge.exe` ~10 MB on Windows, `vcclient-forge` on Linux/macOS), which uses the OS native webview (`WebView2` / `WebKitGTK` / `WKWebView`) instead of bundling Electron's Chromium and Node.js runtime (see [Migrating Desktop Host from Tauri to Wails v3](./migrating-desktop-host-from-tauri-to-wails.md)).
- **External writable data**: Frontend assets, models, downloaded inference modules, settings, and logs live beside the executable. Frozen startup uses this location regardless of the caller's working directory.
- **Reproducibility and preservation**: PyInstaller is locked in a separate `build` dependency group. Existing package directories and archives are not overwritten; another build uses a new output directory.

---

## 3. Workspace Clean Architecture (`npm run clean`)

To maintain a reproducible build environment, `package.json` provides `npm run clean`, backed by [`scripts/clean.js`](../scripts/clean.js).

### The Windows File-Lock Challenge

In Python on Windows, attempting to delete the active `.venv` from a Python-based cleanup script (`uv run python clean.py`) triggers `PermissionError: [WinError 5] Access is denied` because the executing `python.exe` and loaded DLLs are locked by the operating system.

### The Decoupled Node.js Solution

- `scripts/clean.js` runs externally via Node.js, out-of-process from Python.
- It safely tears down `dist/`, `build/`, `desktop/bin/`, `desktop/.task/`, `desktop/frontend/dist/`, `desktop/frontend/node_modules/`, `backend/.venv`, `node_modules/`, `frontend/dist/`, `frontend/node_modules/`, `modules/`, and internal caches.
- **User Safety**: It intentionally leaves `model_dir/` untouched, protecting the user's imported voice models from accidental destruction during development resets.

---

## 4. Future Headroom and Roadmap

All seven release matrix targets (`win-x64`, `linux-x64`, `linux-arm64` across `standard` and `nvidia`, plus `mac-arm64-standard`) enforce the `< 2 GiB` archive check in [`scripts/build_package.py`](../scripts/build_package.py). Future size reductions should be measured against a self-contained `.7z` archive for the same platform and edition—for example, re-evaluating whether `onnxruntime-gpu` + `nvidia-*` (~1.1 GiB of wheels) remain necessary once Turing (`RTX 20` / `GTX 16`) hardware ages out of the supported NVIDIA baseline in favor of `onnxruntime-ep-nv-tensorrt-rtx-cu13` (see [TensorRT-RTX Packaging Trade-Offs](./tensorrt-rtx-and-cuda-graph-evaluation.md#52-edition-fit)).
