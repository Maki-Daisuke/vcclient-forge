---
type: research
title: "Evaluation: TensorRT-RTX Execution Provider, CUDA Graph, and Windows EP Alternatives"
description: "Benchmark and packaging evaluation of onnxruntime-ep-nv-tensorrt-rtx-cu13, CUDA EP CUDA Graph capture, Windows WebGPU EP, and Windows ML."
tags: [tensorrt-rtx, cuda-graph, cuda, webgpu, windows-ml, benchmark, packaging]
timestamp: 2026-11-28T00:00:00Z
---

# Evaluation: TensorRT-RTX Execution Provider, CUDA Graph, and Windows EP Alternatives

> **Implementation Status Notice**:
> **Implemented for `nvidia` editions** (named `cuda` before `v2.0.78-forge.0.5.0`): `NvTensorRTRTXExecutionProvider` (`onnxruntime-ep-nv-tensorrt-rtx-cu13>=0.5.0`) is now integrated in `backend/pyproject.toml`, `backend/vcclient/device/providers/tensorrt_rtx.py`, `backend/vcclient/device/device_manager.py`, `backend/vcclient/device/device_selector.py`, and `scripts/build_package.py` (§8 records the final pipeline fixes and live `RVCPipeline` verification). Standard Mode `CUDAExecutionProvider` stays unchanged without CUDA Graph, while Boost Mode (`rvc_boost_fused`) now enables whole-pipeline `CUDAExecutionProvider` CUDA Graph replay (`enable_cuda_graph=1`) via baked `rvc_p_len` and `STFT -> Conv1D` DFT rewriting (see [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md#cuda-execution-provider-cuda-whole-pipeline-cuda-graph-measurements-rtx-4090-p0)). Windows WebGPU EP / Windows ML remain excluded. §§1–7 below are retained as the 2026-11-28 pre-implementation research record.

---

## 1. Summary of Findings

1. **Coexistence in `cuda` Edition**: `onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.0` loads and registers cleanly via ONNX Runtime's Plugin EP API (`register_execution_provider_library`) alongside `onnxruntime-gpu==1.31.0` and Forge's existing CUDA 13 runtime libraries in the same process.
2. **Self-Contained Runtime Footprint (`105.7 MB` wheel)**: Unlike `CUDAExecutionProvider` (which currently pulls ~1.12 GiB of `nvidia-*` wheels on Windows), `onnxruntime-ep-nv-tensorrt-rtx-cu13` declares no runtime dependencies on `nvidia-cublas`, `nvidia-cudnn`, or `nvidia-cufft`. It bundles its own `cudart64_13.dll` (0.5 MB) and compiles kernels via TensorRT-RTX.
3. **All Four Core Pipeline Models Run Under TRT-RTX with Default CUDA Graph**: On RTX 4090 using Forge's real frame shapes under default TRT-RTX settings (§3.1), warm TRT-RTX median latency improved over un-graphed CUDA EP across all four benchmarked models (`ContentVec` 2.57x, `RMVPE` 1.79x, `FCPE` 3.08x at `1.53 ms`, `RVC` 6.01x; and 1.38x–2.43x for `ContentVec`, `RMVPE`, and `RVC` against their lower `CUDA cg=0` medians in §3.2, where `FCPE` measured `2.48x` at `6.05 ms -> 2.44 ms`), with **`RMVPE + ContentVec + RVC` dropping from `40.04 ms` to `13.37 ms`** and **`FCPE + ContentVec + RVC` from `30.07 ms` to `6.68 ms`**. In a separate measurement series where `"enable_cuda_graph": "True"` was passed explicitly (§3.2), `FCPE` reached `0.69–0.74 ms`, while `default` in that same series measured `2.44 ms`; whether passing `"True"` explicitly caused that difference or reflects run-to-run variance is unconfirmed.
4. **Dynamic Shape Profiles Are Mandatory for `ContentVec`, and `onnx_upscaler` Fell Back on `Resize`**: Without explicit `nv_profile_min_shapes` / `nv_profile_opt_shapes` / `nv_profile_max_shapes`, `ContentVec` fails engine creation (`EP_FAIL`) because TRT-RTX's default minimal profile yields a negative spatial dimension at `/hubert/feature_extractor/conv_layers.0/conv/Conv`. Additionally, the fourth ONNX session in an `RVCPipeline` (`RVCPipeline.make_onnx_upscaler()` using `Resize` with `axes=[2]`, alongside the active pitch estimator, embedder, and RVC model) logged an `importResize` parser assertion and fell back to `CPUExecutionProvider` for the `Resize` node while keeping `TRT-RTX` in `get_providers()`.
5. **CUDA EP `enable_cuda_graph="1"` Works on `ContentVec` and `RVC` Only via `IOBinding`, and Fails on Unpatched Pitch Estimators**: Enabling CUDA Graph on existing `CUDAExecutionProvider` accelerates fixed-shape `RVC` (`8.55 ms -> 3.67 ms`) and `ContentVec` (`3.82 ms -> 2.24 ms`) when using pre-allocated GPU `IOBinding`, whereas plain `session.run()` returns empty output lists (`[]`) starting on run 2. Moreover, `CUDAExecutionProvider` session creation fails for unmodified `FCPE` (control-flow nodes) and `RMVPE` (unpartitioned `STFT` CPU node). *(Post-research update: inside static-shape Boost Mode fusion on `onnxruntime-gpu 1.32.0`, FCPE's `/model/If` constant-folds away and rewriting `STFT` to constant DFT `Conv1D` with baked `rvc_p_len` enables whole-pipeline CUDA Graph replay; see [Boost Mode Architecture](./boost-mode-architecture-and-ep-dispatch-rationale.md#cuda-execution-provider-cuda-whole-pipeline-cuda-graph-measurements-rtx-4090-p0).)* By contrast, `TRT-RTX` runs all four models cleanly with either `session.run()` or `IOBinding`.
6. **Hardware Boundary Remains Ampere+**: `onnxruntime-ep-nv-tensorrt-rtx` targets **NVIDIA RTX 30 series (Ampere, CC 8.6, including RTX 3050) and later** with a CUDA 13 driver. Turing GPUs (`RTX 20` / `GTX 16`) remain out of scope for the ORT plugin EP and still rely on `CUDAExecutionProvider`.

---

## 2. Benchmark Setup & Methodology

### Test Environment

- **Host CPU / GPU**: AMD Ryzen 9 7950X / NVIDIA GeForce RTX 4090 (WDDM, Driver `621.40`, CUDA UMD `13.5`)
- **Runtime**: `onnxruntime-gpu==1.31.0` + locked CUDA 13 wheels (`backend/.venv`) with `onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.0` loaded from an isolated scratch target directory (unmodified repository)
- **Workload Shapes** (matching `settings/vc_conf.json` and Tsukuyomi-chan slot config: `chunk_sec=0.118`, `extra_frame_sec=1.02`, `crossfade=0.05`, `sola_search=0.012`):
  - `ContentVec` (`modules/contentvec/contentvec-f.onnx`): `audio=(1, 19200)` `float32`; TRT-RTX profile `min=audio:1x1600`, `opt=audio:1x19200`, `max=audio:1x64000`
  - `RMVPE` (`modules/rmvpe/rmvpe_20231006.onnx`): `waveform=(1, 15200)` `float32` (32-mel-frame aligned), `threshold=[0.3]`
  - `FCPE` (`modules/fcpe/fcpe.onnx`): `audio=(1, 19200, 1)` `float32`
  - `RVC` (`model_dir/つくよみちゃん - XcetXbshW9um/tsukuyomi_v2_40k_e100_float.onnx`): `feats=(1, 28, 768)`, `p_len=[28]`, `pitch=(1, 28)`, `pitchf=(1, 28)`, `sid=[0]`
- **Measurement Protocol**: Cold run (`sess` create + `first` run) followed by Warm reload using `nv_runtime_cache_path`, then `warmup=15` and `repeats=50`.

---

## 3. Empirical Results

### 3.1 Baseline Comparison: `CUDA EP` (default) vs. `TRT-RTX EP` (default / CUDA Graph on)

| Stage / Model | CUDA EP<br>Session + 1st Run | CUDA EP<br>Median (`min` / `p95`) | TRT-RTX Cold<br>Session + 1st Run | TRT-RTX Warm<br>Session + 1st Run | TRT-RTX Warm<br>Median (`min` / `p95`) | Cache Size |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **ContentVec** | `489 + 12 ms` | `4.19 ms` (`3.79` / `5.33`) | `5,062 + 811 ms` (`5.87 s`) | `3,413 + 62 ms` (`3.47 s`) | **`1.63 ms`** (`1.61` / `2.50`) | `1.7 MB` |
| **RMVPE** | `308 + 137 ms` | `14.69 ms` (`13.33` / `15.99`) | `3,492 + 3,137 ms` (`6.63 s`) | `1,859 + 157 ms` (`2.02 s`) | **`8.22 ms`** (`7.88` / `11.92`) | `3.8 MB` |
| **FCPE** | `64 + 43 ms` | `4.72 ms` (`4.63` / `4.84`) | `1,443 + 468 ms` (`1.91 s`) | `637 + 23 ms` (`0.66 s`) | **`1.53 ms`** (`1.52` / `1.55`) | `0.8 MB` |
| **RVC (`tsukuyomi_v2`)** | `539 + 180 ms` | `21.16 ms` (`20.26` / `22.66`) | `7,320 + 3,280 ms` (`10.60 s`) | `4,889 + 143 ms` (`5.03 s`) | **`3.52 ms`** (`3.21` / `3.54`) | `6.8 MB` |

- **Estimated Stage Sums (warm medians)**:
  - `RMVPE + ContentVec + RVC`: **`40.04 ms` (CUDA) vs. `13.37 ms` (TRT-RTX)** (`3.00x`)
  - `FCPE + ContentVec + RVC`: **`30.07 ms` (CUDA) vs. `6.68 ms` (TRT-RTX)** (`4.50x`)
- **Numeric Agreement**:
  - `ContentVec` (`units9`, `unit12`), `RMVPE` (`pitchf`), and `FCPE` (`f0_hz`) all matched CUDA outputs with cosine similarity `1.000000` (mean F0 delta ~`0.005–0.011 Hz`).
  - `tsukuyomi_v2_40k_e100_float.onnx` contains stochastic nodes (`RandomNormalLike`, `RandomUniformLike`), so two consecutive CUDA runs already differed in raw waveform (`cos = 0.944`, spectral `spec_cos = 0.991`). CUDA vs. TRT-RTX fell within the same range (`cos = 0.960`, `spec_cos = 0.991`, RMS `0.2169` vs. `0.2140`).

### 3.2 CUDA Graph Toggle & `session.run()` vs. `IOBinding` (`CUDA EP` vs. `TRT-RTX EP`)

Separate controlled runs (`warmup=15`, `repeats=50`; TRT-RTX sub-runs shared a warm cache directory populated by the `cg=0` pass):

| Model | CUDA (`cg=0`, `run()`) | CUDA (`cg=1`, `run()`) | CUDA (`cg=1`, `IOBinding`) | TRT-RTX (`cg=0`, `run()`) | TRT-RTX (`default`, `run()`) | TRT-RTX (`cg=1`, `run()`) | TRT-RTX (`cg=1`, `IOBinding`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **ContentVec** | `3.82 ms` | ❌ Empty output `[]` on run 2+ | `2.24 ms` | `2.22 ms` | `1.62 ms` | `1.60–1.63 ms` | **`1.63 ms`** |
| **RMVPE** | `11.43 ms` | ❌ Failed (unpartitioned nodes) | ❌ Failed | `8.63 ms` (warm) | **`8.28 ms`** (warm) | `8.51–8.86 ms` (warm) | `8.65 ms` (warm) |
| **FCPE** | `6.05 ms` | ❌ Failed (control-flow nodes) | ❌ Failed | `1.11 ms` | `2.44 ms` | `0.70–0.74 ms` | **`0.69 ms`** |
| **RVC (`tsukuyomi_v2`)** | `8.55 ms` | ❌ Empty output `[]` on run 2+ | `3.67 ms` | `4.53 ms` | **`3.52 ms`** | `3.53–3.57 ms` | `3.62 ms` |

- **`IOBinding` Requirement for `CUDAExecutionProvider`**: Under `CUDAExecutionProvider` (`enable_cuda_graph="1"`), calling `session.run()` returned valid outputs only on run 1 and returned an empty list (`[]`) from run 2 onward on both `ContentVec` and `RVC`. Pre-allocating CUDA `OrtValue` buffers (`ort.OrtValue.ortvalue_from_numpy` / `ortvalue_from_shape_and_type` + `update_inplace` + `bind_ortvalue_input`/`bind_ortvalue_output` + `run_with_iobinding`) produced valid outputs and achieved `2.24 ms` (`ContentVec`) and `3.67 ms` (`RVC`). Dynamic GPU output binding (`bind_output(..., "cuda", 0)` + `copy_outputs_to_cpu()`) also worked slightly slower (`2.43 ms` / `3.99 ms`).
- **Pitch Estimators Fail on `CUDA (cg=1)`**: `CUDAExecutionProvider` fails session creation for `FCPE` (`model has control flow nodes`) and `RMVPE` (`all compute graph nodes have not been partitioned to the CUDAExecutionProvider`).
- **`TRT-RTX` Works Without `IOBinding` Because Capture Happens Inside the Engine**:
  - `CUDAExecutionProvider` captures graphs at the ORT session/executor boundary, requiring GPU buffer addresses pre-bound via `IOBinding`. By contrast, `NvTensorRTRTXExecutionProvider` compiles ONNX subgraphs into a fused TensorRT-RTX engine whose inner runtime (`IRuntimeConfig::setCudaGraphStrategy(kWHOLE_GRAPH_CAPTURE)` with `enqueueV3()`) handles graph capture (starting on run 2) and dynamic tensor address updates internally.
  - Because capture lives below ORT's `session.run()` boundary, callers keep passing standard NumPy `feed_dict` inputs and receiving NumPy arrays with virtually identical latency (`ContentVec` `1.63 ms` vs `1.63 ms`, `RVC` `3.57 ms` vs `3.62 ms`; pre-allocated `no-D2H` mode removes ~`0.1–0.3 ms` copy overhead to `1.54 ms` / `3.28 ms`).
  - **Observed `FCPE` difference (`2.44 ms` vs `0.69–0.74 ms`) — cause unconfirmed**: In this series, `TRT-RTX (default)` (`enable_cuda_graph` omitted) measured `2.44 ms` on `FCPE`, whereas runs passing `"enable_cuda_graph": "True"` measured `0.74 ms` (`run()`) and `0.69–0.70 ms` (`IOBinding` / `run()`). Because TensorRT-RTX documentation states CUDA Graph capture is already enabled by default—and the separate default-settings run in §3.1 measured `1.53 ms` on `FCPE`—whether omitting vs. explicitly setting `"enable_cuda_graph": "True"` caused the difference, or whether it reflects runtime/system variance across sessions, remains unconfirmed.
  - Input-sensitivity sanity check (`ContentVec`, `TRT-RTX` via `session.run()` vs `CUDA IOBinding`): repeating identical `220 Hz` audio (`x1`, `x1b`) matched within `0.0` on `TRT-RTX` (`0.00175` capture-vs-replay delta on `CUDA IOBinding`), while switching to `660 Hz` (`x2`) and silence (`x3`) changed `unit12` by `1.859` and `2.275` (`1.860` and `2.276` on `CUDA IOBinding`), confirming replayed graphs do not serve stale cached inputs.

### 3.3 `RVCPipeline` Upscaler Graph Probe (`make_onnx_upscaler`)

A single `RVCPipeline` constructs four ONNX sessions: the selected pitch estimator (`RMVPE` or `FCPE`), embedder, RVC model, and the feature upscaler (`make_onnx_upscaler` in `rvc_pipeline.py`). Probing that fourth session—a single-node in-memory `Resize` model (`in: [1, 768, None]`, `scales: [None]`, `mode="nearest"`, `axes=[2]`, opset 20)—on `NvTensorRTRTXExecutionProvider` (`scales=[2.0]`, `in=(1, 768, 59)`) showed:

- `TRT-RTX` logged an importer assertion (`ModelImporter.cpp` / `importResize`: `Currently, 'axes' attribute is supported with 'scales' tensor only when it's trivial i.e. it's an iota vector of same length as input rank`) and declined the node, falling back to `CPUExecutionProvider` for `Resize`.
- Even so, `session.get_providers()` still reported `['NvTensorRTRTXExecutionProvider', 'CPUExecutionProvider']`, `session.disable_fallback()` did not raise, and `session.run()` returned `(1, 768, 118)`. Full `RVCPipeline` construction and `warmup()` have not yet been tested end-to-end on `TRT-RTX`.

---

## 4. Proposed Architectural Direction (Not Yet Implemented)

Based on the evidence above, Forge adopts the following target design direction rather than refactoring the pipeline around `CUDAExecutionProvider` `IOBinding`:

1. **Why Not CUDA Graph on `CUDAExecutionProvider`**:
   - Turning on `enable_cuda_graph` for `CUDAExecutionProvider` breaks standard `session.run()` starting on run 2 (`[]` output) and therefore forces converting `RVCPipeline`, embedders, pitch estimators, and inferencers to manage GPU `OrtValue` allocations, contiguous array guarantees (`np.ascontiguousarray` for `update_inplace`), and shape-change rebinding.
   - Even with `IOBinding`, both pitch estimators (`RMVPE` and `FCPE`) fail session creation under `CUDAExecutionProvider` CUDA Graph (`unpartitioned non-CUDA nodes` / `control flow nodes`), limiting any `CUDA` graph gain to `ContentVec` and `RVC` alone.
2. **Why TensorRT-RTX + CUDA Graph Fits Forge**:
   - `NvTensorRTRTXExecutionProvider` runs all four core models (`ContentVec`, `RMVPE`, `FCPE`, `RVC`) with CUDA Graph enabled **through existing `session.run()` calls**, requiring no invasive rewrite of `RVCPipeline` or `OrtValue` lifetime management inside model wrappers.
   - **Scoped separation of roles**:
     - **Keep `CUDAExecutionProvider` unchanged (`enable_cuda_graph` off)**: preserves the simple NumPy `session.run()` contract and acts as the reliable baseline for Turing GPUs (`RTX 20` / `GTX 16`) and any model unsupported by TensorRT-RTX.
     - **Add `NvTensorRTRTXExecutionProvider` (CUDA Graph enabled) to `cuda` editions**: integrates via Forge's existing Plugin EP pattern (`register_execution_provider_library` + `add_provider_for_devices` in `backend/vcclient/device/`), with explicit `nv_profile_*` shape bounds for `ContentVec` and persistent `nv_runtime_cache_path`.
3. **Fallback Boundary (Auto-Selection vs. Start / Model Switching)**:
   - In the current codebase, `device_selector.py` (`recommend_compute_device()`) ranks candidates and probes `RVCPipeline(slot)` + `_verify_device_sessions()` (which checks all four sessions: `pitch_estimator`, `embedder`, `rvc`, and `onnx_upscaler`) + `pipeline.warmup()` only during initial setup or explicit **Auto-Select**. Normal **Start** (and pipeline builds after switching models) uses `snapshot.compute_device_id` from the Start request directly (`session_manager.py`) and **does not retry `CUDA` if `TRT-RTX` fails**.
   - Therefore, placing `TRT-RTX > CUDA` in `device_selector.py` only covers auto-selection fallback (e.g., rejecting `TRT-RTX` on Turing GPUs or failing the initial probe model). Whether fallback stays **auto-selection only** (returning an error on Start after switching to an incompatible model so the user picks `CUDA`) or whether **conversion Start / pipeline creation should also fall back from `TRT-RTX` to `CUDA` on failure** must be decided explicitly before implementation (see §7).
4. **Full Pipeline & Upscaler Gate Before Candidacy**:
   - Before adding `TRT-RTX` to `device_selector.py`'s candidate list, end-to-end `RVCPipeline` construction, `_verify_device_sessions()`, and `pipeline.warmup()`—including the fourth ONNX session `onnx_upscaler` (`make_onnx_upscaler`)—must be tested and resolved (e.g., checking whether rewriting `Resize` without non-trivial `axes=[2]` / using 3-element `scales=[1, 1, 2]` runs cleanly on `TRT-RTX`, or keeping upscaling on CPU/NumPy).

---

## 5. Packaging & Hardware Scope Trade-Offs

### 5.1 Wheel Footprint Comparison

Locked Windows x64 CUDA runtime wheels in `backend/uv.lock` vs. `onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.0`:

| Package Set | `win_amd64` Wheel Sizes | Notes |
| :--- | ---: | :--- |
| Current `nvidia-*` (`cublas`, `cudnn`, `cufft`, `curand`, `nvrtc`, `nvjitlink`, `cuda-runtime`) | **1,115.5 MB** | Required by `CUDAExecutionProvider` (total 1,276.4 MB with `onnxruntime-gpu` 160.9 MB) |
| `onnxruntime-ep-nv-tensorrt-rtx-cu13` (`0.5.0`) | **105.7 MB** | Unpacked DLLs: `tensorrt_rtx_1_7.dll` (218.7 MB), `tensorrt_plugins.dll` (48.9 MB), `onnxruntime_providers_nv_tensorrt_rtx.dll` (2.3 MB), `tensorrt_onnxparser_rtx_1_7.dll` (2.2 MB), `cudart64_13.dll` (0.5 MB) |

PyPI also publishes wheels for `win_arm64` (`93.9 MB`), `manylinux_2_28_x86_64` (`139.7 MB`), and `manylinux_2_35_aarch64` (`128.6 MB`).

### 5.2 Edition Fit

- Adding `onnxruntime-ep-nv-tensorrt-rtx-cu13` to **`cuda` editions only** avoids inflating the lightweight `standard` packages (`161–289 MiB` `.7z` in `v2.0.78-forge.0.4.0`), stays within GitHub Releases' `2.00 GiB` limit (`win-x64-cuda` is `1.29 GiB`, `linux-x64-cuda` `1.46 GiB`, `linux-arm64-cuda` `1.49 GiB`; final `.7z` sizes must still be measured), and retains `CUDAExecutionProvider` as a fallback for Turing (`RTX 20` / `GTX 16`) GPUs or incompatible models.
- Replacing `onnxruntime-gpu` + `nvidia-*` (~1.1 GiB reduction) is not immediately viable while Turing (`RTX 20` / `GTX 16`) remains in the supported NVIDIA baseline (`RTX 20xx/16xx` are outside the `onnxruntime-ep-nv-tensorrt-rtx` support statement).

---

## 6. Related Windows EP Alternatives Investigated

Evaluated alongside the TRT-RTX check while reviewing the `v2.0.78-forge.0.4.0` platform table (specifically whether AMD iGPUs on hybrid AMD CPU + NVIDIA dGPU systems could be exposed inside `win-x64-cuda`):

1. **Windows WebGPU EP (`onnxruntime-ep-webgpu==0.6.0`, `17.3 MB` `win_amd64` wheel)**:
   - Unlike DirectML (`onnxruntime-directml`, which collides with `onnxruntime-gpu` on the `onnxruntime` package namespace), `onnxruntime-ep-webgpu` is a plugin EP.
   - However, the official `0.6.0` PyPI README states that Windows Agility-enabled builds bundle a **preview D3D12 Agility SDK** and require **Windows Developer Mode** to activate. That makes it unsuitable for general user distribution until it moves to a non-preview SDK. Windows Dawn `adapterIndex` discovery would also need to be added alongside Linux Vulkan enumeration.
2. **Windows ML (`windowsml==2.5.96`, `ExecutionProviderCatalog`)**:
   - Microsoft is transitioning DirectML into sustained engineering in favor of Windows ML (`AMDGPUExecutionProvider` for AMD GPUs, `OpenVINOExecutionProvider`, `NvTensorRtRtxExecutionProvider`, etc.).
   - Not a drop-in replacement for Forge's `cuda` edition today because: (a) `CUDAExecutionProvider` is not in the Windows ML certified EP catalog (only `NvTensorRtRtxExecutionProvider` for RTX 30+), (b) Windows ML installs EP runtimes, not GPU drivers, (c) catalog downloads require **Windows 11 24H2 (Build 26100)+** and network access rather than self-contained offline `.7z` extraction, and (d) plugin ABI compatibility with `onnxruntime-gpu==1.31.0` (`windowsml==2.5.96` `[with-ort]` pins `onnxruntime-windowsml==1.28.3...`) and unpackaged PyInstaller deployment were not yet tested.

---

## 7. Remaining Follow-Up Questions

- **`enable_cuda_graph` explicit vs. default variance**: Re-benchmark `FCPE` (`2.44 ms` default vs. `0.69–0.74 ms` explicit `"True"` vs. `1.53 ms` in §3.1) under controlled cache isolation to determine whether explicit `"True"` / `"1"` changes behavior or if the observed difference was run-to-run variance.
- **Broader model coverage**: Benchmark additional RVC variants (`fp16` ONNX exports, `v1`, `rinna_hubert`, non-F0 models) and measure inference without `CUDAExecutionProvider` / `nvidia-*` installed (`onnxruntime` + `onnxruntime-ep-nv-tensorrt-rtx-cu13`).
- **Low-VRAM Ampere hardware (e.g., RTX 3050 4GB/6GB/8GB)**: Confirm engine build/runtime VRAM overhead and `nv_max_workspace_size` / `nv_weight_streaming_budget` behavior alongside games.
- **Cold-cache warmup progress UX**: Initial engine compilation (`~10.6 s` cold, `~5.0 s` warm reload on RVC vs. `~0.72 s` on CUDA EP) currently runs during `starting`; evaluate whether finer-grained startup progress feedback is helpful in the UI.

---

## 8. Implementation Summary & Full-Pipeline Verification (`2026-11-29`)

1. **Provider & Device Ranking (`backend/vcclient/device/`)**:
   - Added `onnxruntime-ep-nv-tensorrt-rtx-cu13>=0.5.0` exclusively to the `nvidia` (formerly `cuda`) optional dependency group on Windows x64 and Linux (`backend/pyproject.toml` + `backend/uv.lock`, now paired with `onnxruntime-gpu 1.32.0`), keeping `standard` distributions untouched, and wired `--collect-all onnxruntime_ep_nv_tensorrt_rtx` into `scripts/build_package.py`.
   - `providers/tensorrt_rtx.py` registers the EP plugin via `register_execution_provider_library`, enumerates supported RTX GPUs into `reload_device_catalog()` as `tensorrt_rtx:<idx>` (`[TensorRT-RTX] <GPU>`), enables `"enable_cuda_graph": "1"`, and persists compiled caches under `<tempdir>/vcclient/tensorrt_rtx_cache`.
   - `device_selector.py` ranks `tensorrt_rtx` (`0`) ahead of `cuda` (`1`), preserving **Auto-Select-only fallback**: Turing (`RTX 20` / `GTX 16`) GPUs return zero TRT-RTX EP devices (`is_tensorrt_rtx_available() == False`) and fall back to `[CUDA]`, whereas normal **Start** and post-model-switch pipeline builds keep using the configured device directly.
2. **Resolved Runtime Shape Limits (`RMVPE`, `FCPE`, `ContentVec`) & Replaced `onnx_upscaler`**:
   - Replaced `RVCPipeline.make_onnx_upscaler()` (`Resize` ONNX session + pre/post `transpose(0, 2, 1)`) with direct `np.repeat(feats, 2, axis=1)` in `rvc_pipeline.py`, reducing an `RVCPipeline` from 4 ONNX sessions to 3 (`pitch_estimator`, `embedder`, `rvc`). Re-benchmarking on RTX 4090 / Ryzen 9 7950X showed `np.repeat(feats, 2, axis=1)` without transposes (`3.7 us` @ 28 frames, `7.4 us` @ 60, `284.3 us` @ 200, `436.6 us` @ 400) outperforms full-roundtrip `transpose + ONNX Resize + transpose` across every tested size (`160.5 us` / `291.4 us` / `437.0 us` / `862.7 us` on `TRT-RTX`, and `92.7–1,127.4 us` on `CPU`), while eliminating extra session compile/cache cost and `Resize` EP compatibility risk on other backends (`OpenVINO`, `CoreML`, `DirectML`, `WebGPU`).
   - Live full-pipeline testing revealed that omitting `nv_profile_*_shapes` on sample-rate models causes TensorRT-RTX's auto-inferred optimization profile to cap dynamic axes at **`32767`** (~2.05 s @ 16 kHz), failing (`EP_FAIL: setInputShape`) at `[1, 45920]` (`RMVPE`) and `[1, 116800, 1]` (`FCPE`) under larger `chunk_sec` + `extra_frame_sec`. Explicit `nv_profile_min/opt/max_shapes` are now applied via `patch_type` for `embedder` (`audio:1x1600`..`1x160000`), `rmvpe` (`waveform:1x1600`..`1x163680,threshold:1`), and `fcpe` (`audio:1x3200x1`..`1x160000x1`).
   - Subsequent stage profiling on RTX 4090 (`P0`) led to `backend/vcclient/device/tensorrt_rtx_patch.py`, which caches a shared FP16-ResUNet derived `RMVPE` graph (`rmvpe_unet_fp16_<hash>.onnx`) under `TensorrtRtxCacheDir` for Standard Mode (preserving dynamic resizing) and stamps static `[1, rmvpe_samples]` shapes in memory without dynamic `nv_profile_*_shapes` for Boost Mode so Myelin unrolls `BiGRU`. See [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md#cuda-family-eps-tensorrt_rtx-cuda---boostgpuchainrunner) for measured latency, pitch agreement, and cold-compile tradeoffs.
3. **End-to-End `RVCPipeline` Verification on RTX 4090**:
   - Tested against real RVC models (`chunk_sec=0.2`, `extra_frame_sec=0.25`, `crossfade=0.05`, plus dynamic resize to `extra_frame_sec=1.0` and `chunk=1.0, extra=2.0`) with `session.disable_fallback()` across all active sessions:
     - Final 3-session `RVCPipeline` with `np.repeat(feats, 2, axis=1)` (`V2-AISO-SARASARA.onnx`): `recommend_compute_device()` selected `[TensorRT-RTX] NVIDIA GeForce RTX 4090`; **`RMVPE` pipeline** `27.983 ms` (`CUDA`) -> **`4.873 ms`** (`TRT-RTX`, p95 `19.271 ms`, **5.74x**); **`FCPE` pipeline** `26.860 ms` (`CUDA`) -> **`4.905 ms`** (`TRT-RTX`, p95 `5.447 ms`, **5.48x**).
     - Earlier 4-session `RVCPipeline` check prior to removing `onnx_upscaler` (`tsukuyomi_v2_40k_e100_float.onnx`): **`RMVPE` pipeline** `27.228 ms` -> **`12.098 ms`** (**2.25x**); **`FCPE` pipeline** `20.301 ms` -> **`5.771 ms`** (**3.52x**).
