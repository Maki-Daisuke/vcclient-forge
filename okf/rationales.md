---
type: index
title: "VCClient Forge Architectural & Design Rationales"
description: "Consolidated reference of why VCClient Forge made its core architectural and product decisions, with links to supporting OKF documents."
tags: [rationales, architecture, decisions, tradeoffs, okf]
timestamp: 2026-12-24T00:00:00Z
---

# VCClient Forge Architectural & Design Rationales

This document focuses on **why VCClient Forge made its key architectural and product decisions**. Each section isolates the reasoning behind a choice and leaves implementation mechanics, measurements, and code-level detail to the linked documents.

- For execution order and dependencies of upcoming work, see the **[Consolidated Implementation Roadmap](./implementation-roadmap.md)**. For article summaries, see the **[Knowledge Base Index](./index.md)**.

---

## 1. Origin, Scope & Product Focus

### Why Forge forked W-Okada VC instead of building a new application from scratch

Writing a replacement from a clean slate is often simpler and more appealing than untangling a complex legacy codebase, yet clean-sheet rewrites rarely succeed against established tools for two reasons: (1) incremental gains in an unfamiliar, incompatible app rarely justify switching costs—users want **an updated VCClient**, not a brand-new alternative; and (2) widely used software accumulates years of unwritten, user-tested domain knowledge (hardware quirks, streaming tolerances, UX expectations) that vanishes when starting over without inheriting the codebase. Absorbing that legacy maintenance burden is what creates practical value for users.

- Details:
  - [Origin and Reverse Engineering](./origin-and-reverse-engineering.md)

### Why Forge keeps the backend in Python instead of rewriting it in another language

The primary reason is continuity with upstream `w-okada/voice-changer`, which was written in Python. Even though rewriting the backend in a compiled language such as Rust or C++ is a realistic option, staying in Python makes practical sense because RVC performance hinges on running ONNX models through the latest ONNX Runtime releases and accelerator Execution Providers rather than on host-language execution speed.

Because maintaining custom ONNX Runtime and provider binaries in-house across every OS and GPU is impractical, Forge relies on upstream-maintained prebuilt packages—outsourcing runtime build and optimization maintenance to upstream. C++ and Python are ONNX Runtime's primary official targets for prebuilt runtimes and provider distribution; between them, rewriting the orchestration layer in C++ increases cross-platform portability and build complexity for modest gain when ONNX Runtime already runs the bulk of the pipeline.

- Details:
  - [Why Keep the Backend in Python](./modern-runtime-and-toolchain.md#why-keep-the-backend-in-python-instead-of-another-language)
  - [Wheel Coexistence & Minimal Custom Builds](./npu-cpu-hardware-acceleration-and-universal-distribution.md#52-the-determinant-constraint-python-wheel-namespace-and-plugin-coexistence)

### Why Forge is based on `v2.0.78-beta` and focuses exclusively on RVC

Upstream `v2.2.x` promoted Beatrice and dropped RVC from standard releases. Although Beatrice has lower latency and compute cost, community adoption stayed at `v2.0.78-beta` because users prioritize vocal identity backed by the broad RVC model ecosystem. Conversely, keeping both Beatrice and RVC inside Forge imposed dual UIs, divergent lifecycles, and cross-platform C/C++ build burdens (without upstream Linux binaries), while dedicated standalone Beatrice tools already exist—so dropping Beatrice keeps Forge cohesive around RVC.

- Details:
  - [Why Base on v2.0.78-beta](./origin-and-reverse-engineering.md#5-why-base-the-fork-on-v2078-beta-instead-of-v222-beta)
  - [Deprecating and Pruning Beatrice](./deprecating-and-removing-beatrice.md#2-key-discoveries-maintenance-reality--ux-duplication)
  - [Cleanup Status](./deprecating-and-removing-beatrice.md#4-cleanup-status-completed)

### Why Forge focuses exclusively on real-time communication rather than training or offline conversion

Upstream `w-okada/voice-changer` included training utilities and offline file-conversion entry points alongside live conversion, whereas Forge dropped those features to focus strictly on real-time voice communication. Comprehensive RVC suites such as Applio already offer strong environments for model training and quality-first batch conversion, while open-source tools dedicated purely to low-latency live communication remain scarce.

Narrowing scope strictly to live voice communication unlocks design choices that would be unacceptable in singing or offline-batch tools—such as clearing the output buffer during trailing silence to reset accumulated latency, a tradeoff well-suited to speech conversations but unsuitable when beat-exact phrasing or offline precision is required. Focusing on one workload lets Forge align latency, dependency scope, and UX without compromises across conflicting goals.

- Details:
  - [Pruning Upstream Sub-Projects](./architectural-evolution.md#2-anatomy-of-the-upstream-chimera-monorepo)
  - [Silence-Skip Output Draining](./server-first-architecture-and-static-pipeline-roadmap.md#331-silence-skip-underrun-mechanism-and-relative-preroll-cushion)
  - [Project Goals](../README.md#project-goals)

---

## 2. Keep Core Pure & Simple

For long-term maintainability, Forge keeps VCClient's **core**—providing real-time voice conversion as a local web service—as pure and minimal as possible, pushing peripheral, environment-specific concerns outside the Python server and keeping surrounding wrappers and runtime dependencies lightweight.

### Why Forge inverted control so outer launchers wrap the Python backend

Upstream packed desktop coordination, browser launching, `ngrok` tunneling, self-signed HTTPS certificates, terminal UI widgets, and extra CLI modes inside a single monolithic Python process. Moving those responsibilities out leaves the Python backend responsible strictly for audio conversion over HTTP, while external launchers (the desktop app or OS shell scripts) invoke the core as a standalone service and own execution-environment and lifecycle differences.

- Details:
  - [Inversion of Control](./inversion-of-control-and-process-lifecycle.md#2-inversion-of-control-separation-of-concerns)
  - [Process Lifecycle & Shutdown](./inversion-of-control-and-process-lifecycle.md#4-process-lifecycle-and-shutdown-architecture)
  - [Removing ngrok](./deprecating-and-removing-ngrok.md#2-remote-audio-processing-conflicts-with-forges-real-time-goal)
  - [Pruning the Legacy CUI](./architectural-evolution.md#5-pruning-the-legacy-cui-layer)

### Why Forge migrated the desktop host from Tauri v2 to Wails v3

Because audio I/O and neural inference stay in Python and UI renders inside the OS webview, the desktop shell is a thin launcher and log supervisor where Rust's runtime characteristics bring negligible benefit over Go. Moving from Tauri v2 to Wails v3 eliminated Windows MSVC toolchain dependencies, removed capability/permission boilerplate, and shortened desktop iteration builds substantially while keeping the same architecture.

- Details:
  - [Migrating Tauri to Wails v3](./migrating-desktop-host-from-tauri-to-wails.md#2-technical-evaluation-key-friction-points-with-tauri-v2)
  - [Current Desktop Host](./migrating-desktop-host-from-tauri-to-wails.md#current-desktop-host)

### Why Forge removed PyTorch from real-time inference

Using ONNX Runtime and NumPy for real-time inference removes the need to ship CUDA PyTorch and helps keep standalone packages under the 2 GiB per-asset limit. CPU-only PyTorch remains available for exporting legacy RVC `.pth` models to ONNX during import and for exporting the bundled AstraF0 estimator to ONNX at build time (`scripts/export_astraf0.py`). Forge uses bundled AstraF0 by default for low-latency real-time performance across CPUs and GPUs while keeping FCPE and RMVPE pre-downloaded and selectable for compatibility with existing RVC workflows.

- Details:
  - [Core Packaging Breakthroughs](./sub-2gb-portable-distribution-and-packaging.md#2-core-architectural-breakthroughs-for-sub-2gb-packaging)
  - [ONNX Pitch Implementations](./streamlined-pitch-estimation-and-torch-free-pipeline.md#3-onnx-runtime-implementations)

### Why Forge locks dependencies and ships standalone archives

Forge uses `uv` and a lockfile to record Python dependency versions for each supported platform and edition. PyInstaller packages the Python runtime alongside the desktop launcher and Web UI, so the release can run after extraction without a separate Python installation. Forge uses `.7z` compression to help fit the packaged runtime within the release asset limit.

- Details:
  - [Modern Runtime and Toolchain](./modern-runtime-and-toolchain.md)
  - [Portable Distribution and Packaging](./sub-2gb-portable-distribution-and-packaging.md)

### Why Forge decoupled its control API from internal classes and client discipline

Previously, the inherited control surface mirrored internal Python classes (`/api/configuration-manager/*`, `/api/slot-manager/*`, `/api/voice-changer-manager/*`, `/api/local-voice-changer-interface/*`), mixed storage persistence with pipeline rebuilds, and left active-state checks, cutoff bounds validation, and write ordering largely to frontend code. Forge replaced those legacy routes with domain-oriented APIs (`/api/session`, `/api/models*`, `/api/settings`, `/api/devices/*`) that isolate disk compatibility (`settings/vc_conf.json`, `model_dir/` migration) and enforce all state transitions, validation, and request serialization on the server.

- Details:
  - [API Boundary Principles](./snapshot-driven-pipeline-and-stateless-control-api.md#3-api-boundary-principles)
  - [HTTP & WebSocket API Reference](./api-reference.md)

---

## 3. Hardware Acceleration, Distribution & UX

### Why Forge consolidates releases into `standard` and `nvidia` editions

Maintaining separate builds for every vendor fragments distribution, yet ONNX Runtime's CUDA and DirectML Python packages occupy the same namespace and cannot coexist in one install without custom C++ builds. Consolidating into a universal `standard` edition (composable across vendor runtimes) and an `nvidia` edition (for NVIDIA, bundling CUDA and TensorRT-RTX) prevents package collisions, relies on maintainable upstream wheels, and keeps release downloads easy to choose. The edition was named `cuda` until `v2.0.78-forge.0.5.0`, when it was renamed to `nvidia` because the packages now bundle both CUDA and TensorRT-RTX acceleration.

- Details:
  - [Wheel Namespace & Two-Tier Matrix](./npu-cpu-hardware-acceleration-and-universal-distribution.md#52-the-determinant-constraint-python-wheel-namespace-and-plugin-coexistence)
  - [CUDA 13 & Platform Support](../README.md#1-download-the-release-package)

### Why Forge restricts GPU and chunk changes to stopped audio and applies them on Start

Unlike upstream `w-okada/voice-changer`—which allowed changing GPU devices and chunk sizes mid-conversion with immediate effect—Forge disables pipeline-rebuilding changes while audio is running and defers them until Start. This is a significant departure in day-to-day usability, made deliberately for three reasons:

1. **Heavy recompilation cost**: Changing the inference device or chunk size forces the pipeline to rebuild from scratch. Because GPUs and NPUs achieve speed by packing parallel workloads across thousands of small compute units, changing chunk size alters tensor shapes and requires recompiling device programs—a heavy step that can pause for seconds (or tens of seconds under compilers such as OpenVINO) and disrupts usability if triggered on every adjustment.
2. **Static-shape optimizations and device compatibility**: Tolerating arbitrary live chunk resizing forces variable-length execution throughout device graphs, constraining future memory and kernel optimizations and outright failing or fragmenting on accelerators that require fixed shapes.
3. **Staging until Start**: Once compiled for a chosen shape, inference runs quickly. Holding edits locally while stopped lets users adjust multiple settings before paying compilation cost once at Start—an intentional engineering tradeoff sacrificing mid-stream reconfiguration convenience for higher accelerator efficiency and runtime stability.

- Details:
  - [Frontend API Integration](./frontend-architecture-and-roadmap.md#frontend-api-integration)
  - [Why Fixed-Length Chunks Are the Design Choice](./server-first-architecture-and-static-pipeline-roadmap.md#22-why-fixed-length-inference-chunks-are-the-design-choice)

### Why Forge configures CPU `SessionOptions` with bounded intra-op threads, controlled spinning, and cached `QUInt8` embedders

ONNX Runtime ignores threading keys inside `CPUExecutionProvider` `provider_options`, leaving Forge's three sequential sessions (`ContentVec` -> `RMVPE` -> `RVC`) at `intra_op_num_threads=0` and `allow_spinning="1"`. Because each session keeps its own thread pool, spinning workers from finished stages can contend for cores during subsequent stages. The five-architecture study established `ORT_SEQUENTIAL` and `max(1, min(8, (os.cpu_count() or 2) // 2))` intra-op threads—halving logical cores approximates physical cores on SMT CPUs and P/Big cores on 1:1 non-SMT hybrid CPUs without OS-specific topology detection, while capping at `8` avoids cross-CCD spills and `batch=1` operator grain-size saturation—with spinning disabled during Standard Mode. Forge now enables intra-op spinning in both modes with `session.force_spinning_stop="1"` to release workers after each inference. On CPU, Forge also caches pure ONNX/NumPy per-channel `QUInt8` dynamic quantization for constant-weight embedder `MatMul` nodes under `CpuOnnxCacheDir` (avoiding `onnxruntime.quantization`'s transitive `torch` import): x86-64 `CPUExecutionProvider` lacks native FP16 kernels (making selective FP16 `1.6–1.8x` slower due to `Cast` insertion), whereas `QUInt8` `MatMulInteger` uses MLAS integer SIMD kernels (`AVX2` / `AVX-512 VNNI` / `ARM NEON` `UDOT`) and cuts embedder size from `378.6` to `122.45 MB`.

- Details:
  - [CPU Execution Provider SessionOptions & Threading Rationale](./cpu-session-options-and-threading-rationale.md)

### Why Forge aligns RMVPE inputs to 32 frames and caps Extra context at 2.0 seconds

RMVPE's 5-stage U-Net produces non-monotonic pitch and voicing errors when input lengths are not aligned to 32 centered STFT mel frames (`160 * (32 * n - 1)` samples at 16 kHz). Aligning inputs makes causal F0 error decrease monotonically, converging around `effective Extra ≈ 1.75–2.0 s` (`0.0339–0.0226 cents` mean diff and `0.000%` voicing mismatch at `chunk = 0.1 s` vs. a causal `Extra ≈ 5 s` reference). Forge tracks `extra_frame_sec` rather than clamping RMVPE to a minimal `310 ms` block (which leaves `p99 = 28.85 cents`, `max = 96.85 cents`, and `1.048%` voicing mismatch) while using rolling raw-Hz F0 history to fill the `0–31` oldest Extra frames trimmed by alignment. Capping `extra_frame_sec` at `2.0 s` (down from legacy `10 s`) keeps front-end compute (`ContentVec`, `RMVPE`, `TextEncoder`) and slider resolution focused where pitch gains actually occur, because extending `Extra` from `2 s` to `4 s` changes RMVPE mean pitch difference by `< 0.02 cents`.

- Details:
  - [RMVPE Input-Length Alignment, Causal Accuracy, and the 2-Second Extra-Frame Cap](./rmvpe-input-length-and-extra-frame-rationale.md)

### Why Boost Mode unifies all EPs onto single-graph fusion (`BoostFusedRunner`)

After evaluating both 3-session `"cuda"` `OrtValue` chaining (`BoostGpuChainRunner`, later removed) and monolithic static-shape fusion on RTX 4090 and RTX 3050 Laptop GPU, Boost Mode unifies all supported Execution Providers (`tensorrt_rtx`, `cuda`, `directml`, `cpu`, `openvino` GPU/CPU, `mlx`, and `webgpu`) onto one monolithic static-shape fused session (`BoostFusedRunner`). Fusing `Embedder`, optional static in-graph signed `INT8` (SQ8) index retrieval, pitch estimation (`RMVPE`/`FCPE`), rolling raw-Hz F0 history, optional fixed formant warp, Mel quantization, and progressively trimmed `RVC` removes cross-session dispatch and intermediate host copies (using cached `QUInt8` embedder quantization and bounded intra-op spinning on `CPU`, and offline-calibrated static U8/S8 QDQ front-end modules with 2D `ConvTranspose` promotion on `[OpenVINO] CPU (QDQ)`). On `CUDA`, baking `rvc_p_len`, rewriting `STFT` to `Conv1D` DFT, and selective FP16 (including `FCPE` Conformer-backbone FP16 after `fold_fcpe_squeeze_if()`) unlock whole-pipeline `enable_cuda_graph=1` capture with faster startup and model switching. On `TensorRT-RTX`, selective FP16 with runtime `p_len` and fixed `"cuda"` `OrtValue` `IOBinding` (plus `cudart` D2D history copies) delivers the lowest per-chunk latency and better tolerance to GPU/VRAM downclocking, while `DirectML`, `OpenVINO` GPU, `MLX`, and `WebGPU` apply matching selective FP16 and backend-specific graph rewrites (`MLX` lowers static `RMVPE` intermediate 3x3 convolutions and RVC `enc_p`/`flow` 1D convolutions to `Im2Col + MatMul` before FP16 conversion; `WebGPU` enables WebGPU Graph Capture with static `BiGRU` unrolling and in-graph GPU PRNG). `boost_mode` is stored per model (`params.json` / `/api/models/{model_id}`), keeps `index_ratio` live-adjustable when started above `0%` on a supported index within the device memory budget (skipping index embedding and locking `index_ratio` when started at `0%` or when an index is oversized/unsupported), and locks `formant_shift` while running so `formant_shift=0` removes the `+3` semitone decoder reserve while keeping live `pitch_shift` and `input_pitch_shift` adjustments.

- Details:
  - [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md)

### Why Forge uses `sinc_medium` for `VoiceChanger` I/O resampling

`VoiceChanger` (`resampler_in`, `resampler_out`, and `resampler_monitor`) previously used `libsamplerate`'s `sinc_best`. On an 80 ms chunk on the reference Windows workstation, `sinc_best` holds `143` samples (`8.94 ms`) on `48 kHz -> 16 kHz` input and `172` samples (`3.58 ms`) on `40 kHz -> 48 kHz` output (`215` samples / `4.48 ms` on `32 kHz -> 48 kHz`), totaling `12.52 ms` (`13.42 ms` for 32 kHz models) of streaming lookahead latency plus `~2.10 ms` of isolated CPU time (`~3.17 ms` with monitor output enabled).

Switching `IO_RESAMPLER_CONVERTER` in `backend/vcclient/voice_changer/voice_change_manager/voice_changer.py` to `sinc_medium` lowers I/O lookahead to `4.05 ms` (`2.88 ms` in + `1.17 ms` out; `4.34 ms` for 32 kHz models)—a reduction of `8.47 ms` (`9.08 ms` for 32 kHz)—and cuts isolated CPU time to `~0.69 ms` (`~1.04 ms` with monitor output). That captures ~78–79% of the latency and CPU reduction available from `sinc_fastest` while keeping `libsamplerate`'s 90% Nyquist passband (~121 dB SNR; flat to 7.2 kHz at 16 kHz, 18.0 kHz at 40 kHz, and 14.4 kHz at 32 kHz).

`sinc_fastest` was not selected for `VoiceChanger` I/O despite offering a further `1.69 ms` input and `0.67 ms` output lookahead reduction (`40 kHz -> 48 kHz`). In feature and pitch comparisons against `sinc_best` on `48 kHz -> 16 kHz` input:

- On 48 kHz full-band speech (`~20 kHz` bandwidth), `sinc_fastest` lowered `ContentVec` `unit12` `p5` cosine similarity from `0.9953` (`sinc_medium`) to `0.9813` and reduced the FAISS Top-1 ID match rate on `つくよみちゃん` from `88.7%` to `83.2%`.
- On JVS 3-speaker speech, `sinc_fastest` raised `FCPE` `p95` pitch deviation from `6.11` to `13.08 cents` (`V/UV` agreement `99.79% -> 99.24%`).
- `RMVPE` stayed within `0.13 cents` median under both `sinc_medium` and `sinc_fastest`.

Unity-ratio paths (`ratio == 1.0`, such as 48 kHz models paired with 48 kHz devices) continue to bypass `libsamplerate` entirely. Conditional helper stages—`RnnoiseProcessor` when `input_sample_rate != 48000`, `InputPitchShifter`, and stateless `_resample_formant_output`—remain on `sinc_fastest`.

### Why Forge runs RNNoise incrementally on an input-preparation thread during chunk accumulation

Previously, `VoiceChanger.convert_chunk_bulk()` accumulated raw `10 ms` (`480`-sample Server Mode) or `42.67 ms` (`2,048`-sample Client Mode) packets until a full `chunk_size` arrived, and only then ran `RnnoiseProcessor.process()` over the entire chunk inside `_convert_chunk()` on `bulk_process`. On the reference Windows workstation (Ryzen 9 7950X, `48 kHz`), running full-chunk RNNoise after the chunk boundary stalled conversion by `3.22 ms` (`80 ms` chunk), `4.84 ms` (`118 ms` chunk), `10.16 ms` (`250 ms` chunk), and `20.22 ms` (`500 ms` chunk)—and up to `22.55 ms` at `44.1 kHz` (`500 ms`). In addition, whenever `chunk_size % 480 != 0` (such as `118 ms` = `5,664` samples or any `44.1 kHz` chunk), `RnnoiseProcessor.process()` set `_cushioned = True` and prepended `480` leading zeros (`+10.0 ms` permanent delay).

`VoiceChanger` now runs `RnnoiseProcessor.process_streaming()` incrementally as sub-chunks arrive on a dedicated real-time input-preparation thread (`prep_process`, inside `realtime_audio_thread()`), fed from `convert_chunk_bulk()` through a 16-slot pre-allocated ring pool (`_prep_subchunk_pool`):

- **Bit-identical output without cushion delay**: Frame-streamed `480`-sample RNNoise matches chunked `3,840`-sample `RnnoiseProcessor.process()` with `max_abs_diff = 0.0` at `48 kHz` (and `0.0` resampler output difference at `44.1 kHz -> 48 kHz`), while keeping `_cushioned = False` to remove the `10.0 ms` leading-zero delay on non-480-multiple chunk sizes. Toggling `enable_noise_suppression` from `True` to `False` mid-stream calls `flush_and_reset()` to emit any partial `< 480`-sample remainder before resetting RNNoise state.
- **Post-chunk latency and callback overhead** (`6 ms` simulated inference stub, `48 kHz`, paced real-time arrival on Ryzen 9 7950X):
  - **Server Mode (`480`-sample / `10 ms` packets)**: Only the final `10 ms` packet's RNNoise frame runs after the chunk boundary, keeping post-chunk `p50` overhead above `rnnoise=False` at `+0.62 ms` (`80 ms`: `6.39 -> 7.01 ms`), `+0.70 ms` (`118 ms`: `6.32 -> 7.02 ms`), and `+0.48 ms` (`500 ms`: `6.30 -> 6.78 ms`) instead of `3.22–20.22 ms`.
  - **Client Mode (`2,048`-sample / `42.67 ms` packets)**: Post-chunk `p50` overhead above `rnnoise=False` is `+1.85 ms` (`80 ms`: `6.52 -> 8.37 ms`), `+2.38 ms` (`118 ms`: `6.26 -> 8.64 ms`), and `+1.88 ms` (`500 ms`: `6.58 -> 8.46 ms`). When a `chunk_size` boundary leaves a `< 480`-sample remainder inside the streaming FIFO on a non-480-multiple packet stream, emitting that chunk waits for the next WebSocket packet (`118 ms` `p95 = 51.31 ms` in the synthetic stub run).
  - **Non-48 kHz resampler-lookahead priming**: When `sample_rate != 48000`, `RnnoiseProcessor.process_streaming()` compensates for the initial `sinc_fastest` filter lookahead deficit on both the up-resampler and down-resampler (`~0.89 ms` total at `44.1 kHz`: `21` samples @ `48 kHz` + `20` samples @ `44.1 kHz`, computed dynamically from the first non-empty output ratio). Without this priming, `10 ms` `44.1 kHz` callbacks (`441` samples) slip across two `10 ms` boundaries (`+20 ms` emission lag, raising `80 ms` true signal-onset latency to `120.74 ms`). With priming, every `10 ms` callback emits `10 ms` from the first packet, lowering `44.1 kHz` Server Mode true signal-onset latency (excluding model inference time) versus the previous cushioned path by `-13.33 ms` (`80 ms`: `114.98 -> 101.65 ms`), `-15.23 ms` (`118 ms`: `164.90 -> 149.67 ms`), and `-31.88 ms` (`500 ms`: `553.53 -> 521.65 ms`).
  - **Ingress callback isolation & telemetry**: Running `process_streaming()` directly inside `convert_chunk_bulk()` yielded similar post-chunk latency (`6.91 ms` vs. `6.85 ms` in the `80 ms` 2-thread vs. producer simulation) but raised PortAudio/`asyncio` callback time from `p50 = 0.012 ms` (`p99 = 0.033 ms`) to `p50 = 0.547 ms` (`p99 = 0.765 ms`). Using `prep_process` keeps ingress callbacks near `12 μs`, overlaps chunk `N+1` RNNoise with chunk `N` inference, and keeps `PerformanceData.elapsedTime` (`Conversion time`) scoped to `bulk_process`.

Direct non-bulk calls to `vc.convert_chunk()` / `vc._convert_chunk()` retain inline `RnnoiseProcessor.process()` when `bulk_process_start_flag` is `False`.
