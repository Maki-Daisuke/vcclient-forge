---
title: "VCClient Forge Knowledge Base"
version: "0.1.0"
okf_version: "0.2"
description: "Open Knowledge Format bundle capturing architectural insights, reverse-engineering findings, and modernization decisions for VCClient Forge."
entries:
  - rationales.md
  - implementation-roadmap.md
  - origin-and-reverse-engineering.md
  - architectural-evolution.md
  - decompyle-plus-plus-traps-and-fixes.md
  - modern-runtime-and-toolchain.md
  - frontend-architecture-and-roadmap.md
  - streamlined-pitch-estimation-and-torch-free-pipeline.md
  - sub-2gb-portable-distribution-and-packaging.md
  - deprecating-and-removing-beatrice.md
  - deprecating-and-removing-ngrok.md
  - server-first-architecture-and-static-pipeline-roadmap.md
  - hybrid-cpu-gpu-pipeline-architecture.md
  - inversion-of-control-and-process-lifecycle.md
  - migrating-desktop-host-from-tauri-to-wails.md
  - remote-backend-tcp-proxy-architecture.md
  - npu-cpu-hardware-acceleration-and-universal-distribution.md
  - device-config-and-unified-hardware-descriptor.md
  - automatic-crossfade-and-boundary-stitching.md
  - snapshot-driven-pipeline-and-stateless-control-api.md
  - api-reference.md
  - tensorrt-rtx-and-cuda-graph-evaluation.md
  - per-device-onnx-optimization-and-cache-architecture.md
  - rvc-embedder-compatibility-and-selection.md
  - optional-sample-model-import.md
  - cpu-session-options-and-threading-rationale.md
  - rmvpe-input-length-and-extra-frame-rationale.md
  - boost-mode-architecture-and-ep-dispatch-rationale.md
  - openvino-cpu-graph-experiments.md
  - cross-platform-ep-benchmarks.md
  - optional-migraphx-on-linux.md
---

# VCClient Forge Knowledge Base

This knowledge bundle documents the reverse-engineering discoveries, historical architecture, bug fixes, and engineering decisions established during the development of **VCClient Forge** (a community-driven modernization and fork of `w-okada/voice-changer` v2.0.78-beta).

For recommended implementation order, dependencies, and conditional experiments, start with the **[Consolidated Implementation Roadmap](./implementation-roadmap.md)**. For the current backend HTTP and WebSocket specification, see the **[HTTP & WebSocket API Reference](./api-reference.md)**. For a quick overview of key design choices before reading individual articles, start at **#0** below.

## Knowledge Map

0. **[Architectural & Design Rationales](./rationales.md)**
   Consolidated index of Forge's core engineering and product decisions ("why Forge is designed this way"), focusing on high-level reasoning and tradeoffs with links to the detailed documents below.

1. **[Origin and Reverse Engineering](./origin-and-reverse-engineering.md)**
   Why Forge reconstructed the unavailable 2.x source from the v2.0.78-beta binary distribution, and how bytecode extraction, decompilation, and disassembly made that possible. Explains the choice of an RVC-capable baseline and the model ecosystem behind Forge's dedicated RVC focus.

2. **[Architectural Evolution](./architectural-evolution.md)**
   How upstream evolved from a monolithic 1.x server into the modular 2.x application, and how Forge reorganized the inherited monorepo. Covers frontend/backend separation, entry-point consolidation, a stable frontend build location for the UI replacement, and removal of the redundant terminal UI.

3. **[Decompyle++ Bytecode Errors and Critical Fixes](./decompyle-plus-plus-traps-and-fixes.md)**
   Symptom-to-fix post-mortems from restoring the reconstructed application: native audio startup, CPU provider selection, server startup, API response validation, and WASAPI compatibility. Shows how disassembly and root-cause analysis exposed broken control flow, calls, and defaults.

4. **[Modern Runtime and Toolchain](./modern-runtime-and-toolchain.md)**
   How Forge makes development and distribution reproducible with pinned Python environments, `uv` dependency locking, and unified npm tasks. Covers the ONNX Runtime hardware backends, automatic CUDA library discovery, and automated standalone packaging.

5. **[Frontend Architecture: Svelte 5, Native WebSocket, and Desktop Packaging](./frontend-architecture-and-roadmap.md)**
   Why the legacy UI needed a redesign and why Forge selects Svelte 5 + Vite and Wails v3. The Svelte 5 UI (`frontend/`) serves both Server Mode and native WebSocket Client Mode (`/api/ws/audio`, `/api/ws/status`) in production, replacing `web_front/` while preserving the 13 community translation dictionaries.

6. **[Pitch Estimation: RMVPE Default and FCPE Alternative](./streamlined-pitch-estimation-and-torch-free-pipeline.md)**
   Why Forge chooses the RVC ecosystem's widely used RMVPE as its default and retains FCPE as an alternative. Consolidating pitch estimation reduces maintenance and user decision friction, with both estimators running through ONNX Runtime and NumPy.

7. **[Sub-2GB Portable Distribution and Packaging Architecture](./sub-2gb-portable-distribution-and-packaging.md)**
   How Forge fits a standalone NVIDIA distribution under GitHub Releases' 2 GiB per-asset limit using ONNX inference, CPU-only PyTorch for export, selected CUDA/TensorRT-RTX dependencies, selective native binary extraction (such as RNNoise), PyInstaller onedir, and 7z compression. Covers the 1.228 GiB historical CUDA baseline, external writable data, safe workspace cleanup, and remaining packaging headroom.

8. **[Deprecating and Pruning Beatrice](./deprecating-and-removing-beatrice.md)**
   Why Forge chose to remove Beatrice even after restoring a working backend: distinct UI requirements and cross-platform native builds impose substantial maintenance costs, while dedicated Beatrice tools already exist. Concentrating on RVC keeps the application cohesive and development resources focused.

9. **[Deprecating and Removing ngrok](./deprecating-and-removing-ngrok.md)**
   Why ngrok no longer belongs in Forge: Colab's restrictions have largely ended the historical free-Colab workflow, and remote audio round trips conflict with the project's local real-time purpose. Includes Tailscale Serve as optional, separately managed access to a user's own host.

10. **[Server-First Audio Architecture & Pipeline Roadmap](./server-first-architecture-and-static-pipeline-roadmap.md)**
    A roadmap toward local round-trip latency of 100 ms or less, built around native Server Mode, fixed-length inference, direct output delivery, and bounded buffering. Details the architectural pivot from monolithic graph fusion to concurrent hybrid pipelining (CPU preparation overlapped with GPU vocoder synthesis via bounded double-buffering) and lightweight vocoder exploration.

11. **[Inversion of Control: Client-Driven Architecture and Process Lifecycle](./inversion-of-control-and-process-lifecycle.md)**
    How Forge inverts the legacy Python-centric master/slave model by isolating the Python backend to a pure HTTP/WebSocket server, shifting UI and browser launching to client launchers (Wails, shell scripts), and standardizing process lifecycle management via standard OS signals.

12. **[Migrating Desktop Host from Tauri to Wails v3](./migrating-desktop-host-from-tauri-to-wails.md)**
    Why Forge migrates its desktop wrapper from Tauri v2 (Rust) to Wails v3 (Go). In a system where heavy lifting is handled by Python/ONNX and UI is rendered by WebView2, Rust's runtime advantages are negligible compared to the high cost of build times, permission ceremony, and boilerplate. Wails v3 provides fast builds, concise process control, pure Go Windows builds without CGO, and declarative script injection (`WebviewWindowOptions.JS`) that eliminates native event hooking while reusing all existing bootstrap assets.

13. **[Hybrid CPU-GPU Pipelining vs. Monolithic Graph Fusion](./hybrid-cpu-gpu-pipeline-architecture.md)**
    Component benchmarks on Ryzen 9 7950X and RTX 4090 motivate an experiment with overlapping CPU preparation and GPU synthesis. See the roadmap for the end-to-end comparison still to be done.

14. **[Remote Backend TCP Proxy & Localhost Secure Context](./remote-backend-tcp-proxy-architecture.md)**
    How Forge replaces upstream's self-signed HTTPS certificate generation and browser certificate warnings. By embedding a Layer-4 TCP proxy (`--remote`) in the desktop host, the browser connects to `127.0.0.1`, satisfying WebAudio's Secure Context requirement without self-signed certificates.

15. **[Modern Client Hardware Acceleration: AVX-512, NPUs, Execution Providers, and Universal Distribution](./npu-cpu-hardware-acceleration-and-universal-distribution.md)**
    Re-evaluates the assumption that real-time voice conversion strictly requires discrete GPUs. Features empirical telemetry from Zen 4 (RMVPE 7.35 ms), Intel Lunar Lake (RMVPE 5.09 ms on NPU, FCPE 1.19 ms on Arc GPU), and Apple Silicon M2 (`MLXExecutionProvider` over Metal vs. historical CoreML). Details NPU static shape resolution (`reshape_input`), in-memory 4D graph surgery enabling OpenVINO GPU RVC synthesis, the migration from CoreML to MLX on macOS 14+ ARM64, and the edition matrix, including experimental Linux WebGPU.

16. **[DeviceConfig & Catalog Index Architecture](./device-config-and-unified-hardware-descriptor.md)**
    Describes catalog indices, per-provider adapter selection (including TensorRT-RTX, CUDA, MLX, OpenVINO, DirectML, and Linux WebGPU), and automatic compute-device recommendation. Covers compatibility with the legacy settings field and the current `/api/devices/compute*` API.

17. **[Automatic Crossfade & Buffer-Boundary Stitching](./automatic-crossfade-and-boundary-stitching.md)**
    Analyzes why manual crossfade duration configuration (`crossfade_sec`) is eliminated in favor of a fixed pipeline target (`CROSSFADE_SEC = 0.03`) and why `SOLA_SEARCH_FRAME_SEC = 0.012` (12 ms) is retained over 10 ms under decoder left-boundary slicing, including continuous-margin frame rounding for implemented progressive decoder trimming. Discusses unwindowed SOLA phase alignment, the latency-quality tradeoff behind 30 ms, and how adaptive clamping prevents array broadcast exceptions on short output chunks.

18. **[Snapshot-Driven Conversion Engine & Decoupled Storage/Device APIs](./snapshot-driven-pipeline-and-stateless-control-api.md)**
    Documents the historical pre-refactor control coupling and the implemented architecture: a RESTful snapshot-driven session resource (`GET` / `PUT` / `DELETE /api/session`, engine execution driven by immutable active snapshots with server-enforced `409 Conflict` policies), pure persistence APIs (`/api/settings`, `/api/models*` with NanoID folders and `catalog.json`), and explicit device discovery/auto-selection (`/api/devices/*`).

19. **[HTTP & WebSocket API Reference](./api-reference.md)**
    Complete specification of the implemented Domain HTTP REST, multipart model/icon, native WebSocket (`/api/ws/status`, `/api/ws/audio`), and SPA/docs endpoints, including unified JSON error envelopes (`ApiErrorResponse`), `ETag`/`If-Match` concurrency, and removed legacy routes.

20. **[Evaluation & Implementation Notes: TensorRT-RTX EP, CUDA Graph, and Windows EP Alternatives](./tensorrt-rtx-and-cuda-graph-evaluation.md)**
    Benchmark, packaging evaluation, and implemented integration notes for `onnxruntime-ep-nv-tensorrt-rtx-cu13` (`>=0.5.0`) alongside `onnxruntime-gpu`, explaining why Standard Mode keeps `CUDAExecutionProvider` without CUDA Graph (while Boost Mode enables whole-pipeline CUDA Graph replay) while enabling CUDA Graph via `NvTensorRTRTXExecutionProvider`, plus constraints observed for Windows WebGPU EP and Windows ML.

21. **[Per-Device ONNX Optimization & Cache Architecture](./per-device-onnx-optimization-and-cache-architecture.md)**
    Design rationale for keeping canonical FP32 ONNX models device-agnostic (including export-time `onnxscript.optimizer` graph simplification), avoiding cross-EP regressions from precision/op-fusion tools, and a proposed content-addressed per-EP / per-device derived ONNX cache keyed on model hash and physical device identity.

22. **[RVC Embedder Compatibility, Metadata Resolution & Per-Model Selection](./rvc-embedder-compatibility-and-selection.md)**
    Documents the implemented runtime embedder support (`ContentVec` and `Japanese HuBERT (rinna)`), shared Applio (`embedder_model`) / ddpn (`embedder_name`) metadata resolution with verbatim fallback preservation, channel-independent per-model embedder selection (`auto`, `contentvec`, `japanese-hubert-base`) via `POST /api/models`, `PUT /api/models/{model_id}`, and the Model Advanced Settings UI, and planned Applio `.onnx` / embedder follow-up work.

23. **[Optional Sample Model Import](./optional-sample-model-import.md)**
    Explains why sample downloads are optional, how users add samples from the UI, and which download restrictions apply.

24. **[CPU Execution Provider SessionOptions & Threading Rationale](./cpu-session-options-and-threading-rationale.md)**
    Documents the empirical five-architecture rationale for moving CPU threading out of ignored `provider_options` into `SessionOptions` (`ORT_SEQUENTIAL` and `max(1, min(8, (os.cpu_count() or 2) // 2))` intra-op threads), the current spinning policy, cached per-channel `QUInt8` embedder `MatMul` dynamic quantization, and why `spin_duration_us`, `ORT_PARALLEL`, and OS-specific core probing were rejected.

25. **[RMVPE Input-Length Alignment, Causal Accuracy, and the 2-Second Extra-Frame Cap](./rmvpe-input-length-and-extra-frame-rationale.md)**
    Documents the causal JVS pitch-error and latency measurements behind aligning RMVPE inputs to 32-mel-frame boundaries (`160 * (32 * n - 1)` samples), tracking `extra_frame_sec` with rolling raw-Hz F0 history for trimmed remainder frames, and capping `extra_frame_sec` at `2.0 s`. Covers the distinction between causal same-right-edge and offline future-seeing references, plus the `ContentVec` comparison beyond `2.0 s`.

26. **[Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md)**
    Documents the implemented per-model Boost Mode toggle (`boost_mode: bool = False`), the measured comparison across `DirectML`, `CPU`, `TensorRT-RTX`, `CUDA`, `OpenVINO` GPU, and `MLX` execution, why Forge unifies all supported EPs (`tensorrt_rtx`, `cuda`, `directml`, `cpu`, `openvino` GPU/CPU, `mlx`, and `webgpu`) onto monolithic static-shape graph fusion (`BoostFusedRunner`), in-graph `INT8` (SQ8) index retrieval and memory budgeting (`boost_index.py`), `TensorRT-RTX` vs `CUDA` role positioning, Tier-2 LRU caching, and the UI/API lifecycle for `index_ratio` and `formant_shift`.

27. **[OpenVINO CPU Graph Experiments](./openvino-cpu-graph-experiments.md)**
    Covers the optional OpenVINO CPU QDQ device, offline calibration, Standard and Boost timings, and listening comparisons.

28. **[Cross-Platform Execution Provider Benchmarks](./cross-platform-ep-benchmarks.md)**
    Unified `80 ms` paced `VoiceChanger.convert_chunk()` benchmark matrix (`Boost OFF / ON` × `RMVPE / FCPE`, Amitaro, `extra = 310 ms`, `48 kHz`) and reproduction guide across Windows, Linux, and macOS hosts.

29. **[Optional MIGraphX Acceleration on Linux x64](./optional-migraphx-on-linux.md)**
    Proposed AMD GPU runtime download from Inference Settings in both Linux x64 editions, with GPU detection, package sizes, and compatibility checks. Explains why Forge is deferring Windows ML and the AMDGPU EP.
