---
type: roadmap
title: "Consolidated Implementation Roadmap"
description: "Remaining audio and inference work, ordered by dependency, with conditional experiments."
tags: [roadmap, priorities, architecture, frontend, audio, packaging]
timestamp: 2026-12-28T00:00:00Z
---

# Consolidated Implementation Roadmap

Remaining work for Forge's local, single-user audio pipeline. Priorities are ordered by dependency. The [knowledge map](./index.md) and [API reference](./api-reference.md) describe the existing architecture.

## 1. Measure sustained audio behavior

- Run at least 30 minutes of continuous and silent-input conversion. Record microphone-to-output latency, queue age, dropped audio, underflows, and clock drift.
- Validate browser audio under sustained load and across disconnect/reconnect, including remote connections where practical. Verify live control edits and error recovery against the real backend.
- Use the results as a baseline for stream changes. See [Measurement baseline](./server-first-architecture-and-static-pipeline-roadmap.md#phase-0-measurement-baseline).

## 2. Finish the native fixed-chunk audio path

- Move window preparation and result collection out of the input callback. Reuse the serial inference worker and deliver completed audio to outputs without waiting for another input callback.
- Use owned, reusable buffers and bounded queues. Define backlog limits in audio time, silence on underflow, and how to discard stale results and reset history after a discontinuity.
- Verify sample counts, correct rate and gain handling, independent main/monitor output buffering, safe restart, and stable queue age in long runs.
- Evaluate defaulting new configurations to native audio while preserving existing mode selections. See [Fixed-chunk worker](./server-first-architecture-and-static-pipeline-roadmap.md#phase-1-server-first-defaults--fixed-chunk-worker).

## 3. Evaluate mixed native/browser routing

After validating both audio paths, evaluate independent native or browser inputs and outputs. Define which combinations to support and verify clock drift, network jitter, sample-rate conversion, output isolation, and disconnect recovery. See [Audio adapter and routing contracts](./server-first-architecture-and-static-pipeline-roadmap.md#37-future-roadmap-audio-adapter-contracts-output-routing-and-control-separation).

## 4. Evaluate inference optimizations

Forge retains its pure-ONNX Runtime architecture (preserving `.onnx`-only model assets, RVC v1/v2, `rinna_hubert_base`, `FCPE`, formant shift, and cross-vendor EP portability) rather than maintaining per-platform native C++ inference backends. Already implemented across the ONNX stages: `NvTensorRTRTXExecutionProvider` with CUDA Graph, pre-allocated host pipeline/audio buffers, single-output `ContentVec` evaluation, double-buffered host-output `IOBinding` (`OrtSingleOutputRunner`), `np.repeat` / pre-allocated feature upscaling, FAISS direct-map `reconstruct_batch` with a rolling 50-fps retrieved-vector cache, OpenMP passive waiting, warmup FAISS thread tuning, Windows background power-throttling opt-out / audio priority, export-time `onnxscript.optimizer` cleanup, explicit DirectML `SessionOptions` (`enable_mem_pattern = False`, `ORT_SEQUENTIAL`), [CPU `SessionOptions` threading](./cpu-session-options-and-threading-rationale.md) (`ORT_SEQUENTIAL`, `intra_op_num_threads = max(1, min(8, (os.cpu_count() or 2) // 2))`, intra-op spinning with `session.force_spinning_stop="1"`, and cached per-channel `QUInt8` embedder `MatMul` dynamic quantization), `sinc_medium` I/O resampling (`VoiceChanger.IO_RESAMPLER_CONVERTER`, replacing `sinc_best`), and progressive context trimming (`backend/vcclient/device/rvc_trim_patch.py`) paired with a rolling raw-Hz F0 history buffer that preserves previously estimated F0 across the oldest Extra frames trimmed by RMVPE's 32-frame boundary alignment (retiring legacy `npy_offset` `// 360` pre-encoder trimming).

Planned inference work is sequenced so each stage establishes the graph and runtime invariants needed by the next:

1. **Boost Mode (with in-graph SQ8 index support) and conditional follow-ups**:
   - Implemented as a per-model pre-session toggle (`boost_mode: bool = False` in `StoredModelParams` / `params.json` / `/api/models/{model_id}` and `SessionSnapshot`, locked while starting/running) unified onto one monolithic static-shape fused session (`BoostFusedRunner` in `backend/vcclient/device/rvc_boost.py`) backed by the Tier-2 LRU cache (`<tempdir>/vcclient/boost_onnx_cache/`, max `2` `.onnx` entries plus shared `index_sq8_*.bin` caches):
     - **Unified graph fusion (`tensorrt_rtx`, `cuda`, `directml`, `cpu`, `openvino` GPU, `mlx`, `webgpu`, and CPU fallback)**: Fuses `Embedder`, optional static in-graph `INT8` (SQ8) IVF/Flat index retrieval (`backend/vcclient/device/boost_index.py`), pitch estimation (`RMVPE`/`FCPE`), rolling raw-Hz F0 update, optional fixed formant warp, Mel quantization, and progressively trimmed `RVC` into one static-shape session.
       - **`cuda`** (fast startup/switching & balanced low latency): bakes `rvc_p_len`, rewrites onesided `STFT` nodes to constant DFT `Conv1D` graphs, applies selective FP16 (`fp16_patch.py` `v2`, including `RMVPE` FP16 ResU-Net and `FCPE` Conformer-backbone FP16 after `fold_fcpe_squeeze_if()`), binds SQ8 index tables once as fixed GPU `OrtValue` inputs when enabled, and enables `enable_cuda_graph=1` (`gpu_graph_id` ping-pong capture for F0 and/or indexed models + `cudart` D2H).
       - **`tensorrt_rtx`** (lowest per-chunk latency & downclock margin): applies selective FP16 (same components, including `RMVPE` FP16 ResU-Net and `FCPE` Conformer-backbone FP16 after `fold_fcpe_squeeze_if()`), keeps runtime `p_len: int64[1]` for Myelin compatibility, and binds one fixed `"cuda"` `OrtValue` `IOBinding` (including SQ8 index tables when enabled) with `cudart` D2D history copies (`next_pitchf -> prev_pitchf`, `next_retr_feats -> prev_retr_feats`) + D2H audio copy (replacing the earlier 3-session `BoostGpuChainRunner` path). Standard Mode retains cached dynamic FP16-ResUNet `RMVPE`, selective-FP16 `Embedder`, and `OrtSingleOutputRunner` GPU `IOBinding`.
       - **`cpu`**: reuses cached per-channel `QUInt8` embedder `MatMul` dynamic quantization (`CpuOnnxCacheDir`), references shared `index_sq8_*.bin` via `TensorProto.EXTERNAL` when enabled, and stops spinning idle workers after each inference.
       - **`directml`**: applies `rewrite_fcpe_splits_to_slices()`, bakes `rvc_p_len`, applies selective FP16 (`fp16_patch.py` `v2`, including FCPE Conformer-backbone FP16 after `fold_fcpe_squeeze_if()`), and references shared `index_sq8_*.bin` via `TensorProto.EXTERNAL` when enabled.
       - **`openvino` GPU**: keeps `EXECUTION_MODE_HINT="ACCURACY"`, bakes `rvc_p_len` (required for oneDNN FP16 Conv primitive selection), applies selective FP16 (keeping `cond_layer` and `dec/cond` in `FLOAT32`, plus FCPE Conformer-backbone FP16 after `fold_fcpe_squeeze_if()`), rewrites `FCPE` `STFT` nodes to constant DFT `Conv1D` graphs, and promotes RVC 1D `ConvTranspose` nodes to 2D (`rewrite_1d_conv_transpose_to_2d()`) for `RMVPE` to avoid OpenVINO GPU `ocl:ref:any` fallback alongside `GRU`.
       - **`mlx` (Apple Silicon Metal)**: bakes `rvc_p_len`, applies selective FP16, and rewrites `FCPE` `STFT` nodes to constant DFT `Conv1D` graphs (`FCPE` and `noF0` models; skips monolithic fusion for `RMVPE` on MLX and gates F0 Boost Mode to `FCPE` in the macOS UI).
     - **Plan B `Index Rate` lifecycle & `formant_shift` lock**: `Index Rate` stays editable while stopped in Boost Mode. Starting at `index_ratio == 0.0` skips index embedding completely (no extra latency or memory) and locks `index_ratio` while running (`boost_index_disabled_reason: "zero_ratio"`). Starting with `index_ratio > 0.0` embeds the signed `INT8` (SQ8) `IndexIVFFlat` (`nprobe == 1`, `METRIC_L2`) or small `IndexFlat` (`<= 2,048` vectors) table within the per-device memory budget (`10%` of discrete VRAM or `5%` of shared/host RAM, clamped to `16–512 MiB`, `L_max <= 1,024`, `c_ids <= 32 MiB`) and keeps `index_ratio` live-adjustable (`0.0..1.0`) while running; oversized or unsupported indexes fall back to index-free Boost with `boost_index_disabled_reason: "too_large" | "unsupported"` and an inline UI notice directing users to Standard Mode. `formant_shift` stays editable while stopped and rejects live changes with `409` while running. Scalar `pitch_shift` and `input_pitch_shift` remain live-adjustable.
   - See [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md) for RTX 4090 / RTX 3050 Laptop measurements, in-graph SQ8 index verification, `TensorRT-RTX` vs `CUDA` role tradeoffs, and GPU/VRAM clock behavior.
   - Conditional follow-ups: evaluate optional `.pth` export support for dynamic trim lengths; benchmark Boost Mode (including in-graph SQ8 index) on unmeasured hardware (Turing GPUs under `CUDA` CUDA Graph / `TensorRT-RTX`, `OpenVINO` GPU/NPU, Apple Silicon under `MLX`, AMD `DirectML`/`WebGPU`).

Supporting platform and runtime investigations (pursued as measurements justify them):

- Evaluate [optional MIGraphX acceleration](./optional-migraphx-on-linux.md) on Linux x64 in both `standard` and `nvidia` packages. Verify plugin compatibility and compare sustained performance with WebGPU on the RX 9060 XT.
- Investigate NPU front-end offload, lightweight vocoders, and remaining `CUDA` / `TRT-RTX` evaluation items (broader model variants, low-VRAM Ampere behavior, and cold-cache warmup progress feedback). See [Hybrid CPU-GPU pipelining](./hybrid-cpu-gpu-pipeline-architecture.md), [Stable runtime shapes](./server-first-architecture-and-static-pipeline-roadmap.md#phase-2-stable-runtime-shapes--gpu-io-binding), and [TensorRT-RTX & CUDA Graph Evaluation](./tensorrt-rtx-and-cuda-graph-evaluation.md#7-remaining-follow-up-questions).
- Keep canonical `.onnx` models in `model_dir/` and `modules/` device-agnostic FP32 while materializing EP-specific transforms (graph-boundary slicing, static-shape folding, or selective FP16) only in the disposable Tier-2 derived ONNX cache.
- Keep DirectML in Windows `standard` and monitor upstream `onnxruntime-ep-webgpu` deployment requirements. Revisit [Windows ML and the AMDGPU EP](./optional-migraphx-on-linux.md#windows-ml-and-the-amdgpu-ep) if DirectML limits runtime upgrades or same-GPU measurements justify supporting an additional Windows 11 24H2+ path.

## 5. Expand Applio ONNX and embedder compatibility

- Support direct import and inference of Applio-exported `.onnx` models without requiring `.pth` re-export.
- Evaluate and integrate additional Applio-ecosystem embedders (such as Spin-v2) within Forge's pure-ONNX runtime and packaging budget, leveraging the preserved raw embedder metadata written during checkpoint export. See [RVC Embedder Compatibility & Selection](./rvc-embedder-compatibility-and-selection.md).

## Conditional work

- **FAISS SQ8** — Compare in-memory SQ8 with IVFFlat on representative indexes and query sizes. Preserve the source file and original float32 vectors. Compare search latency, memory, startup cost, ID agreement, and audio quality with the same search settings where supported.
- **Runtime component exchange** — Evaluate in-flight swaps where interruption matters, after defining state compatibility and restart behavior.
- **Buffer and control abstractions** — Consider rings, separate postprocessing, or reactive control only when measurements or concrete coordination needs justify them.
- **Package size** — Evaluate reductions against a measured self-contained archive for the same platform and edition. See [Packaging headroom](./sub-2gb-portable-distribution-and-packaging.md#4-future-headroom-and-roadmap).
