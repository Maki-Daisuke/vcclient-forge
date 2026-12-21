---
type: roadmap
title: "Consolidated Implementation Roadmap"
description: "Remaining audio and inference work, ordered by dependency, with conditional experiments."
tags: [roadmap, priorities, architecture, frontend, audio, packaging]
timestamp: 2026-12-21T00:00:00Z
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

Forge retains its pure-ONNX Runtime architecture (preserving `.onnx`-only model assets, RVC v1/v2, `rinna_hubert_base`, `FCPE`, formant shift, and cross-vendor EP portability) rather than maintaining per-platform native C++ inference backends. Already implemented across the ONNX stages: `NvTensorRTRTXExecutionProvider` with CUDA Graph, pre-allocated host pipeline/audio buffers, single-output `ContentVec` evaluation, double-buffered host-output `IOBinding` (`OrtSingleOutputRunner`), `np.repeat` / pre-allocated feature upscaling, FAISS direct-map `reconstruct_batch`, OpenMP passive waiting, warmup FAISS thread tuning, Windows background power-throttling opt-out / audio priority, and export-time `onnxscript.optimizer` cleanup.

Planned inference work is sequenced so each stage establishes the graph and runtime invariants needed by the next:

1. **Fix CPU `SessionOptions` threading configuration**: Move CPU threading settings out of ignored `CPUExecutionProvider` `provider_options` (`backend/vcclient/device/providers/cpu.py`) into `ort.SessionOptions` (`backend/vcclient/device/data_types.py`). Benchmark `intra_op_num_threads` scaling and `ORT_SEQUENTIAL` vs. `ORT_PARALLEL` across representative CPUs to avoid oversubscription and cross-CCD contention on small batch-1 chunks without hardcoding a single core count for low-core machines.
2. **Progressive context trimming with rolling F0 history**:
   - Pass full `extra_frame_sec` context to `TextEncoder`, trim intermediate latent context before `Flow`, and slice before `HiFi-GAN` so waveform generation covers only the required output tail (chunk + crossfade + SOLA, expanded dynamically when positive `formant_shift` resampling requires additional frames).
   - Pair with a rolling F0 history buffer so `RMVPE` continues running on a short trailing window while supplying real cached pitch history to `TextEncoder` instead of zero-padding.
   - Evaluate both `.pth` export support (dynamic trim-length parameter or equivalent) and automatic graph-boundary `Slice` patching inside the proposed Tier-2 derived per-device ONNX cache ([Per-Device ONNX Optimization & Cache Architecture](./per-device-onnx-optimization-and-cache-architecture.md)) so pre-exported `.onnx` models (including sample models and Applio `.onnx`) can benefit without requiring `.pth`.
   - Validate chunk-boundary audio quality, pitch shift, and positive formant shift alongside latency before retiring legacy pre-encoder `npy_offset` (`// 360`) trimming.
3. **Boost Mode (fused / GPU-resident pipeline) and hybrid comparison**:
   - Build on the finalized progressive-trimming graph structure and Tier-2 derived per-device ONNX cache (keyed by model hash, physical device identity, and static runtime shapes) to evaluate fusing `ContentVec` / `RMVPE` / F0 post-processing / `RVC` or chaining device-resident `OrtValue` transfers via `IOBinding`.
   - Scope the initial Boost Mode as a pre-session toggle (disabled while running) aimed at low-latency production use, while keeping live `index_ratio` and `formant_shift` tuning in standard mode:
     - **Index disabled initially**: While Boost Mode is enabled, disable `index_ratio` in the UI (preserving the stored model setting) and force an effective ratio of `0` without FAISS retrieval; defer index-enabled split graphs or ONNX top-1 retrieval as conditional follow-up work after verifying single-graph gains.
     - **Fixed `formant_shift` at session start**: Lock `formant_shift` when starting Boost Mode so `formant_shift = 0` omits feature/waveform warping and extra `HiFi-GAN` frames, and nonzero values allocate only the exact frames required; keep scalar `pitch_shift` live-adjustable where tensor shapes are unaffected.
   - Compare serial execution, Boost Mode (fused / device-chained), and concurrent hybrid CPU-GPU pipelining (overlapping preparation for chunk N+1 with vocoder synthesis for chunk N) under identical audio, model, index, and chunk settings on integrated and discrete hardware. Record audio quality, p50/p99 latency (accounting for GPU power-state / DVFS behavior under paced real-time intervals), queue delay, throughput, provider placement, memory, startup/warm-up time, and power where practical.

Supporting platform and runtime investigations (pursued as measurements justify them):

- Investigate NPU front-end offload, lightweight vocoders, and remaining `CUDA` / `TRT-RTX` evaluation items (broader model variants, low-VRAM Ampere behavior, and cold-cache warmup progress feedback). See [Hybrid CPU-GPU pipelining](./hybrid-cpu-gpu-pipeline-architecture.md), [Stable runtime shapes](./server-first-architecture-and-static-pipeline-roadmap.md#phase-2-stable-runtime-shapes--gpu-io-binding), and [TensorRT-RTX & CUDA Graph Evaluation](./tensorrt-rtx-and-cuda-graph-evaluation.md#7-remaining-follow-up-questions).
- Keep canonical `.onnx` models in `model_dir/` and `modules/` device-agnostic FP32 while materializing EP-specific transforms (graph-boundary slicing, static-shape folding, or selective FP16) only in the disposable Tier-2 derived ONNX cache.
- On Windows Standard editions, monitor upstream `onnxruntime-ep-webgpu` (moving past preview D3D12 Agility SDK / Developer Mode requirements) and optional Windows ML `ExecutionProviderCatalog` discovery as future paths to unify the Windows base runtime on current `onnxruntime` once `onnxruntime-directml` (`1.24.4`, in sustained engineering) constrains plugin EP upgrades.

## 5. Expand Applio ONNX and embedder compatibility

- Support direct import and inference of Applio-exported `.onnx` models without requiring `.pth` re-export.
- Evaluate and integrate additional Applio-ecosystem embedders (such as Spin-v2) within Forge's pure-ONNX runtime and packaging budget, leveraging the preserved raw embedder metadata written during checkpoint export. See [RVC Embedder Compatibility & Selection](./rvc-embedder-compatibility-and-selection.md).

## Conditional work

- **FAISS SQ8** — Compare in-memory SQ8 with IVFFlat on representative indexes and query sizes. Preserve the source file and original float32 vectors. Compare search latency, memory, startup cost, ID agreement, and audio quality with the same search settings where supported.
- **Runtime component exchange** — Evaluate in-flight swaps where interruption matters, after defining state compatibility and restart behavior.
- **Buffer and control abstractions** — Consider rings, separate postprocessing, or reactive control only when measurements or concrete coordination needs justify them.
- **Package size** — Evaluate reductions against a measured self-contained archive for the same platform and edition. See [Packaging headroom](./sub-2gb-portable-distribution-and-packaging.md#4-future-headroom-and-roadmap).
