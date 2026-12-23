---
type: decision
title: "Boost Mode Architecture & Per-EP Dispatch Rationale"
description: "Design rationale and benchmark measurements for Boost Mode (boost_mode: bool = False), covering GPU-resident OrtValue chaining on TensorRT-RTX, monolithic static-shape graph fusion on CUDA (with CUDA Graph replay), DirectML, CPU, OpenVINO GPU, CoreML, and WebGPU, Tier-2 LRU caching, and UI/API constraints."
tags: [boost-mode, onnxruntime, directml, tensorrt-rtx, cuda, cpu, graph-fusion, cache]
timestamp: 2026-12-22T00:00:00Z
---

# Boost Mode Architecture & Per-EP Dispatch Rationale

## 1. Motivation

In Standard Mode (`boost_mode=False`), `RVCPipeline` executes three separate ONNX Runtime sessions per chunk (`Embedder`, `PitchEstimator`, and `RVC`) connected by NumPy host buffers and per-stage synchronization. That layout keeps live `index_ratio` and `formant_shift` adjustments flexible, but adds cross-session scheduling overhead, intermediate host transfers, and multi-session CPU thread-pool contention.

A single optimization strategy does not fit every ONNX Runtime Execution Provider (EP):

- On `DirectML` and `CPU`, fusing the stages into one static-shape graph eliminates inter-session dispatch and intermediate host copies (and removes multi-session spin contention on CPU).
- On `CUDAExecutionProvider`, fusing the stages with baked `p_len` and `STFT -> Conv1D` DFT rewriting places every node on GPU so `enable_cuda_graph=1` can capture and replay the entire pipeline in one graph launch (`gpu_graph_id` ping-pong for F0 models).
- On `NvTensorRTRTXExecutionProvider`, compiling a monolithic fused graph produces a large derived artifact (`~850 MB` for F0 models) with longer cold/warm session load times and prevents sharing compiled `ContentVec` / `RMVPE` engines across RVC model switches.

Boost Mode (`backend/vcclient/device/rvc_boost.py`) therefore dispatches per EP while preserving device-agnostic canonical FP32 `.onnx` models.

---

## 2. Empirical Measurements

All measurements below ran on **Windows 11, AMD Ryzen 9 7950X (`16C/32T`), NVIDIA GeForce RTX 4090**, using `misc/context-study/audio/jvs003.wav`, `chunk_sec = 0.08`, `extra_frame_sec = 0.40`, `crossfade_sec = 0.03`, `index_ratio = 0.0`, and `formant_shift = 0.0`. Values are **`p50 / p95 ms`** per chunk (`unpaced` / `80 ms paced`).

- CUDA-family and CPU runs used `onnxruntime-gpu 1.32.0`.
- DirectML runs used `onnxruntime-directml 1.24.4`.

### Prototype Architecture Comparison

| EP | Model Type | Standard 3-Session | GPU-Chained (`OrtValue`) | Monolithic Fused | CPU-GPU Hybrid |
| --- | --- | --- | --- | --- | --- |
| **DirectML** | F0 | `20.52 / 21.82` (u)<br>`23.70 / 41.23` (p) | `10.14 / 11.74` (u)<br>`12.77 / 13.67` (p) | **`6.91 / 7.38` (u)**<br>**`8.67 / 9.37` (p)** | — |
| **DirectML** | noF0 | `13.38 / 24.86` (u)<br>`16.53 / 28.19` (p) | `7.91 / 8.71` (u)<br>`9.89 / 10.38` (p) | **`4.81 / 5.29` (u)**<br>**`6.07 / 18.34` (p)** | — |
| **CPU** (`intra=16`) | F0 | `79.64 / 86.32` (u, `s0`)<br>`78.48 / 81.49` (p, `s0`) | — | `75.96 / 77.99` (u, `s0`)<br>**`64.19 / 65.59` (u, `s1`)**<br>**`64.69 / 66.41` (p, `s1`)** | — |
| **CPU** (`intra=16`) | noF0 | `59.45 / 64.80` (u, `s0`)<br>`61.27 / 64.39` (p, `s0`) | — | **`51.34 / 52.23` (u, `s1`)**<br>**`51.80 / 54.25` (p, `s1`)** | — |
| **TensorRT-RTX** | F0 | `12.98 / 14.31` (u)<br>`15.06 / 23.17` (p) | **`10.79 / 12.67` (u)**<br>**`12.45 / 13.71` (p)** | `12.79 / 14.06` (u)<br>`14.36 / 30.41` (p) | `17.02 / 19.46` (u)<br>`17.26 / 17.96` (p) |
| **TensorRT-RTX** | noF0 | `5.85 / 16.22` (u)<br>`6.72 / 8.33` (p) | **`4.25 / 11.30` (u)**<br>**`5.09 / 5.53` (p)** | `3.87 / 14.59` (u)<br>`4.96 / 5.46` (p) | — |
| **CUDA** | F0 | `30.67 / 36.59` (u)<br>`30.53 / 32.92` (p) | **`23.12 / 55.45` (u)**<br>`52.25 / 57.92` (p) | `28.63 / 46.54` (u)<br>`29.14 / 44.48` (p) | — |
| **CUDA** | noF0 | `19.00 / 31.72` (u)<br>`18.79 / 23.19` (p) | **`12.96 / 29.98` (u)**<br>`18.29 / 23.62` (p) | `16.06 / 21.41` (u)<br>`18.13 / 21.48` (p) | — |

Key observations from the prototype matrix:

- **DirectML monolithic fusion**: ORT profiling showed 10–12 `DmlExecutionProvider` fused nodes with only RVC's three `Random*Like` ops on CPU (no CPU fallback in rolling F0 update or Mel quantization).
- **Why un-graphed `CUDAExecutionProvider` did not match `DirectML`'s monolithic-fusion gain**: The fused graph contains `1,031` (noF0) to `1,378` (F0+RMVPE) ONNX nodes. `DmlExecutionProvider` compiles them into `10–12` `DmlFusedNode` D3D12 command lists, whereas un-graphed `CUDAExecutionProvider` dispatches hundreds of individual CUDA kernels from the host per chunk, so fusing alone saved only Python session-boundary crossings. Baking `p_len` and rewriting `STFT` to `Conv1D` DFT removes the remaining CPU/Memcpy nodes and unlocks whole-pipeline `enable_cuda_graph=1` capture (see §3 below).
- **CPU spinning**: On a single fused CPU session, switching `session.intra_op.allow_spinning` from `"0"` (`s0`) to `"1"` (`s1`) reduced F0 `p50` from `75.96` to `64.19 ms` because idle-pool spin contention between sequential sessions no longer exists.
- **TensorRT-RTX compilation cost**: Monolithic F0 fusion produced an `850 MB` file (`16.76 s` cold compile, `14.76 s` warm load), whereas GPU-chaining only RVC compiled in `6.36 s` (`~110 MB` file) and reused shared `ContentVec` / `RMVPE` CUDA-Graph engines.
- **Intra-chunk CPU-GPU Hybrid**: Running CPU RMVPE in parallel with TensorRT-RTX `ContentVec` was slower (`17.02` vs `10.79 ms` unpaced) because CPU RMVPE (`~13–14 ms`) exceeded GPU `ContentVec + RMVPE` (`~8.5 ms`).
- **CUDA paced spikes**: Between 80 ms sleeps, idle GPU P-state drops increased paced latencies on both Standard and Boost runs relative to unpaced throughput.

### Production `RVCPipeline` End-to-End Verification

Measured through unmodified `RVCPipeline(..., boost_mode=False|True)` (`10` warmups + `60` measured chunks) on `amitaro_v2_40k_e100_float.onnx` (F0, 1D output) and `model_423d7a4a981a.onnx` (`V2-AISO-SARASARA`, noF0, 3D output):

| EP | Model | Boost Runner | Standard `p50 / p95` (u / p) | Boost `p50 / p95` (u / p) | RMS (Std / Boost) |
| --- | --- | --- | --- | --- | --- |
| **DirectML** | F0 (`amitaro`, 1D) | `fused` | `19.92 / 21.19` (u)<br>`23.65 / 40.80` (p) | `7.07 / 7.85` (u)<br>`8.94 / 25.84` (p) | `0.02037 / 0.02039` |
| **DirectML** | noF0 (`V2-AISO-SARASARA`, 3D) | `fused` | `14.19 / 15.48` (u)<br>`16.75 / 26.39` (p) | `5.00 / 5.50` (u)<br>`6.80 / 17.99` (p) | `0.02842 / 0.02803` |
| **CPU** | F0 (`amitaro`, 1D) | `fused` | `62.61 / 65.79` (u)<br>`62.87 / 70.05` (p) | `59.42 / 64.30` (u)<br>`59.97 / 63.59` (p) | `0.02066 / 0.02032` |
| **CPU** | noF0 (`V2-AISO-SARASARA`, 3D) | `fused` | `47.59 / 51.42` (u)<br>`47.25 / 51.20` (p) | `46.79 / 51.76` (u)<br>`47.27 / 52.13` (p) | `0.02805 / 0.02864` |
| **TensorRT-RTX** | F0 (`amitaro`, 1D) | `gpu_chain` | `14.41 / 15.26` (u)<br>`16.35 / 32.69` (p) | `13.07 / 14.66` (u)<br>`14.78 / 17.10` (p) | `0.02079 / 0.02114` |
| **TensorRT-RTX** | noF0 (`V2-AISO-SARASARA`, 3D) | `gpu_chain` | `5.82 / 7.51` (u)<br>`8.45 / 20.18` (p) | `5.86 / 6.44` (u)<br>`6.99 / 17.52` (p) | `0.02915 / 0.02915` |
| **CUDA** | F0 (`amitaro`, 1D) | `gpu_chain` | `25.65 / 28.64` (u)<br>`29.33 / 64.52` (p) | `23.81 / 30.72` (u)<br>`31.67 / 57.09` (p) | `0.02062 / 0.02056` |
| **CUDA** | noF0 (`V2-AISO-SARASARA`, 3D) | `gpu_chain` | `13.80 / 33.50` (u)<br>`31.42 / 36.32` (p) | `13.44 / 20.07` (u)<br>`15.32 / 24.72` (p) | `0.02825 / 0.02858` |

### CUDA Execution Provider (`cuda`) Whole-Pipeline CUDA Graph Measurements (RTX 4090 `P0`)

Measured with `onnxruntime-gpu 1.32.0` and CUDA 13 runtime DLLs on RTX 4090 locked in `P0` (`2520 MHz` core / `10,501 MHz` VRAM), `chunk_sec = 0.08`, `extra_frame_sec = 0.40`, `jvs003.wav`, `p50 / p95 ms` (H2D + CUDA Graph replay + D2H):

| Model | Prior un-graphed `gpu_chain` | Fused + CUDA Graph (`enable_cuda_graph=1`) | Notes |
| --- | --- | --- | --- |
| **noF0** (`V2-AISO-SARASARA`) | `13.44 / 20.07` (u) | **`5.457 / 6.074`** (u) | `1,075` nodes already on CUDA; baked `p_len` removed 2 `Memcpy` nodes |
| **F0 + FCPE** (`amitaro`) | — | **`6.927 / 7.407`** (u) | `1,280/1,281` nodes on CUDA; 1 `STFT` rewritten to `Conv1D` DFT (`/model/If` constant-folded) |
| **F0 + RMVPE** (`amitaro`, FP32) | `23.81 / 30.72` (u)<br>`31.67 / 57.09` (p) | **`9.475 / 10.240`** (u)<br>**`10.058 / 10.409`** (p) | `1,524/1,525` nodes on CUDA; 1 `STFT` rewritten to `Conv1D` DFT; FP16 ResU-Net variant gave `9.118 / 9.553 ms`, so FP32 is kept |

- **Zero-alloc D2H**: Calling `cudaMemcpy(..., cudaMemcpyDeviceToHost)` via `cudart` (`get_cudart_memcpy_d2h()`) kept steady-state `tracemalloc` peak at `459 B` (vs `22,739 B` with `OrtValue.numpy()`).
- **`STFT -> Conv1D` parity**: Single-window `jvs003.wav` F0 diff vs CPU `STFT` was `0.0 Hz` for both `RMVPE` and sanitized `FCPE` (resolving `Cast`-of-constant Hann windows in addition to initializers and `Constant` nodes).
- **Random ops under CUDA Graph replay**: Captured graphs replay a fixed `Philox` random offset per `gpu_graph_id`, matching the existing behavior of `TensorRT-RTX` CUDA Graph replay.

### Selective FP16 Measurements for `TensorRT-RTX` and `CUDA` Boost Mode (RTX 4090 `P0`)

With `backend/vcclient/device/fp16_patch.py` (`BOOST_RECIPE_VERSION = "v5"`), canonical `.onnx` assets remain FP32 while derived caches convert:

- **Embedders (`ContentVec`, `rinna_hubert_base`)**: Transformer layers to `FLOAT16`, keeping `feature_extractor` and `InstanceNormalization` in `FLOAT32`. Cached under `TensorrtRtxCacheDir` (`embedder_fp16_<hash>.onnx`, max `2` entries) for `tensorrt_rtx`, and applied inside fused `cuda` Boost graphs.
- **`RMVPE`**: ResU-Net subgraph to `FLOAT16` (reusing `_convert_rmvpe_resunet_to_fp16`), keeping `STFT` / Mel extraction, integer `Shape`/`Pad` math, and `BiGRU`/decode in `FLOAT32`/`INT64`. `FCPE` remains `FLOAT32`.
- **`RVC`**: Eligible `Conv`/`ConvTranspose`/`MatMul`/activation ops to `FLOAT16` **after** `patch_rvc_model_for_progressive_trim` (so original FP32 weight names remain intact during trimming), keeping norms, `Softmax`, `Exp`, `m_source` (`CumSum`/`Sin`/`Resize`), RNG ops, and graph I/O in `FLOAT32`.

Measured through production `RVCPipeline(..., boost_mode=True)` on RTX 4090 (`P0`, `onnxruntime-gpu 1.32.0`, `chunk_sec = 0.08`, `extra_frame_sec = 0.40`, `crossfade_sec = 0.03`, `jvs003.wav`, `p50 / p95 ms`):

| EP & Runner | Model | FP32 (`u` / `p`) | Selective FP16 (`u` / `p`) | Init Time (FP16) | Cache Size (FP32 -> FP16) | `tracemalloc` Peak |
| --- | --- | --- | --- | ---: | --- | ---: |
| **`TensorRT-RTX`** (`gpu_chain`) | **F0 + RMVPE** (`amitaro`) | `8.63 / 9.11` (u)<br>`10.16 / 10.93` (p) | **`6.49 / 7.93`** (u)<br>**`8.48 / 8.86`** (p) | `17.96 s` (cold) | `110.4 -> 55.3 MB` (`rvc2x`) | `2,847 B` |
| **`TensorRT-RTX`** (`gpu_chain`) | **F0 + FCPE** (`amitaro`) | `6.35 / 7.06` (u)<br>`7.28 / 7.78` (p) | **`4.16 / 4.52`** (u)<br>**`5.36 / 5.81`** (p) | `14.48 s` (cold) | `110.4 -> 55.3 MB` (`rvc2x`) | `2,740 B` |
| **`TensorRT-RTX`** (`gpu_chain`) | **noF0** (`SARASARA`) | `5.04 / 5.58` (u)<br>`6.16 / 6.55` (p) | **`3.24 / 3.54`** (u)<br>**`4.38 / 4.91`** (p) | `12.36 s` (cold) | `110.1 -> 55.2 MB` (`rvc2x`) | `2,346 B` |
| **`CUDA`** (`fused` + CG) | **F0 + RMVPE** (`amitaro`) | `9.32 / 10.03` (u)<br>`9.72 / 10.49` (p) | **`7.37 / 8.10`** (u)<br>**`7.64 / 8.28`** (p) | `6.31 s` | `854.2 -> 440.4 MB` | `1,884 B` |
| **`CUDA`** (`fused` + CG) | **F0 + FCPE** (`amitaro`) | `6.99 / 7.57` (u)<br>`7.28 / 7.86` (p) | **`5.39 / 5.73`** (u)<br>**`5.75 / 6.21`** (p) | `4.10 s` | `535.9 -> 300.5 MB` | `1,884 B` |
| **`CUDA`** (`fused` + CG) | **noF0** (`SARASARA`) | `5.73 / 6.28` (u)<br>`5.85 / 6.22` (p) | **`4.20 / 4.53`** (u)<br>**`4.36 / 4.70`** (p) | `4.01 s` | `487.8 -> 252.6 MB` | `1,884 B` |

- **Output stability**: All 6 runs returned finite waveforms with matching RMS (`TensorRT-RTX` FP32 vs FP16: `0.02333 vs 0.02337` on `F0+RMVPE`, `0.02349 vs 0.02353` on `F0+FCPE`, `0.03135 vs 0.03134` on `noF0`; `CUDA` FP32 vs FP16: `0.02266 vs 0.02215`, `0.02256 vs 0.02226`, `0.02927 vs 0.03051`).
- **Remaining `TensorRT-RTX` session overhead (resolved via pre-bound GPU `OrtValue` `IOBinding`)**: Replacing host `IOBinding` (`clear_binding_inputs()` / `bind_cpu_input()`) with pre-bound `"cuda"` `OrtValue` inputs/outputs and `cudart` `cudaMemcpyDeviceToHost` inside `OrtSingleOutputRunner` and `BoostGpuChainRunner` eliminated ~`1.5–3.1 ms` of cross-session/host-IO overhead on RTX 4090 `P0`.

### `TensorRT-RTX` Pre-Bound GPU `OrtValue` `IOBinding` & Monolithic Fusion Comparison (RTX 4090 `P0`)

Comparison of the two optimization candidates on top of selective FP16 (`chunk_sec = 0.08`, `extra_frame_sec = 0.40`, `jvs003.wav`, `p50 / p95 ms`):

| Candidate | `F0+RMVPE` (`u` / `p`) | `F0+FCPE` (`u` / `p`) | `noF0` (`u` / `p`) | Notes |
| --- | --- | --- | --- | --- |
| **1A: Pre-bound GPU `OrtValue` + `cudart` D2H** (3 shared sessions, **adopted**) | **`5.08 / 5.45`** (u)<br>**`5.34 / 5.73`** (p) | **`3.32 / 3.61`** (u)<br>**`3.65 / 4.01`** (p) | `2.52 / 2.75` (u)<br>`2.80 / 3.00` (p) | Prototype loop; reuses shared `Embedder` & `PitchEstimator` (`55 MB` `rvc2x`) |
| **1B: Monolithic FP16 fused on `TensorRT-RTX`** (fixed GPU ptr + `192 B` D2D) | **`4.40 / 4.80`** (u)<br>**`4.95 / 5.26`** (p) | **`2.92 / 3.17`** (u)<br>**`3.13 / 3.32`** (p) | **`2.33 / 2.49`** (u)<br>**`2.64 / 2.90`** (p) | `436.2 MB` (`F0+RMVPE`), `4.88 s` build + `16.02 s` cold / `6.33 s` warm; single TRT-RTX node |

- **Candidate 1B profiling and GPU pointer stability**:
  - ORT profiling (`enable_profiling=True`) confirmed `0` CPU fallback nodes (`total_nodes=1`, single `NvTensorRTRTXExecutionProvider` node) across `F0+RMVPE` (both stock `STFT` and `Conv1D STFT`), `F0+FCPE`, and `noF0`.
  - Earlier slow `1B` F0 numbers (`6.71 / 8.81 ms` on `F0+RMVPE`, `4.36 / 5.77 ms` on `F0+FCPE`) were caused by swapping `prev_pitchf`/`next_pitchf` GPU pointers per chunk via dual-`IOBinding` ping-pong (`+1.4–3.9 ms`). Keeping GPU buffer addresses fixed and copying `next_pitchf -> prev_pitchf` with a `192 B` `cudaMemcpyDeviceToDevice` removed that penalty.
  - Candidate 1A remains the current production path because it reuses shared `Embedder` and `PitchEstimator` sessions and keeps derived RVC cache size small (`55 MB` `rvc2x` vs `436.2 MB` monolithic `F0+RMVPE` with `4.88 s` ONNX build + `16.02 s` cold / `6.33 s` warm). `misc/benchmark_trt_rtx_boost.py` enables direct 1A vs 1B comparison on lower-tier NVIDIA GPUs (such as RTX 3050).

Final production `RVCPipeline` measurements after wiring pre-bound GPU `OrtValue` `IOBinding` + `cudart` D2H into `OrtSingleOutputRunner` and `BoostGpuChainRunner` (`jvs003.wav`, `chunk_sec = 0.08`, `extra_frame_sec = 0.40`, `crossfade_sec = 0.03`, `p50 / p95 ms`):

| Mode & EP | Model | `unpaced` (`p50 / p95`) | `80 ms paced` (`p50 / p95`) | `rms` / `finite` | `tracemalloc` Peak | `gpu_chain` Stages (`p50`) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| **`TensorRT-RTX` Standard** | `F0+RMVPE` (`amitaro`) | `9.10 / 10.52` | `9.46 / 16.29` | `0.02301` / `True` | `3,024 B` | — |
| **`TensorRT-RTX` Standard** | `F0+FCPE` (`amitaro`) | `5.38 / 5.77` | `5.37 / 5.96` | `0.02312` / `True` | `2,280 B` | — |
| **`TensorRT-RTX` Standard** | `noF0` (`SARASARA`) | `4.44 / 4.87` | `4.68 / 5.01` | `0.03138` / `True` | `2,106 B` | — |
| **`TensorRT-RTX` Boost** (`gpu_chain`) | `F0+RMVPE` (`amitaro`) | **`4.97 / 5.19`** | **`5.39 / 6.09`** | `0.02337` / `True` | `2,145 B` | `emb=0.85, f0=2.39, rvc2x=1.69 ms` |
| **`TensorRT-RTX` Boost** (`gpu_chain`) | `F0+FCPE` (`amitaro`) | **`3.19 / 3.47`** | **`3.87 / 4.41`** | `0.02353` / `True` | `2,232 B` | `emb=0.87, f0=0.65, rvc2x=1.71 ms` |
| **`TensorRT-RTX` Boost** (`gpu_chain`) | `noF0` (`SARASARA`) | **`2.58 / 2.73`** | **`2.92 / 3.27`** | `0.03134` / `True` | `2,010 B` | `emb=0.85, rvc2x=1.60 ms` |
| **`CUDA` Boost** (`fused` + CG) | `F0+RMVPE` (`amitaro`) | `7.45 / 8.11` | `7.85 / 8.41` | `0.02274` / `True` | `1,884 B` | — |
| **`CUDA` Boost** (`fused` + CG) | `F0+FCPE` (`amitaro`) | `5.54 / 5.93` | `5.89 / 6.32` | `0.02199` / `True` | `1,825 B` | — |
| **`CUDA` Boost** (`fused` + CG) | `noF0` (`SARASARA`) | `3.99 / 4.25` | `4.26 / 4.66` | `0.03312` / `True` | `1,777 B` | — |

- **Fallback behavior**: If `"cuda"` `OrtValue` allocation is unavailable (such as when the plugin EP is loaded inside `onnxruntime-directml`), `OrtSingleOutputRunner` falls back to standard double-buffered host `IOBinding`.
- **Unverified scope**: Singing voices, additional speakers beyond `jvs003.wav`, and Turing GPUs (`RTX 20` / `GTX 16`) have not yet been evaluated.

### Unmeasured Hardware Targets

Performance and runtime behavior have **not** been measured on:

- NVIDIA Turing GPUs (`RTX 20` / `GTX 16`) under `CUDAExecutionProvider` Boost CUDA Graph
- Intel OpenVINO GPU or NPU
- Apple CoreML (Metal / ANE)
- AMD Radeon or Intel Arc GPUs under DirectML
- Linux WebGPU

---

## 3. Per-EP Dispatch Architecture

Implemented in `backend/vcclient/device/rvc_boost.py` and wired into `RVCPipeline` (`backend/vcclient/voice_changer/voice_change_manager/vc_pipelines/rvc_pipeline.py`). Both runners pre-allocate host `IOBinding` buffers and stay below the `6,144 B` steady-state peak allocation budget verified by `backend/tests/test_hotpath_zero_alloc.py`.

### `TensorRT-RTX` (`tensorrt_rtx`) -> `BoostGpuChainRunner`

- Selected by `should_use_boost_gpu_chain(device)` (`device.provider == "tensorrt_rtx"`).
- Reuses shared `Embedder` and `PitchEstimator` sessions while keeping `Embedder` 50-fps outputs resident in a pre-allocated `"cuda"` `OrtValue`. Both `BoostGpuChainRunner` and `OrtSingleOutputRunner` (for `NvTensorRTRTXExecutionProvider` sessions when the `"cuda"` allocator is available) pre-bind `"cuda"` `OrtValue` inputs/outputs once and copy outputs to double-buffered host arrays via `cudart` `cudaMemcpyDeviceToHost` (falling back cleanly to host `IOBinding` or `OrtValue.numpy()` when unavailable).
- Builds a compact shape-specialized `rvc2x` graph (`_build_boost_rvc_2x_file`) that embeds `2x` feature upsampling, right-alignment or fixed formant warping (`FormantWarpSpec`), progressive context trimming (`RvcTrimPlan`), constant `sid = 0`, and a 1D `Reshape` output (`audio_out: float32[out_samples]`) so both 1D-output and 3D-output RVC exports share the same binding shape.
- **Runtime `p_len` constraint on TensorRT-RTX**: Folding `p_len` into a constant initializer allows constant-folding of `sequence_mask` inside RVC TextEncoder's 4D relative Multi-Head Attention, which triggers a Myelin rank check (`MyelinCheckException: CHECK_GE(crds.size(), input_dims.size()) LHS: 3, RHS: 4`). `rvc2x` and non-CUDA fused graphs therefore retain `p_len` as a runtime `int64[1]` graph input (`cuda` Boost fused graphs bake `rvc_p_len` to eliminate `Memcpy` nodes and pass CUDA Graph capture cleanly).
- Falls back to Standard Mode if either the `Embedder` or specialized `RVC` session falls off `NvTensorRTRTXExecutionProvider`.
- **`TensorRT-RTX` `RMVPE` optimization (`backend/vcclient/device/tensorrt_rtx_patch.py`)**: Isolated stage profiling of `modules/rmvpe/rmvpe_20231006.onnx` on RTX 4090 (`P0`, `2520 MHz` core / `10,501 MHz` VRAM, `onnxruntime_ep_nv_tensorrt_rtx 0.5.0`, `enable_cuda_graph="1"`, warm `p50`) identified two bottlenecks behind its `6.39 ms` (`4,960` samples) to `8.09 ms` (`10,080` samples) latency:
  1. **ResU-Net FP32 cost**: `STFT+Mel` (`0.130 / 0.185 ms`), static `BiGRU` (`0.301 / 0.521 ms`), and salience decode (`0.082 / 0.083 ms`) all ran faster on `TensorRT-RTX` than on `DirectML`, whereas the 5-stage FP32 `ResU-Net` took `4.908 / 5.121 ms` (vs `1.505 / 1.659 ms` on `DirectML`). Layer profiling showed the 79 fused `Conv`/`ConvTranspose` kernels dropped from `3.467 ms` (`43.9 us` avg) to `1.679 ms` (`21.3 us` avg) when converting only the float ResU-Net region between `/rmvpe/mel_extractor/Log_output_0` and the `GRU` input to `FLOAT16`.
  2. **Dynamic-shape `BiGRU` loop**: Under dynamic `nv_profile_*_shapes` (`min != max`), Myelin left `BiGRU` as an un-unrolled runtime loop (`6.804 ms` in isolation at `T=64`, vs `0.521 ms` static). Setting static `[1, rmvpe_samples]` shapes and omitting dynamic `nv_profile_*_shapes` (`patch_type="rmvpe_static"`) enables loop unrolling.
- Forge therefore caches one shared FP16-ResUNet base graph (`rmvpe_unet_fp16_<hash>.onnx`, `~183.5 MB`) under `TensorrtRtxCacheDir` (`<tempdir>/vcclient/tensorrt_rtx_cache/`, keeping `STFT+Mel`, integer `Shape`/`Pad` math, and `BiGRU`/decode in FP32/INT64) without consuming `BoostOnnxCacheDir` slots:
  - **Standard Mode (`TensorRT-RTX`)**: Keeps the dynamic profile (`1,600..163,680`) for live `chunk_sec` / `extra_frame_sec` resizing (`RMVPE` `p50`: `6.39 / 8.09 ms -> 4.15 / 4.44 ms` in standalone tests; `~5.44 ms` on `10,080` samples during cache-coexistence runs).
  - **Boost Mode (`TensorRT-RTX`, F0 + RMVPE)**: Stamps static `[1, rmvpe_samples]` in memory (`~135 ms`, no extra disk `.onnx` file) using `compute_rmvpe_window_spec()` and omits dynamic `nv_profile_*_shapes` (`RMVPE` `p50`: `2.12–2.28 ms` standalone at `4,960` / `10,080` samples).
  - **Pitch agreement vs CPU FP32**: Across 3 JVS speakers (`jvs001`–`jvs003`, `4,992` frames dynamic / `2,496` frames static `4,960`), voiced/unvoiced agreement was `100.000%` with median pitch difference `0.0183–0.0196 cent` (mean `0.0340–0.0402 cent`, p99 `0.1880–0.1894 cent`).
  - **Tradeoff**: One-time base ONNX build (`~0.9–1.8 s`) and cold TensorRT-RTX engine compile (`~5.0–6.3 s` per distinct profile on first use, including each distinct 32-frame Boost RMVPE window length; subsequent reloads reuse `nv_runtime_cache_path`). Singing voices and additional speakers have not yet been evaluated.

### Other EPs (`cuda`, `directml`, `cpu`, `openvino` GPU, `coreml`, `webgpu`) -> `BoostFusedRunner`

- Builds one static-shape FP32 ONNX graph (`_build_boost_fused_file`) containing:
  1. `Embedder` pruned to its selected output (dropping ContentVec layers 10–12 on 256-ch v1 models using `unit9`, e.g., `874 -> 675` nodes and `378.3 -> 293.2 MB`).
  2. `2x` upsampling + right-alignment or static formant warping (`FormantWarpSpec`).
  3. For F0 models: `RMVPE` (32-mel-frame slice/pad window) or `FCPE` (minimum 3,200-sample pad + NaN/negative sanitization), rolling raw-Hz F0 buffer update (`next_pitchf` -> ping-pong `prev_pitchf`), live `pitch_scale` multiplication, right-alignment or fixed formant warping, and Mel-scale pitch quantization.
  4. Progressively trimmed `RVC` with `sid = 0` and 1D `audio_out: float32[out_samples]`.
- Subgraph-aware `prune_dead_nodes()` and `prefix_graph()` preserve outer references captured inside control-flow `If` subgraphs (such as `fcpe.onnx`). `_normalize_reduce_axes_for_opset18()` promotes legacy `axes` attributes on `Reduce*` ops to `INT64` initializer inputs when merging opset-17 models with opset-18 graphs.
- **DirectML static-shape FCPE `Split -> Slice` rewrite**: On `onnxruntime-directml 1.24.4`, fixing FCPE's input shape lets `ORT_ENABLE_BASIC` constant-fold `/model/If`, which exposes a DirectML graph-compiler bug in the 6 Conformer GLU `Conv -> Split(axis=1) -> Sigmoid -> Mul` blocks and collapses `f0_hz` to `0.0 Hz` on voiced frames (`RMVPE` and `noF0` models contain no such `Split` nodes). `rewrite_fcpe_splits_to_slices()` replaces those `Split` nodes with explicit `Slice` pairs along the same axis during fusion; verified on `minagi_v2_jp_200e_27200s` (`rinna_hubert_base-f.onnx` + `fcpe.onnx`, `extra=0.311 s`), restoring `f0_max_diff = 0.00020 Hz` and `spec_cos = 1.00000` vs. CPU at `5.92 ms` `p50` (`10` `DmlExecutionProvider` nodes + `3` RVC `Random*Like` CPU nodes).
- **CUDA Graph capture & replay (`cuda`)**: For `device.provider == "cuda"`, `_build_boost_fused_file(..., apply_cuda_graph_patch=True)` bakes `rvc_p_len` as an `INT64[1]` initializer (removing `Memcpy` nodes) and calls `rewrite_stft_nodes_to_conv1d()` to replace onesided `STFT` nodes (resolving initializers, `Constant`, and `Cast`-of-constant windows such as RMVPE's Hann window) with constant float32 DFT `Conv` subgraphs computed in `float64`. `DeviceConfig.create_session()` enables `enable_cuda_graph=1` only when `patch_type == "rvc_boost_fused"`, keeping Standard Mode unchanged. `BoostFusedRunner` pre-allocates `"cuda"` `OrtValue` buffers and pre-binds `RunOptions` with `gpu_graph_id = "0" | "1"` (dual ping-pong graphs for F0 rolling `prev_pitchf -> next_pitchf`, single `"0"` graph for `noF0`), copying outputs to host buffers via `cudart` `cudaMemcpyDeviceToHost` (falling back to `OrtValue.numpy()` into pre-allocated buffers if `cudart` cannot be loaded). Captured graphs replay a fixed `Philox` random offset per graph ID for stochastic `Random*Like` nodes. If `CUDAExecutionProvider` is absent from the created session, `try_build_boost_fused_runner()` logs a warning and falls back to Standard Mode.
- **No duplicate sessions**: `RVCPipeline` skips creating standalone `embedder`, `pitch_estimator`, and `rvc` sessions when `BoostFusedRunner` succeeds.
- **Single-session CPU spinning**: `DeviceConfig._configure_session_options()` passes `allow_spinning=(patch_type == "rvc_boost_fused")` to `configure_cpu_session_options()`. Standard multi-session CPU execution keeps `allow_spinning="0"`.
- **OpenVINO handling**: OpenVINO GPU pre-applies 4D `Resize` + `Clip` patches during fusion (`patch_rvc_model_for_openvino`, `patch_rmvpe_model_for_openvino`). OpenVINO NPU skips monolithic fusion because the RVC vocoder falls back to CPU.
- **CoreML handling**: `coreml.py` passes pre-specialized `"rvc_boost_fused"` and `"rvc_boost_2x"` files directly to `MLProgram` (`<= 16,384` output samples) without re-serializing bytes.
- **Non-standard RVC fallback**: `is_standard_boostable_rvc_graph()` skips specialization for graphs with unexpected inputs or boundaries (such as Applio's `"rate"` input) and logs a fallback to Standard Mode.

---

## 4. Tier-2 Derived ONNX Cache

Cached derived graphs live under `<tempdir>/vcclient/boost_onnx_cache/` (`BoostOnnxCacheDir`):

- Content-addressed SHA-256 keys (24 hex chars) include `kind`, `BOOST_RECIPE_VERSION` (`"v5"`), `ort.__version__`, provider/device type, source model fingerprints (size + mtime + content sample/hash), `embedder_out`, `emb_channels`, `convert_size`, `hop_frames`, `extra_frame_sec`, `trim_plan` (`enc_frames`, `flow_frames`, `dec_frames`), rounded `formant_shift`, `ov_patch`, `cuda_cg`, and `fp16` (`rvc2x` includes `fp16` for `tensorrt_rtx`).
- Writes go to a temporary `.tmp` file, pass `onnx.checker.check_model(str(tmp_path))`, and commit via `os.replace()`.
- Strict LRU eviction keeps at most `BOOST_CACHE_MAX_ENTRIES = 2` derived `.onnx` files to bound temporary disk usage.
- Static `[out_samples]` dimensions on `audio_out` allow cache hits to read `out_samples` directly from session metadata without re-probing.
- TensorRT-RTX's shared FP16-ResUNet RMVPE base graph (`rmvpe_unet_fp16_<hash>.onnx`, `~183.5 MB`, keeping only the current hash) and selective-FP16 embedder graphs (`embedder_fp16_<hash>.onnx`, `~197.8 MB` each, LRU max `2` entries) live under `TensorrtRtxCacheDir` (`<tempdir>/vcclient/tensorrt_rtx_cache/`) rather than `BoostOnnxCacheDir`, so they do not evict Boost RVC/fused entries.

---

## 5. UI & Session API Contract

- **`boost_mode: bool = False`**: Added to `UserSettings` (`/api/settings`), `VoiceChangerConfiguration`, and `SessionSnapshot` (`/api/session`, listed in `LOCKED_SESSION_FIELDS`). Staged in `Controls.svelte` while stopped and disabled while running.
- **`Index Rate`**: Disabled in `VoiceControls.svelte` whenever `boost_mode` is ON (stopped or running). The model's saved `index_ratio` in `params.json` is preserved; `RVCPipeline` skips loading `index_file` (`index_data = None`) and forces effective `index_ratio = 0.0`.
- **`Formant Shift`**: Editable while stopped so Boost Mode builds exact static `FormantWarpSpec` and `dec_frames` (omitting the `+3` semitone live reserve when `formant_shift == 0.0`), and locked while starting/running (`SessionState.locked_fields` includes `"formant_shift"`; `PUT /api/session` returns `409 session_rebuild_required` with `conflicting_fields: ["formant_shift"]`).
- **Live pitch controls**: `pitch_shift` and `input_pitch_shift` remain live-adjustable during conversion.
- **Device auto-selection**: `device_selector.py` continues probing Standard Mode (`boost_mode=False`) as a conservative baseline.
