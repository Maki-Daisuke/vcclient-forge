---
type: decision
title: "Boost Mode Architecture & Per-EP Dispatch Rationale"
description: "Design rationale and benchmark measurements for unified monolithic Boost Mode (`BoostFusedRunner`), covering in-graph `INT8` (SQ8) index retrieval, `TensorRT-RTX` vs `CUDA` role positioning and tradeoffs, GPU/VRAM clock behavior, RTX 3050 Laptop comparison, Tier-2 LRU caching, and UI/API constraints."
tags: [boost-mode, onnxruntime, directml, tensorrt-rtx, cuda, cpu, graph-fusion, cache, index, sq8]
timestamp: 2026-12-25T00:00:00Z
---

# Boost Mode Architecture & Per-EP Dispatch Rationale

## 1. Motivation

In Standard Mode (`boost_mode=False`), `RVCPipeline` executes three separate ONNX Runtime sessions per chunk (`Embedder`, `PitchEstimator`, and `RVC`) connected by host NumPy buffers and per-stage synchronization. That layout keeps live `index_ratio` and `formant_shift` adjustments flexible, but adds cross-session scheduling overhead, intermediate host transfers, and multi-session CPU thread-pool contention.

In Boost Mode (`boost_mode=True`, `backend/vcclient/device/rvc_boost.py`), all supported Execution Providers (EPs) are unified onto **one monolithic static-shape fused session (`BoostFusedRunner`)**:

- `Embedder`, pitch estimation (`RMVPE` / `FCPE` / `AstraF0`), rolling raw-Hz F0 history update, optional fixed formant warping, Mel pitch quantization, and progressively trimmed `RVC` are compiled into a single static-shape graph (`_build_boost_fused_file`).
- On `DirectML` and `CPU`, monolithic fusion removes inter-session dispatch and intermediate host copies (and eliminates multi-session spin contention on CPU).
- On `CUDAExecutionProvider`, baking `rvc_p_len` and rewriting onesided `STFT` nodes to constant `Conv1D` DFT subgraphs enables whole-pipeline `enable_cuda_graph=1` capture (`gpu_graph_id` ping-pong for F0 models).
- On `NvTensorRTRTXExecutionProvider`, the fused selective-FP16 graph compiles into a single `NvTensorRTRTXExecutionProvider` node (`0` CPU fallback nodes). An earlier 3-session GPU-chaining design (`BoostGpuChainRunner`, "1A") was removed after comparing both candidates on RTX 4090 and RTX 3050 Laptop GPU, unifying Boost Mode onto `BoostFusedRunner` and removing roughly 500 lines of separate Boost pipeline code.

Canonical `.onnx` model assets remain device-agnostic FP32 files; specialized and selective-FP16 graphs are generated into temporary derived caches.

---

## 2. Empirical Measurements

Unless otherwise noted, RTX 4090 measurements ran on **Windows 11, AMD Ryzen 9 7950X (`16C/32T`), NVIDIA GeForce RTX 4090 (`24564 MiB`, `sm89`)**, using `misc/context-study/audio/jvs003.wav`, `chunk_sec = 0.08`, `extra_frame_sec = 0.40`, `crossfade_sec = 0.03`, `index_ratio = 0.0`, and `formant_shift = 0.0`. Values are **`p50 / p95 ms`** per chunk (`unpaced` / `80 ms paced`).

- CUDA-family and CPU runs used `onnxruntime-gpu 1.32.0`.
- DirectML runs used `onnxruntime-directml 1.24.4`.

### Prototype Architecture Comparison (Initial Exploratory Matrix)

| EP | Model Type | Standard 3-Session | GPU-Chained (`OrtValue`) | Monolithic Fused | CPU-GPU Hybrid |
| --- | --- | --- | --- | --- | --- |
| **DirectML** | F0 | `20.52 / 21.82` (u)<br>`23.70 / 41.23` (p) | `10.14 / 11.74` (u)<br>`12.77 / 13.67` (p) | **`6.91 / 7.38` (u)**<br>**`8.67 / 9.37` (p)** | — |
| **DirectML** | noF0 | `13.38 / 24.86` (u)<br>`16.53 / 28.19` (p) | `7.91 / 8.71` (u)<br>`9.89 / 10.38` (p) | **`4.81 / 5.29` (u)**<br>**`6.07 / 18.34` (p)** | — |
| **CPU** (`intra=16`) | F0 | `79.64 / 86.32` (u, `s0`)<br>`78.48 / 81.49` (p, `s0`) | — | `75.96 / 77.99` (u, `s0`)<br>**`64.19 / 65.59` (u, `s1`)**<br>**`64.69 / 66.41` (p, `s1`)** | — |
| **CPU** (`intra=16`) | noF0 | `59.45 / 64.80` (u, `s0`)<br>`61.27 / 64.39` (p, `s0`) | — | **`51.34 / 52.23` (u, `s1`)**<br>**`51.80 / 54.25` (p, `s1`)** | — |
| **CUDA** | F0 | `30.67 / 36.59` (u)<br>`30.53 / 32.92` (p) | `23.12 / 55.45` (u)<br>`52.25 / 57.92` (p) | `28.63 / 46.54` (u)<br>`29.14 / 44.48` (p) | — |
| **CUDA** | noF0 | `19.00 / 31.72` (u)<br>`18.79 / 23.19` (p) | `12.96 / 29.98` (u)<br>`18.29 / 23.62` (p) | `16.06 / 21.41` (u)<br>`18.13 / 21.48` (p) | — |

Key observations:

- **DirectML monolithic fusion**: ORT profiling showed 10–12 `DmlExecutionProvider` fused nodes with only RVC's three `Random*Like` ops on CPU (no CPU fallback in rolling F0 update or Mel quantization).
- **Why un-graphed `CUDAExecutionProvider` needed CUDA Graph capture**: The fused graph contains `1,031` (noF0) to `1,378` (F0+RMVPE) ONNX nodes. Without `enable_cuda_graph=1`, `CUDAExecutionProvider` dispatches hundreds of individual CUDA kernels from the host per chunk. Baking `rvc_p_len` and rewriting `STFT` to `Conv1D` DFT removes the remaining CPU/Memcpy nodes and unlocks whole-pipeline CUDA Graph capture.
- **CPU spinning**: On a single fused CPU session, switching `session.intra_op.allow_spinning` from `"0"` (`s0`) to `"1"` (`s1`) reduced F0 `p50` from `75.96` to `64.19 ms` because idle-pool spin contention between sequential sessions no longer exists.
- **Intra-chunk CPU-GPU Hybrid**: Running CPU RMVPE in parallel with GPU `ContentVec` was slower than GPU execution (`17.02` vs `10.79 ms` unpaced in early `TensorRT-RTX` tests).

### `DirectML` & `CPU` Production `RVCPipeline` Verification

Measured through `RVCPipeline(..., boost_mode=False|True)` (`10` warmups + `60` measured chunks) on `amitaro_v2_40k_e100_float.onnx` (F0, 1D output) and `model_423d7a4a981a.onnx` (`V2-AISO-SARASARA`, noF0, 3D output):

| EP | Model | Standard `p50 / p95` (u / p) | Boost `fused` `p50 / p95` (u / p) | RMS (Std / Boost) |
| --- | --- | --- | --- | --- |
| **DirectML** | F0 (`amitaro`, 1D) | `19.92 / 21.19` (u)<br>`23.65 / 40.80` (p) | `7.07 / 7.85` (u)<br>`8.94 / 25.84` (p) | `0.02037 / 0.02039` |
| **DirectML** | noF0 (`V2-AISO-SARASARA`, 3D) | `14.19 / 15.48` (u)<br>`16.75 / 26.39` (p) | `5.00 / 5.50` (u)<br>`6.80 / 17.99` (p) | `0.02842 / 0.02803` |
| **CPU** | F0 (`amitaro`, 1D) | `62.61 / 65.79` (u)<br>`62.87 / 70.05` (p) | `59.42 / 64.30` (u)<br>`59.97 / 63.59` (p) | `0.02066 / 0.02032` |
| **CPU** | noF0 (`V2-AISO-SARASARA`, 3D) | `47.59 / 51.42` (u)<br>`47.25 / 51.20` (p) | `46.79 / 51.76` (u)<br>`47.27 / 52.13` (p) | `0.02805 / 0.02864` |

### `CUDA` Selective FP16 & CUDA Graph Measurements (RTX 4090 `P0` / `P2`)

With `backend/vcclient/device/fp16_patch.py` (`FP16_PATCH_VERSION = "v2"`, introduced in `BOOST_RECIPE_VERSION = "v10"`, currently `"v22"`), canonical `.onnx` assets remain FP32 while derived Boost caches convert:

- **Embedders (`ContentVec`, `rinna_hubert_base`)**: Transformer layers to `FLOAT16`, keeping `feature_extractor` and `InstanceNormalization` in `FLOAT32`.
- **`RMVPE`**: ResU-Net subgraph to `FLOAT16` (reusing `_convert_rmvpe_resunet_to_fp16`), keeping `STFT` / Mel extraction, integer `Shape`/`Pad` math, and `BiGRU`/decode in `FLOAT32`/`INT64`.
- **`FCPE`**: Across all five GPU EPs (`cuda`, `tensorrt_rtx`, `openvino` GPU, `directml`, and `mlx`), folds PyTorch's exported `/model/If` squeeze guard (`fold_fcpe_squeeze_if`) and converts the Conformer backbone (`/model/input_stack/`, `/model/net/`, `/model/output_proj/`) to `FLOAT16` (`convert_fcpe_to_selective_fp16`), keeping `STFT` / Mel extraction and pitch decode in `FLOAT32`.
- **`AstraF0`**: Converts the `/network/` layers (`160` nodes raw, `162` nodes after 2D `ConvTranspose` promotion) to `FLOAT16` via `convert_astraf0_to_selective_fp16()`, keeping `/mel/` STFT, `/norm/` (`RMSNorm`, preserving FP32 `eps` and avoiding an OpenVINO GPU `2026.5.1` static-shape fusion defect on `Add(FP16) -> Cast(FP32) -> Sqrt -> Div`), and 360-bin pitch decode in `FLOAT32`.
- **`RVC`**: Eligible `Conv`/`ConvTranspose`/`MatMul`/activation ops to `FLOAT16` **after** `patch_rvc_model_for_progressive_trim` (so original FP32 weight names remain intact during trimming), keeping norms, `Softmax`, `Exp`, `m_source` (`CumSum`/`Sin`/`Resize`), speaker-conditioning `1x1` convs (`cond_layer`, `dec/cond` — avoids `+20% to +38%` RMS inflation on OpenVINO GPU), RNG ops, and graph I/O in `FLOAT32`.

Measured through production `RVCPipeline(..., boost_mode=True)` on RTX 4090 (`onnxruntime-gpu 1.32.0`, `P0` locked clocks, `jvs003.wav`, `p50 / p95 ms`; the `F0 + FCPE` row below predates `v10` FCPE Conformer-backbone FP16):

| Model | FP32 Fused + CG (`u` / `p`) | Selective FP16 Fused + CG (`u` / `p`) | Init Time (FP16) | Cache Size (FP32 -> FP16) | `tracemalloc` Peak |
| --- | --- | --- | ---: | --- | ---: |
| **F0 + RMVPE** (`amitaro`) | `9.32 / 10.03` (u)<br>`9.72 / 10.49` (p) | **`7.37 / 8.10`** (u)<br>**`7.64 / 8.28`** (p) | `6.31 s` | `854.2 -> 440.4 MB` | `1,884 B` |
| **F0 + FCPE** (`amitaro`) | `6.99 / 7.57` (u)<br>`7.28 / 7.86` (p) | **`5.39 / 5.73`** (u)<br>**`5.75 / 6.21`** (p) | `4.10 s` | `535.9 -> 300.5 MB` | `1,825 B` |
| **noF0** (`SARASARA`) | `5.73 / 6.28` (u)<br>`5.85 / 6.22` (p) | **`4.20 / 4.53`** (u)<br>**`4.36 / 4.70`** (p) | `4.01 s` | `487.8 -> 252.6 MB` | `1,777 B` |

- **Zero-alloc D2H**: Calling `cudaMemcpy(..., cudaMemcpyDeviceToHost)` via `cudart` (`get_cudart_memcpy_d2h()`) avoids `OrtValue.numpy()` output allocations.
- **`STFT -> Conv1D` parity**: Single-window `jvs003.wav` F0 diff vs CPU `STFT` was `0.0 Hz` for both `RMVPE` and sanitized `FCPE`.
- **`v10` FCPE Conformer-backbone selective FP16 on RTX 4090 (`onnxruntime-gpu 1.32.0`, `amitaro`, `chunk_sec = 0.08`)**:
  - Execution & fallback: `0` CPU fallback nodes on both EPs (`CUDAExecutionProvider`: `1,430` nodes with `enable_cuda_graph=1` and `0` `Memcpy` nodes; `NvTensorRTRTXExecutionProvider`: `1` compiled node with `fixed_gpu_iobinding=True`).
  - 3-speaker F0 parity vs CPU FP32 (`jvs001`–`jvs003.wav`): at `extra = 0.40 s` (`8,480` samples, `4,536` frames), `CUDA` `uv = 100.000%`, pitch diff `p50 / p95 = 0.029 / 0.145 cent` (`max 13.68 cent`) and `TensorRT-RTX` `uv = 99.978%` (`4,535/4,536`), `p50 / p95 = 0.048 / 0.232 cent` (`max 36.24 cent`); at `extra = 1.50 s` (`27,200` samples, `3,933` frames), `CUDA` `uv = 100.000%`, `p50 / p95 = 0.020 / 0.095 cent` (`max 12.34 cent`) and `TensorRT-RTX` `uv = 99.949%` (`3,931/3,933`), `p50 / p95 = 0.049 / 0.235 cent` (`max 17.24 cent`).
  - Clock-warmed unpaced latency (`50` warmups + `100` runs, `jvs003.wav`) and derived cache size: `TensorRT-RTX` `2.71 / 3.26 -> 2.50 / 2.91 ms` at `extra = 0.40 s` (`3.27 / 3.94 -> 3.18 / 3.49 ms` at `extra = 1.50 s`), cache `285.1 -> 264.5 MB` (`-20.6 MB`); `CUDA` `5.24 / 5.81 -> 5.21 / 5.79 ms` at `extra = 0.40 s` (`4.72 / 4.99 -> 4.71 / 5.52 ms` at `extra = 1.50 s`), cache `289.1 -> 268.5 MB` (`-20.6 MB`). Earlier `TensorRT-RTX` `1A`/`1B` and clock-sweep `f0_fcpe` tables below were recorded before `v10` FCPE backbone FP16.

### `TensorRT-RTX` 1A (`gpu_chain`) vs 1B (Monolithic FP16 Fixed-Ptr + D2D) Selection

Before unifying onto 1B, both architectures were benchmarked with `misc/benchmark_trt_rtx_boost.py` (`chunk_sec = 0.08`, `extra_frame_sec = 0.40`, `p50 / p95 ms`):

1. **RTX 4090 (`24564 MiB`, `sm89`, `P0` -> `P2 2640–2760 / 10251 MHz`, `jvs003.wav`)**:

| Scenario | 1A `gpu_chain` (`u` / `p`) | 1B fused fixed+D2D (`u` / `p`) | 1A `rvc2x` MB (cold/warm) | 1B fused MB (build+cold / warm) |
| --- | --- | --- | --- | --- |
| **`f0_rmvpe`** (`amitaro`) | `4.86 / 5.16` (u)<br>`5.26 / 5.79` (p) | **`4.57 / 5.00`** (u)<br>**`5.00 / 5.55`** (p) | `52.8 MB` (`10.9 / 3.1 s`) | `416.0 MB` (`5.9 + 15.9 / 6.5 s`) |
| **`f0_fcpe`** (`amitaro`) | `3.28 / 3.49` (u)<br>`3.74 / 4.15` (p) | **`2.89 / 3.30`** (u)<br>**`3.19 / 3.31`** (p) | `52.8 MB` (`3.8 / 2.4 s`) | `282.6 MB` (`4.3 + 13.4 / 5.9 s`) |
| **`nof0`** (`SARASARA`) | `2.45 / 2.58` (u)<br>`2.77 / 3.09` (p) | **`2.41 / 2.58`** (u)<br>**`2.72 / 2.97`** (p) | `52.6 MB` (`8.0 / 2.2 s`) | `240.9 MB` (`3.2 + 11.8 / 4.3 s`) |

2. **RTX 3050 Laptop GPU (`4096 MiB`, `sm86`, `P0 1500–2100 / 5501 MHz`, synthetic 4 s multi-harmonic audio)**:

| Scenario | 1A `gpu_chain` (`u` / `p`) | 1B fused fixed+D2D (`u` / `p`) | `Δp` (`1B - 1A`) | 1A `rvc2x` MB (cold/warm) | 1B fused MB (build+cold / warm) |
| --- | --- | --- | ---: | --- | --- |
| **`f0_rmvpe`** (`amitaro`) | `10.09 / 10.68` (u)<br>`11.57 / 12.33` (p) | **`9.72 / 10.22`** (u)<br>**`10.58 / 11.13`** (p) | `-1.00 ms` | `52.8 MB` (`11.0 / 2.8 s`) | `416.0 MB` (`7.5 + 18.0 / 7.4 s`) |
| **`f0_fcpe`** (`amitaro`) | `8.34 / 9.00` (u)<br>`9.90 / 11.05` (p) | **`7.88 / 8.14`** (u)<br>**`8.76 / 9.77`** (p) | `-1.14 ms` | `52.8 MB` (`3.5 / 2.9 s`, cached `rvc2x`) | `282.6 MB` (`5.0 + 16.0 / 6.0 s`) |
| **`nof0`** (`model_dfbfe96aef13`) | `6.25 / 6.76` (u)<br>`7.14 / 7.99` (p) | **`6.35 / 6.48`** (u)<br>**`7.04 / 7.93`** (p) | `-0.10 ms` | `52.6 MB` (`9.8 / 2.7 s`) | `240.9 MB` (`4.2 + 11.5 / 5.2 s`) |

3. **Why GPU pointer stability matters on `TensorRT-RTX` 1B**:
   - ORT profiling (`enable_profiling=True`) confirmed `0` CPU fallback nodes (`total_nodes=1`, single `NvTensorRTRTXExecutionProvider` node) across `F0+RMVPE` (both stock `STFT` and `Conv1D STFT`), `F0+FCPE`, and `noF0`.
   - Swapping `prev_pitchf` / `next_pitchf` GPU pointers per chunk via dual-`IOBinding` ping-pong added `+1.4–3.9 ms` (`6.71 / 8.81 ms` on `F0+RMVPE`, `4.36 / 5.77 ms` on `F0+FCPE` on RTX 4090). Binding one fixed GPU `IOBinding` and copying `next_pitchf -> prev_pitchf` with `cudaMemcpyDeviceToDevice` (`192 B` at `48` frames) removed that penalty.

4. **Unified Production `RVCPipeline` Verification (`TensorRT-RTX` Boost Fused, RTX 4090)**:
   - After unifying onto `BoostFusedRunner(..., fixed_gpu_iobinding=True)` (`len(pipe.get_onnx_sessions()) == 1`):
     - `f0_rmvpe` (`amitaro`): `unpaced p50/p95 = 4.85 / 5.04 ms`, `init = 22.34 s` (cold), `finite = True`, `steady-state tracemalloc peak = 3,112 B`.
     - `f0_fcpe` (`amitaro`): `unpaced p50/p95 = 3.00 / 3.08 ms`, `init = 17.31 s` (cold), `finite = True`.
     - `nof0` (`SARASARA`): `unpaced p50 = 2.44 ms`, `init = 14.15 s` (cold), `finite = True`.
     - `misc/benchmark_trt_rtx_boost.py --quick --include-cuda-boost` (`P2 2520–2775 / 10251 MHz`): `f0_rmvpe` `TRT-RTX Boost 4.66 / 5.04 ms` vs `CUDA Boost 7.43 / 7.80 ms` (paced); `nof0` `TRT-RTX Boost 2.67 / 2.80 ms` vs `CUDA Boost 4.40 / 4.70 ms` (paced).

### RTX 4090 GPU & VRAM Clock State Comparison (`TensorRT-RTX` vs `CUDA Boost`)

Measured with NVML per-chunk clock sampling (`jvs003.wav`, `chunk_sec = 0.08`, `extra_frame_sec = 0.40`, `80 ms paced p50 ms`, unlocked run = `150` chunks / `~12.4 s` starting from verified `P8` idle):

| Clock State | Scenario | `TRT-RTX 1A` (`p50`) | `TRT-RTX 1B` (`p50`) | `CUDA Boost` (`p50`) | Notes (`post paced` NVML) |
| --- | --- | ---: | ---: | ---: | --- |
| **`P2` high** (`2640–2760 / 10251 MHz`) | `f0_rmvpe` | `5.26` | **`5.00`** | `7.98` | `CUDA / TRT-RTX 1B = 1.60x` |
| **`P2` high** (`2640–2760 / 10251 MHz`) | `f0_fcpe` | `3.74` | **`3.19`** | `5.88` | `CUDA / TRT-RTX 1B = 1.84x` |
| **`P2` high** (`2640–2760 / 10251 MHz`) | `nof0` | `2.77` | **`2.72`** | `4.36` | `CUDA / TRT-RTX 1B = 1.60x` |
| **`P5` locked low** (`645 / 810 MHz`) | `f0_rmvpe` | `22.19` | **`21.89`** | `33.94` | `4.26–4.38x` slower than `P2` |
| **`P5` locked low** (`645 / 810 MHz`) | `f0_fcpe` | `15.26` | **`14.81`** | `24.61` | `4.08–4.64x` slower than `P2` |
| **`P5` locked low** (`645 / 810 MHz`) | `nof0` | `12.53` | **`12.49`** | `18.14` | `4.16–4.60x` slower than `P2` |
| **Unlocked default** (`P8`, VRAM `405 MHz`) | `f0_rmvpe` | `52.26` | **`50.85`** (`max 68.37`) | `64.27` (`max 82.53`) | `TRT`: `270–285 MHz` core / `CUDA`: `435 MHz` core |
| **Unlocked default** (`P8`, VRAM `405 MHz`) | `f0_fcpe` | `41.29` | **`41.66`** (`max 52.38`) | `56.63` (`max 83.54`) | `TRT`: `210 MHz` core / `CUDA`: `315 MHz` core |
| **Unlocked default** (`P8`, VRAM `405 MHz`) | `nof0` | `34.80` | **`34.07`** (`max 42.20`) | `50.27` (`max 66.23`) | `TRT`: `210 MHz` core / `CUDA`: `225 MHz` core |

Key findings from the clock sweep:

- Dropping both core (`4.3x`) and VRAM (`12.7x`) clocks together (`P2 -> P5 645 / 810 MHz`) slowed all three runners by `4.1–4.6x`, tracking the core clock drop rather than a disproportionate `CUDA` VRAM-bandwidth cliff. Core-only vs VRAM-only isolation has not been tested.
- Under **default unlocked power management**, `80 ms` periodic bursts left VRAM at `405 MHz` (`P8`) for every single one of the `150` chunks across all three runners, slowing inference `8–13x`. `CUDA Boost` reached `82.53–83.54 ms` max latency (exceeding the `80 ms` chunk interval) even while the driver raised its core clock higher (`315–435 MHz`) than `TensorRT-RTX` (`210–285 MHz`). At identical `210 / 405 MHz` chunks, `TensorRT-RTX 1B` remained faster (`f0_fcpe`: `41.67` vs `69.16 ms`; `nof0`: `34.07` vs `51.47 ms`).

### Intel Arc 140V GPU (`OpenVINO` & `DirectML`) Production `RVCPipeline` Measurements

Measured on **Windows 11, Intel Core Ultra 7 268V / Intel Arc 140V GPU (`16GB` unified)** with `onnxruntime-directml 1.24.4` and `onnxruntime-ep-openvino 1.8.1`, using real Japanese speech (`misc/context-study/audio/jvs003.wav` resampled `24 kHz -> 16 kHz`, `0.5 s` offset, `4` warmup chunks + `~4.0 s` active speech, `noise_gate = -80.0`), `BOOST_RECIPE_VERSION = "v9"` (FCPE rows updated with `fold_fcpe_squeeze_if` + Conformer-backbone selective FP16; OpenVINO RMVPE rows from `v8`; DirectML RMVPE rows from `v7`), `FP16_PATCH_VERSION = "v2"`. Values are `p50 / p95 ms` (`unpaced` / `paced`). All cases produced `nonfinite = 0`.

| Model & Settings | EP | Standard `u` / `p` (`ms`) | Boost `u` / `p` (`ms`) | Boost `init` (`s`) | Live `rms_r` | Live `uv` / `f0_med` |
| --- | --- | --- | --- | ---: | ---: | --- |
| **`あみたろ`** (`v2/768`, RMVPE, `0.08s/0.40s`) | **OpenVINO GPU** | `52.08/56.05` / `57.96/59.56` | **`16.31/16.79` / `20.89/21.97`** | `15.88` | `1.012` | `100.0%` / `0.001 Hz` |
| **`あみたろ`** (`v2/768`, RMVPE, `0.08s/0.40s`) | **DirectML** | `87.02/91.01` / `87.63/90.79` | **`15.04/16.58` / `19.26/20.19`** | `18.41` | `0.989` | `100.0%` / `0.002 Hz` |
| **`あみたろ`** (`v2/768`, FCPE, `0.08s/0.40s`) | **OpenVINO GPU** | `37.97/42.10` / `44.47/48.66` | **`11.83/12.75` / `15.32/17.34`** | `12.31` | `1.002` | `100.0%` / `0.002 Hz` |
| **`あみたろ`** (`v2/768`, FCPE, `0.08s/0.40s`) | **DirectML** | `50.02/53.52` / `55.13/59.77` | **`13.02/14.28` / `15.89/16.52`** | `15.60` | `1.015` | `100.0%` / `0.002 Hz` |
| **`Iroha`** (`v1/256`, RMVPE, `0.15s/1.471s`, `fs=1.0`, `ps=6`) | **OpenVINO GPU** | `82.99/100.89` / `90.28/95.73` | **`31.11/34.94` / `33.83/35.98`** | `16.03` | `1.064` | `100.0%` / `0.002 Hz` |
| **`Iroha`** (`v1/256`, RMVPE, `0.15s/1.471s`, `fs=1.0`, `ps=6`) | **DirectML** | `110.59/113.15` / `119.10/123.24` | **`25.06/26.46` / `28.44/30.58`** | `16.44` | `0.996` | `100.0%` / `0.002 Hz` |
| **`Iroha`** (`v1/256`, FCPE, `0.15s/1.471s`, `fs=1.0`, `ps=6`) | **OpenVINO GPU** | `61.98/68.76` / `69.56/74.33` | **`21.56/23.07` / `25.39/26.49`** | `10.06` | `0.839` | `100.0%` / `0.002 Hz` |
| **`Iroha`** (`v1/256`, FCPE, `0.15s/1.471s`, `fs=1.0`, `ps=6`) | **DirectML** | `69.18/73.83` / `75.15/81.25` | **`21.56/22.27` / `25.42/26.69`** | `13.98` | `1.007` | `100.0%` / `0.002 Hz` |
| **`つくよみちゃん`** (`v2/768`, RMVPE, `0.08s/0.40s`) | **OpenVINO GPU** | `51.45/54.08` / `58.07/59.95` | **`16.28/18.05` / `20.98/21.87`** | `15.94` | `1.046` | `100.0%` / `0.002 Hz` |
| **`つくよみちゃん`** (`v2/768`, RMVPE, `0.08s/0.40s`) | **DirectML** | `87.11/90.73` / `85.95/88.65` | **`15.61/16.57` / `19.34/19.98`** | `17.79` | `0.987` | `100.0%` / `0.002 Hz` |
| **`刻鳴時雨`** (`v2/768`, RMVPE, `0.08s/0.40s`) | **OpenVINO GPU** | `49.36/53.71` / `57.98/62.24` | **`16.11/16.99` / `20.96/21.81`** | `17.57` | `1.014` | `100.0%` / `0.002 Hz` |
| **`刻鳴時雨`** (`v2/768`, RMVPE, `0.08s/0.40s`) | **DirectML** | `87.52/90.55` / `88.05/134.79` | **`15.64/16.97` / `18.98/19.91`** | `10.63` | `0.983` | `100.0%` / `0.002 Hz` |
| **`黄琴まひろ`** (`v2/768`, RMVPE, `0.08s/0.40s`) | **OpenVINO GPU** | `52.62/56.84` / `56.09/60.13` | **`16.30/18.50` / `20.32/23.54`** | `15.97` | `1.064` | `100.0%` / `0.002 Hz` |
| **`黄琴まひろ`** (`v2/768`, RMVPE, `0.08s/0.40s`) | **DirectML** | `89.11/92.03` / `87.51/90.68` | **`15.28/16.86` / `19.32/20.00`** | `10.81` | `0.979` | `100.0%` / `0.002 Hz` |

Key findings from Intel Arc 140V diagnosis and A/B testing:

- **Why FP32 Boost underperformed**: ORT profiling showed `0` CPU fallback nodes (`1` fused OpenVINO subgraph). The bottleneck was FP32 compute and unified LPDDR5X bandwidth because `apply_fp16` and `bake_p_len` were previously CUDA-family only.
- **Why OpenVINO requires `bake_p_len=True` for selective FP16**: Keeping `p_len` dynamic with FP16 fails oneDNN Conv implementation selection (`rvc_/flow/flows.0/post/Conv/WithoutBiases`). Baking `rvc_p_len` while keeping `EXECUTION_MODE_HINT="ACCURACY"` (still required to avoid SineGen `Gather_10(f16) + ScatterND_1(f32)` `EP_FAIL`) compiles cleanly and cuts latency roughly in half (`46.71 -> 20.20 ms` on `あみたろ` RMVPE; `73.72 -> 38.03 ms` on `Iroha` RMVPE).
- **Why `cond_layer` and `dec/cond` must stay FP32**: Converting the 5 constant-fed (`T=1`) speaker-conditioning `1x1` convolutions to FP16 caused `+20% to +38%` output RMS inflation on OpenVINO GPU (`rms_r=1.3335, cos=0.93218, lsd=11.01 dB` deterministic). Keeping them FP32 restored full parity (`rms_r=1.0004, cos=0.99999, lsd=1.12 dB` mean across `jvs001`–`jvs003` in `v8`).
- **Why OpenVINO `RMVPE` promotes RVC 1D `ConvTranspose` to 2D (`rewrite_1d_conv_transpose_to_2d`)**: `ONEDNN_VERBOSE=exec,profile` + `PERF_COUNT=YES` profiling showed that the presence of RMVPE's `GRU` node (`0.78–0.98 ms`) disables OpenVINO GPU's graph-wide 4D blocked layout conversion (`aBcd16b`, collapsing `reorder` count from `47` to `2`), leaving RVC's 4 1D HiFi-GAN `ConvTranspose` nodes in 3D planar `abc` format where oneDNN falls back to unoptimized `conv:any+ocl:ref:any` (`5.01–6.05 ms` vs `0.41 ms` on `jit:ir`). Wrapping those 4 nodes with `Unsqueeze(axis=3)` / 2D `ConvTranspose` / `Squeeze(axis=3)` (`v8`, `promote_ct2d=True`) restored `jit:ir` dispatch and cut OpenVINO RMVPE Boost from `20.38 -> 16.31 ms` unpaced (`25.53 -> 20.89 ms` paced) on `あみたろ` and `41.79 -> 31.11 ms` unpaced (`44.07 -> 33.83 ms` paced) on `Iroha`, matching pre-fusion 3-session FP16 totals (`15.57–15.70 ms` on `あみたろ`, `28.04–28.39 ms` on `Iroha`).
- **Why OpenVINO `FCPE` enables `STFT -> Conv1D` rewrite and backbone FP16 (`fold_fcpe_squeeze_if` + `convert_fcpe_to_selective_fp16`)**: Native OpenVINO `STFT` made `FCPE` Boost slower than `RMVPE` (`61.69 ms` on `あみたろ`, `54.88 ms` on `Iroha`), and PyTorch's redundant `/model/If` squeeze guard kept FCPE in FP32 (`22.04 ms` standalone at `27200` samples on OpenVINO vs `3.77 ms` with Conformer-backbone FP16). Folding `/model/If` to `Squeeze(axes=[1])` and converting `/model/input_stack/`, `/model/net/`, and `/model/output_proj/` to FP16 (introduced on `openvino` GPU and `directml` in `v9` and extended to `cuda` and `tensorrt_rtx` in `v10`) cut OpenVINO GPU `FCPE` Boost from `17.21 -> 11.83 ms` unpaced (`21.84 -> 15.32 ms` paced) on `あみたろ` and `39.02 -> 21.56 ms` unpaced (`41.87 -> 25.39 ms` paced) on `Iroha`, matching or beating DirectML (`13.02 ms` and `21.56 ms` unpaced).
- **Deterministic-RNG FP16 numeric parity (3-speaker mean across `jvs001`–`jvs003.wav` loudest window vs CPU FP32 Boost, `Random*Like` zeroed)**: Live runs show `lsd ~4.3–6.3 dB` / `stft_cos ~0.900–0.979` across both OpenVINO Standard (FP32) and DirectML Boost due to PRNG phase differences (DirectML Standard matches CPU FP32 at `0.00–0.04 dB`). With RNG zeroed, true FP16 numeric parity is tightly aligned (`nonfinite = 0`, `uv = 100.0%` on every speaker):

| Model & Pitch | EP | Mean `rms_r` | Mean `stft_cos` | Mean `lsd` (`dB`) | Mean `f0_med` |
| --- | --- | ---: | ---: | ---: | ---: |
| `あみたろ` RMVPE (`v8`) | OpenVINO GPU | `1.0004` | `0.99999` | `1.12` | `0.0012 Hz` |
| `あみたろ` RMVPE (`v7`) | DirectML | `1.0002` | `0.99999` | `1.04` | `0.010 c` |
| `あみたろ` FCPE (`v9`) | OpenVINO GPU | `1.0001` | `1.00000` | `1.04` | `0.0020 Hz` |
| `あみたろ` FCPE (`v9`) | DirectML | `0.9993` | `0.99999` | `0.93` | `0.0016 Hz` |
| `Iroha` RMVPE (`v8`) | OpenVINO GPU | `0.9997` | `1.00000` | `8.99` | `0.0019 Hz` |
| `Iroha` RMVPE (`v7`) | DirectML | `1.0002` | `0.99999` | `6.50` | `0.013 c` |
| `Iroha` FCPE (`v9`) | OpenVINO GPU | `0.9994` | `0.99999` | `8.93` | `0.0019 Hz` |
| `Iroha` FCPE (`v9`) | DirectML | `0.9998` | `0.99999` | `7.79` | `0.0019 Hz` |

- Note: In `Iroha` deterministic-RNG parity, `rms_r=1.0002` and `stft_cos=0.99999` on both EPs while `lsd` was `6.50–7.66 dB` (band-level cause not yet isolated). Subjective listening tests and `noF0` measurements on Intel Arc 140V remain pending.

### Apple M2 (`MLXExecutionProvider` vs Retired `CoreMLExecutionProvider`, macOS 15.6 ARM64)

Measured on Apple M2 (`16 GB`, Python `3.14.10`, `onnxruntime 1.32.0`, `onnxruntime-ep-mlx 0.31.2`) with `tsukuyomi_v2_40k_e100_float.onnx` at `chunk_sec = 0.21, extra_frame_sec = 0.30` (`8,960` input samples, `enc_frames = 54`, `dec_frames = 27`):

- **Why `CoreMLExecutionProvider` was retired**:
  - `ContentVec` `MLProgram` compilation alone incurred `108.3 s` cold compile and `28.8 s` warm reload on every process start (`2.28 GB` `.mlmodelc` cache footprint), and output lengths above `16,384` samples (`chunk_sec >= 0.35 s` on 40 kHz models) hit CoreML's spatial texture limit and fell back to `NeuralNetwork` (`244.7 ms`).
  - Under real-time `210 ms`-paced periodic bursts, Apple M2 GPU DVFS downclocking slowed CoreML Boost Mode (`F0 + FCPE`) from `56.3 ms` unpaced to `91.12 / 99.95 ms` (`p50 / p95`, excluding `~19 ms` host resampling/DSP).
- **`MLXExecutionProvider` Standard Mode (selective FP16 + `STFT -> Conv1D` cached in `MlxCacheDir`)**:
  - `ContentVec` (`convert_embedder_to_selective_fp16`): `init = 245 ms`, `warm0 = 3.46 s` (`104 ms` after Metal shader cache warm), `p50 = 10.54 ms`, `0` CPU fallback nodes (`cos = 0.9999964` vs CPU FP32).
  - `FCPE` (`fold_fcpe_squeeze_if` + `convert_fcpe_to_selective_fp16` + `rewrite_stft_nodes_to_conv1d`): `init = 28 ms`, `warm0 = 1.73 s`, `p50 = 3.77 ms`, `0` CPU fallback nodes (`max_hz_diff = 0.015 Hz` vs CPU FP32; stock FP32 had `34` CPU fallback nodes at `13.20 ms`).
  - `RMVPE` (`_convert_rmvpe_resunet_to_fp16` + `rewrite_stft_nodes_to_conv1d`): `init = 171 ms`, `warm0 = 1.25 s`, `p50 = 20.84 ms`, `0` CPU fallback nodes (`max_hz_diff = 0.062 Hz` vs CPU FP32; stock FP32 had `136` CPU fallback nodes at `49.83 ms`).
  - `RVC` (`convert_rvc_to_selective_fp16` after progressive trim): `37.92 ms` at `0.21 s` chunk and `60.83 ms` at `0.50 s` chunk (no `16,384`-sample spatial limit; deterministic-RNG parity vs CPU FP32: `rms_r = 0.99933, stft_cos = 1.000000, lsd = 0.585 dB`).
- **`MLXExecutionProvider` Boost Mode (`ep.mlx.wired_limit_bytes = 2 GiB`, `QOS_CLASS_USER_INTERACTIVE`)**:
  - **`F0 + FCPE`**: Derived ONNX build `3.5 s` (`281.5 MB`), `init = 375 ms + warm0 = 2.41 s`, `0` CPU fallback nodes (`5` MLX subgraphs), **`44.68 / 45.19 ms` (`p50 / p95`) unpaced**, and **`75.52 / 79.30 ms` (`p50 / p95`) at `210 ms` real-time pacing**.
  - **`F0 + RMVPE` (`v15` `Im2Col + MatMul FP16`)**: Profiling stock `Conv2D` FP16 RMVPE on Apple M2 showed `92.8%` of RMVPE time in the 2D ResU-Net, with `83.5%` of weights in 32x 3x3 `Conv` layers under `/rmvpe/model/unet/intermediate/` operating on static `(1, C, H, 4)` spatial maps. Lowering those 32 3x3 `Conv` nodes to static `Im2Col + MatMul` before FP16 conversion (`rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul`, pruning top/bottom zero-pad rows when `H = 1`) reduced standalone MLX RMVPE from `21.81 / 21.97 ms` to `10.49 / 10.58 ms` at `H = 1` (`4,960` samples, `187.8 -> 88.7 MB`) and from `24.16 / 24.44 ms` to `14.32 / 14.43 ms` at `H = 2` (`10,080` samples, `187.8 -> 187.9 MB`). In `80 ms`-paced end-to-end `VoiceChanger.convert_chunk()` runs (`jvs002 + jvs003`, `48 kHz` I/O, `amitaro_v2_40k_e100_float.onnx`), latency measured `46.66 / 51.18 ms` (`p50 / p95`) at `extra = 0.31 s` (`344.0 MB`, `over=0, missed=0`) and `51.55 / 54.22 ms` at `extra = 0.50 s` (`443.2 MB`, `over=0, missed=0`), with `0` CPU fallback nodes (`5` MLX subgraphs).
  - **`RVC /enc_p/ + /flow/ Conv1D -> Im2Col + MatMul` (`v16`)**: Shape-free lowering (`rewrite_rvc_enc_flow_conv1d_to_im2col_matmul`) converts `37` `/enc_p/` and `32` `/flow/` 1D `Conv` nodes (excluding `4` FP32 `cond_layer` nodes and leaving `/dec/` native `Conv1D` intact) before selective FP16 (`+0.09 MB` fused size, `0` CPU fallback nodes, `5` MLX subgraphs). Unpaced fused-graph latency (`amitaro_v2_40k_e100_float.onnx`) decreased from `40.39 -> 38.14 ms` (`-2.25 ms`, `RMVPE 0.31 s`), `44.85 -> 43.49 ms` (`-1.36 ms`, `RMVPE 0.50 s`), `33.53 -> 32.20 ms` (`-1.33 ms`, `FCPE 0.31 s`), and `36.08 -> 34.34 ms` (`-1.74 ms`, `FCPE 0.50 s`). In `80 ms`-paced `jvs002 + jvs003` runs, `RMVPE` improved from `47.39 / 51.68` to `45.16 / 48.57 ms` at `extra = 0.31 s` (`over=0, missed=0`) and from `51.96 / 54.28` to `50.03 / 50.83 ms` at `extra = 0.50 s` (`over=0, missed=0`), whereas paced `FCPE` runs fell within pacing/DVFS variance (`44.37–47.30 ms p50`).
- **Thread-affinity constraint (`MlxInferenceSession`)**: `onnxruntime-ep-mlx` binds each `InferenceSession` to the OS thread ID that executes its first `Run()`. `DeviceConfig.create_session()` wraps MLX-backed sessions in `MlxInferenceSession` (`backend/vcclient/device/providers/mlx.py`), dispatching `run()` and `run_with_iobinding()` onto a single persistent `mlx-execution-worker` thread (`QOS_CLASS_USER_INTERACTIVE`) via reusable thread-local slots (`0` steady-state Python heap allocations).

### In-Graph `INT8` (SQ8) Index Measurements (RTX 4090 / Ryzen 9 7950X)

Measured through production `RVCPipeline` on `minagi` (`40 kHz`, `768-ch`, `rinna_hubert_base`, `RMVPE`, `IndexIVFFlat`: `ntotal=10,000`, `nlist=256`, `nprobe=1`, `L_max=138`, `30.13 MB` `.index` -> `~7.7 MB` SQ8 `.bin`), using `jvs003.wav`, `chunk_sec = 0.08`, `extra_frame_sec = 0.40`, `formant_shift = 0.0`, `noise_gate = -100.0`:

| Mode / EP | `index_ratio = 0.0` `p50 / p95` (`ms`) | `index_ratio = 0.75` `p50 / p95` (`ms`) | `tracemalloc` Peak (`r=0.75`) | STFT Cos vs `Std CPU r=0.75` | EP Profiling (`r=0.75`) |
| --- | --- | --- | ---: | ---: | --- |
| **Standard CPU** (FAISS) | `42.68 / 44.83` | `72.12 / 73.15` | — | `1.000` (`vs r=0.0: 0.934`) | — |
| **Boost CPU** (`QUInt8` + ext `.bin`) | `42.30 / 42.70` | `44.43 / 50.77` | `1,033 B` | `0.961` (`r=0.0 vs Std r=0.0: 0.959`) | CPU EP |
| **Boost CUDA** (`enable_cuda_graph=1`) | `9.23 / 11.89` (cold clock) | `7.40 / 7.86` | `600 B` | `0.958` (`vs Std r=0.0: 0.906`) | `0` CPU fallback, `0` Memcpy |
| **Boost TensorRT-RTX** (`fixed_gpu`) | `4.74 / 4.99` | `4.81 / 4.94` | `746 B` | `0.959` | `1` TRT node, `0` CPU fallback, `0` Memcpy |
| **Boost DirectML** (`1.24.4`, ext `.bin`) | `5.39 / 5.68` | `5.49 / 5.83` | — | — | `DmlExecutionProvider` |

- On `minagi` (`500` standalone queries), signed `INT8` (SQ8) top-1 ID agreement vs FP32 FAISS `IndexIVFFlat(nprobe=1)` was `100.00%` (`500/500`, reconstructed vector cosine `mean = 0.999979, min = 0.999959`).
- On `Iroha` (`v1`, `256-ch`, `7,272` vectors, `nlist=186`, `L_max=294`, `7.34 MB` `.index`), `index_ratio = 0.75` measured `68.95 ms` (`Standard CPU`), `42.17 ms` (`Boost CPU`), and `7.79 ms` (`Boost CUDA`).
- Standalone subgraph benchmarks at Tsukuyomi scale (`ntotal = 306,258`, `d = 768`, `nlist = 7,852`, `L_max = 160`, `258.5 MB` shared `.bin`, `4` queries): `CUDA + CG 0.061 ms`, `DirectML 1.24.4 0.172–0.179 ms`, `CPU 8T 0.293 ms`, `TensorRT-RTX 0.786 ms` (`0` CPU fallback, `0` Memcpy).
- Functional verification (latency benchmarks not yet recorded): confirmed working on Intel GPU and Apple M2 MacBook (`MLX`).

### Linux WebGPU (`AMD Radeon RX 9060 XT (RADV GFX1200)`) Production `RVCPipeline` Measurements

Measured on **Ubuntu 26.04.1 LTS (x86_64), AMD Radeon RX 9060 XT (`RADV GFX1200`, Mesa `26.2.4`)** with `onnxruntime 1.32.0` and `onnxruntime-ep-webgpu 0.6.0`, using `黄琴海月` (`VbVWuFL4BHwJ`, `40 kHz`, `v3.0`, `is_f0=True`, `contentvec`, `emb_channels=768`), `chunk_sec = 0.08`, `extra_frame_sec = 0.31` (`convert_size = 7,040` samples / `440.0 ms`, `enc_frames = 42`), `index_ratio = 0.0`, `formant_shift = 0.0`, `noise_gate = -60.0`, RNNoise OFF, synthetic harmonic audio (`220 Hz` with vibrato), `3` pipeline warmup + `10` extra warmup + `50` measured unpaced chunks (`nonfinite = 0`):

| Pitch Estimator | Standard `mean / p50 / p95` (`ms`) | Boost `v13` (Host IOBinding) `mean / p50 / p95` (`ms`) | Boost `v14` (Graph Capture + Zero-CPU) `mean / p50 / p95` (`ms`) | Boost `v14` `std` / Warm Init | CPU Fallback Nodes (`v14`) |
| --- | --- | --- | --- | --- | ---: |
| **`RMVPE`** | `51.38 / 50.25 / 59.40` | `38.05 / 36.43 / 46.74` (`std 3.61`) | **`32.99 / 32.62 / 37.27`** | `1.87 ms` / `0.85 s` | **`0`** (`1,885` nodes, `438.1 MB`) |
| **`FCPE`** | `38.62 / 36.53 / 46.08` | — | **`22.08 / 22.01 / 22.80`** | `0.38 ms` / `0.56 s` | **`0`** (`1,345` nodes, `276.6 MB`) |

Key findings from Linux WebGPU optimization (`v14`):

- **Why `enableInt64="1"` is scoped strictly to Boost Mode (`patch_type == "rvc_boost_fused"`)**: `onnxruntime-ep-webgpu` emulates `INT64` via standard WGSL `vec2<u32>` (requiring no hardware `shader-int64` extension, verified on both RADV and `llvmpipe`). Enabling it on un-folded dynamic-shape Standard Mode graphs pushes shape math onto the GPU and doubles `RMVPE` Standard latency (`51.67 -> 104.96 ms p50`). In Boost Mode, static `ORT_ENABLE_BASIC` pre-optimization folds `Shape`/`Range`/`ConstantOfShape` chains first, so `enableInt64="1"` eliminates remaining `INT64` fallbacks (RMVPE post-`ArgMax` windowing and SQ8 IVF index offsets) with zero CPU fallback.
- **Why `maxNumPendingDispatches="64"` is set across all WebGPU sessions**: Dawn's `WebGpuContext` is a process-wide singleton, so setting `"64"` only on Boost Mode lets an earlier Standard Mode session lock the context at `"16"` and penalize Boost replay (`25.07 -> 23.24 ms p50` on GB10 AstraF0 Boost when `"64"` takes effect). Raising it further to `"256"`/`"4096"` degrades non-captured streaming (losing CPU-encode / GPU-execution overlap: `51.4 -> 54.5 ms` at `256` and `67.7 ms` at `4096` on RADV GFX1200 RMVPE; `37.2 -> 40.1 ms` at `256` on GB10 AstraF0 Standard), whereas `"64"` avoids the singleton lock-in while stabilizing Standard `p95` (`44.4 -> 38.6 ms` on GB10 AstraF0 Standard).
- **Why WebGPU skips 1D->2D `Conv`/`ConvTranspose` promotion and `NCHW`**: ORT's `NhWcTransformer` natively optimizes 1D `Conv` in channels-last `vec4` form (`preferredLayout="NCHW"` regressed `36.9 -> 114.0 ms`; 1D->2D `Conv`/`ConvTranspose` and `1x1 Conv -> MatMul` regressed RVC from `19.25 -> 20.39–21.92 ms`).
- **Real-world speech/SQ8-index latency & non-AMD WebGPU**: Subjective listening tests, real Japanese speech parity, SQ8 index end-to-end latency benchmarks, and Intel/NVIDIA/ARM64 Vulkan drivers remain unmeasured on WebGPU.

### Unmeasured Hardware Targets

Performance and runtime behavior have **not** been measured on:

- In-graph SQ8 index Boost Mode latency benchmarks on `OpenVINO` GPU, `MLX`, and `WebGPU` (functional operation confirmed on Intel GPU, Apple M2, and Linux WebGPU)
- NVIDIA Turing GPUs (`RTX 20` / `GTX 16`) under `CUDAExecutionProvider` Boost CUDA Graph or `NvTensorRTRTXExecutionProvider` Boost
- Intel OpenVINO NPU
- Apple Silicon variants beyond M2 (M1 / M3 / M4) under `MLXExecutionProvider`
- AMD Radeon GPUs under DirectML
- Intel GPUs under Linux WebGPU (Vulkan), and WebGPU `noF0`/real-speech listening tests
- `noF0` models and subjective listening tests on Intel Arc 140V
- Singing voices and additional speakers beyond `jvs001`–`jvs003.wav` (and synthetic 4 s audio on RTX 3050 Laptop)

---

## 3. Unified Boost Architecture & `TensorRT-RTX` vs `CUDA` Role Positioning

Implemented in `backend/vcclient/device/rvc_boost.py` and wired into `RVCPipeline` (`backend/vcclient/voice_changer/voice_change_manager/vc_pipelines/rvc_pipeline.py`). `RVCPipeline` now has two execution paths only: **Standard Mode** (3 sessions) and **Boost Mode** (`BoostFusedRunner`, 1 fused session).

### `TensorRT-RTX` vs `CUDA` Role Split in Boost Mode

Every machine supporting `[TensorRT-RTX]` also supports `[CUDA]`. Their tradeoffs are complementary:

| Aspect | **`CUDAExecutionProvider` (`[CUDA]`)** | **`NvTensorRTRTXExecutionProvider` (`[TensorRT-RTX]`)** |
| --- | --- | --- |
| **Role** | **Fast startup/switching & balanced low latency** | **Lowest per-chunk latency & downclock margin** |
| **Graph build / cold init** | `~4.0–6.3 s` ONNX build, no AOT engine compile | `~3.2–7.5 s` ONNX build + `~11.5–18.0 s` cold compile (`~15–25 s` total) |
| **Warm reload (cache hit)** | `~0.5–0.9 s` | `~4.3–7.4 s` |
| **Derived ONNX cache** | `~241–440 MB` per entry (LRU max `2`) | `~241–416 MB` per entry (LRU max `2`) |
| **RTX 4090 `P2` latency (`80 ms` paced `p50`)** | `7.98 / 5.88 / 4.36 ms` (`f0_rmvpe` / `f0_fcpe` / `nof0`) | **`5.00 / 3.19 / 2.72 ms`** (`~1.6–1.8x` faster) |
| **RTX 4090 unlocked `P8` (`405 MHz` VRAM) `p50 / max`** | `64.27 / 82.53` (`rmvpe`), `56.63 / 83.54` (`fcpe`), `50.27 / 66.23` (`nof0`) | **`50.85 / 68.37`**, **`41.66 / 52.38`**, **`34.07 / 42.20`** |
| **Best suited for** | Frequent model, chunk, extra, formant, or pitch-estimator switching | Fixed live setup prioritizing minimum conversion time and headroom without locking GPU clocks |

### Unified `BoostFusedRunner` Details by EP

`_build_boost_fused_file()` produces one static-shape ONNX graph containing:

1. `Embedder` pruned to its selected output (dropping ContentVec layers 10–12 on 256-ch v1 models using `units9`).
2. Optional static in-graph `INT8` (SQ8) FAISS index retrieval (`backend/vcclient/device/boost_index.py`, enabled when started with `index_ratio > 0.0` on a supported index within the device memory budget): per-dimension signed `INT8` (`[-128, 127]`) top-1 `IndexIVFFlat` (`nprobe == 1`, `METRIC_L2`) or small `IndexFlat` (`<= 2,048` vectors) search using universally supported ops (1D `Gather` via `best_c * lmax + local_idx`, avoiding `GatherElements`), rolling retrieved-feature history (`prev_retr_feats -> next_retr_feats`), and live `retr_valid_mask * index_ratio` blending.
3. `2x` upsampling + right-alignment or static formant warping (`FormantWarpSpec`).
4. For F0 models: `RMVPE` (32-mel-frame slice/pad window), `FCPE` (minimum 3,200-sample pad + NaN/negative sanitization), or `AstraF0` (minimum 1,600-sample pad + NaN/negative sanitization), rolling raw-Hz F0 buffer update (`next_pitchf` -> `prev_pitchf`), live `pitch_scale` multiplication, right-alignment or fixed formant warping, and Mel-scale pitch quantization.
5. Progressively trimmed `RVC` with `sid = 0` and 1D `audio_out: float32[out_samples]`.

In-graph SQ8 index table delivery and memory budgeting (`boost_index.py`):

- **Signed `INT8` (`[-128, 127]`) quantization**: Quantizes vectors per dimension (`v_hat = Cast(V, f32) * vscale + vzero`, `v_bias = -0.5 * ||v_hat||^2`) into a 64-byte aligned binary file (`index_sq8_<hash>.bin` + `.meta.json`) at roughly `1/4` of raw FP32 `.index` size. Signed `INT8` is required because `TensorRT-RTX` rejects `UINT8` graph inputs and upcasts `UINT8` initializers to `INT32`.
- **Two table delivery modes over one shared `.bin`**:
  - **`CUDA` & `TensorRT-RTX` (`external_index_inputs=True`)**: Load arrays once at session init (`load_boost_index_arrays()`) and bind them as fixed `"cuda"` `OrtValue` graph inputs. This avoids `TensorRT-RTX`'s rejection of `INT8` constant initializers feeding `Gather` (`EP_FAIL: Quantized constant is only allowed before DQ or PLUGIN_V2`) and avoids duplicating index weights into `.onnx` or `.engine` caches.
  - **`DirectML`, `CPU`, `OpenVINO`, `MLX`, `WebGPU` (`external_index_inputs=False`)**: Reference the shared `index_sq8_<hash>.bin` via `TensorProto.EXTERNAL` initializers (`location = bin_path.name`), keeping Boost `.onnx` cache files small and allowing multiple chunk/extra/formant `.onnx` variants to share one `.bin`. On CPU (`apply_fp16_patch=False`), `Cast(CT16 -> FP32)` is constant-folded at init for native FP32 SGEMM.
- **Per-device memory budget & guards**: Discrete GPUs with reported `adapter_ram` allow `10%` of VRAM (clamped to `16–512 MiB`); CPU, Apple Silicon (`mlx`), and shared-memory iGPUs (`discrete=False` or `adapter_ram == 0`) allow `5%` of host RAM (clamped to `16–512 MiB`). IVF cluster skew is capped at `L_max <= 1,024` and `c_ids <= 32 MiB`; `IndexFlat` is capped at `2,048` vectors. Oversized or unsupported indexes (e.g. `nprobe > 1`, non-`METRIC_L2`, `IndexIVFPQ`) skip index embedding cleanly (`boost_index_skip_reason = "too_large" | "unsupported"`) instead of failing startup.

EP-specific lowering and runtime binding:

- **`tensorrt_rtx` (`fixed_gpu_iobinding=True`)**: Configures 1-thread non-spinning `SessionOptions` (`intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `session.intra_op.allow_spinning = "0"`) strictly for `patch_type == "rvc_boost_fused"`, applies selective FP16 (embedder, `RMVPE` FP16 ResU-Net / `FCPE` Conformer backbone via `fold_fcpe_squeeze_if()` + `convert_fcpe_to_selective_fp16()` / `AstraF0` backbone via `convert_astraf0_to_selective_fp16()`, and trimmed `RVC`), keeps `p_len` as a runtime `int64[1]` input (folding `p_len` triggers Myelin `CHECK_GE(crds.size(), input_dims.size()) LHS: 3, RHS: 4` on TextEncoder's 4D attention), binds one fixed `"cuda"` `OrtValue` `IOBinding` (avoiding the `+1.4–3.9 ms` dual-`IOBinding` pointer-swap penalty; also binds SQ8 index tables when enabled), copies `next_pitchf -> prev_pitchf` and `next_retr_feats -> prev_retr_feats` via `get_cudart_memcpy_d2d()` (`cudaMemcpyDeviceToDevice`), and copies `audio_out` to double-buffered host arrays via `get_cudart_memcpy_d2h()`. Falls back cleanly to Standard Mode if `NvTensorRTRTXExecutionProvider` is absent from the created session, and to host `IOBinding` if `"cuda"` allocation is unavailable.
- **`cuda` (`cuda_graph_enabled=True`)**: Configures 1-thread non-spinning `SessionOptions` (`intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `session.intra_op.allow_spinning = "0"`) strictly for `patch_type == "rvc_boost_fused"`, applies selective FP16 (same components, including `FCPE` Conformer backbone after `fold_fcpe_squeeze_if()` and `AstraF0` backbone), bakes `rvc_p_len` as an `INT64[1]` initializer (removing `Memcpy` nodes), rewrites onesided `STFT` nodes to constant float32 DFT `Conv` subgraphs (`rewrite_stft_nodes_to_conv1d()`), enables `enable_cuda_graph=1` only when `patch_type == "rvc_boost_fused"`, binds SQ8 index tables once on GPU when enabled, and replays dual `gpu_graph_id = "0" | "1"` ping-pong graphs (whenever `is_f0 or has_index`) with `cudart` D2H copies. Captured graphs replay a fixed `Philox` random offset per graph ID. Falls back to Standard Mode if `CUDAExecutionProvider` is absent.
- **`directml`**: Applies selective FP16 (`fp16_patch.py` `v2`, keeping `cond_layer` and `dec/cond` FP32, plus FCPE Conformer-backbone selective FP16 via `fold_fcpe_squeeze_if()` + `convert_fcpe_to_selective_fp16()` and `AstraF0` selective FP16), bakes `rvc_p_len` (without `STFT -> Conv1D` rewrite), and applies `rewrite_fcpe_splits_to_slices()` to avoid the `onnxruntime-directml 1.24.4` Conformer GLU `Split(axis=1)` compiler bug that collapses `f0_hz` to `0.0 Hz` (`f0_max_diff = 0.00020 Hz`, `spec_cos = 1.00000` vs CPU after rewrite).
- **`cpu`**: Applies per-channel `QUInt8` dynamic quantization to embedder Transformer `MatMul` ops via the shared `CpuOnnxCacheDir` cache (`resolve_or_build_cpu_embedder_payload()`, keeping `feature_extractor`, pitch estimators, and `RVC` in `FLOAT32`). Uses FP32 Conv1D for `FCPE` and `AstraF0` STFT in Standard and Boost modes. RMVPE keeps native STFT. Both modes enable intra-op spinning with `session.force_spinning_stop="1"`.
- **`openvino`**: Promotes RVC `Resize` to 4D during fusion on GPU, keeps `EXECUTION_MODE_HINT="ACCURACY"` (avoiding SineGen `Gather`/`ScatterND` f16/f32 mismatch), bakes `rvc_p_len` (required for oneDNN FP16 Conv primitive selection), applies selective FP16 (`fp16_patch.py` `v2`, keeping `cond_layer` and `dec/cond` FP32 to prevent `+20% to +38%` RMS inflation, plus FCPE Conformer-backbone selective FP16 via `fold_fcpe_squeeze_if()` + `convert_fcpe_to_selective_fp16()` and `AstraF0` selective FP16), enables `rewrite_stft_nodes_to_conv1d()` for `FCPE` and `AstraF0` (cutting `FCPE` latency to `11.83 ms` on `あみたろ` and `21.56 ms` on `Iroha` unpaced in `v9`), and promotes 1D `ConvTranspose` nodes to 2D (`rewrite_1d_conv_transpose_to_2d()`) for RVC (`RMVPE` and `AstraF0`, preventing oneDNN `conv:any+ocl:ref:any` fallback triggered when RMVPE's `GRU` disables graph-wide `aBcd16b` blocked layouts) and for `AstraF0`'s `/network/up/ConvTranspose` (`group=160`) in both Standard Mode (`patch_astraf0_model_for_openvino()`) and Boost Mode (preventing the OpenVINO Intel GPU `2026.5.1` 1D `GroupConvolutionBackpropData` accuracy defect observed as `35 / 2,100` voicing mismatches and up to `305.74 cent` F0 error on `jvs001`–`jvs003`, restoring `100.000%` voicing agreement and `0.016 / 0.078 cent` `p50 / p95` parity in FP16 Boost). On CPU (`[OpenVINO] CPU (QDQ)` when `supports_int8_qdq()` confirms exact INT8 accumulation on VNNI-capable CPUs, or FP32 `[OpenVINO] CPU` on non-VNNI CPUs to avoid `VPMADDUBSW` saturation), fuses prepared front-end modules (`ContentVec`, `RMVPE`, `FCPE`, with QDQ gated on `supports_int8_qdq()`; `rinna` kept FP32) and `FP32` `AstraF0` prepared with 2D `ConvTranspose`, `Conv1D` STFT, and static `ORT_ENABLE_BASIC` constant folding from `openvino_cpu.prepare_module()` with FP32 synthesis and `rewrite_1d_conv_transpose_to_2d()`. Boost F0 sanitization uses `Greater`/`And`/`Where` finite-positive masking (`0 < f0 < FLT_MAX`) instead of `IsNaN`, avoiding OpenVINO CPU's `Where -> IsNaN -> Where` zeroing defect on `AstraF0`. OpenVINO GPUs lacking `GRUSequence` support (e.g. Gen9 Intel UHD Graphics 630, probed lazily via `supports_openvino_gpu_gru()`) fall back to CPU for Standard Mode `RMVPE` (`prepare_openvino_model()`) and enable `rewrite_static_bigru_to_unrolled()` in Boost Mode. Skips monolithic fusion on NPU because the RVC vocoder falls back to CPU.
- **`mlx`**: Applies `rewrite_1d_conv_transpose_to_2d()` (promoting RVC HiFi-GAN and `AstraF0` 1D `ConvTranspose` nodes to 2D), `rewrite_rvc_enc_flow_conv1d_to_im2col_matmul()` on trimmed RVC `/enc_p/` and `/flow/` 1D `Conv` nodes (excluding `cond_layer`), `rewrite_rvc_dec_resblock_conv1d_to_im2col_matmul()` on high-channel (`C >= 256`) `/dec/resblocks.` 1D `Conv` nodes in NCL layout without `Transpose` when `dec_frames <= 32`, and `rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul()` on static `RMVPE` graphs before selective FP16 conversion (embedder, `RMVPE` ResU-Net / `FCPE` Conformer backbone via `fold_fcpe_squeeze_if()` + `convert_fcpe_to_selective_fp16()` / `AstraF0` backbone via `convert_astraf0_to_selective_fp16()`, and trimmed `RVC`), bakes `rvc_p_len`, and rewrites onesided `STFT` nodes to constant DFT `Conv1D` graphs (`rewrite_stft_nodes_to_conv1d()` with explicit `pads=[0, 0]`) for F0 models (`RMVPE`, `FCPE`, and `AstraF0`). In Standard Mode (`boost_mode=False`), `AstraF0` sessions are routed to `CPUExecutionProvider` with `STFT -> Conv1D` (avoiding ~`5.1 ms` dynamic-shape MLX partitioning vs ~`1.0 ms` CPU). Supports `RMVPE`, `FCPE`, `AstraF0`, and `noF0` models in Boost Mode, and falls back to Standard Mode if `MLXExecutionProvider` is absent from the created session.
- **`webgpu`**: Configures `validationMode="disabled"`, `enableFeatures="subgroupMatrix"`, and `maxNumPendingDispatches="64"` across WebGPU sessions (preventing Dawn's singleton `WebGpuContext` from locking `"16"` when Standard Mode initializes first), and scopes `enableInt64="1"` (portable WGSL `vec2<u32>` emulation), `enableGraphCapture="1"`, and 1-thread non-spinning `SessionOptions` strictly to `patch_type == "rvc_boost_fused"`. Runs static-shape `ORT_ENABLE_BASIC` pre-optimization (`optimize_static_onnx_basic`) on trimmed `RVC`, `Embedder`, and `PitchEstimator` subgraphs before selective FP16 (folding `Shape`/`Range`/`ConstantOfShape` and fusing `LayerNormalization`), keeps `AstraF0` in pure FP32 on WebGPU Boost (avoiding ~120 extra `Cast` nodes around `Gemm`/`RMSNorm` and FP16 `eps` underflow), fuses attention Q/K/V projections in both Embedder (`fuse_embedder_qkv_gemms()`) and RVC `enc_p` (`fuse_rvc_enc_p_qkv_convs()`), bakes `rvc_p_len`, rewrites onesided `STFT` nodes to constant DFT `Conv1D` graphs for F0 models, compacts static `RMVPE` `BiGRU` unrolling (`rewrite_static_bigru_to_unrolled()` with pre-folded update/reset biases and `<= 8`-way tree `Split`/`Concat`), replaces `Random*` ops with an in-graph GPU PRNG (`rewrite_webgpu_cpu_fallback_nodes()` driven by ping-pong `prev_rng_phase -> next_rng_phase`), and lifts contiguous 1D `Conv`/`ConvTranspose` chains into 4D `[N, C, 1, L]` islands with 4D `OIHW` weights (`promote_1d_conv_islands_to_2d()`) so `onnxruntime-ep-webgpu` hits its 4D-only `Im2ColMatMul` fast path without inter-layer layout transposes. Runs `BoostFusedRunner` with dual `gpu_graph_id` (`"0" | "1"`) ping-pong capture on session-scoped `"webgpu"` `OrtValue`s, issuing single-H2D (`audio`) and single-D2H (`audio_out` via `ort.copy_tensors`) steady-state transfers with lazy `pitchf` readback in `advance_silence()` and `release_captured_graph` teardown. Falls back cleanly to Standard Mode if `WebGpuExecutionProvider` is absent from the created session.
- **All Boost EPs (`pos_conv_embed` trimming)**: After pruning embedder outputs to the target layer for static `emb_out_frames`, `trim_static_pos_conv_embed()` slices dead zero-padded kernel taps off grouped 1D `pos_conv_embed` `Conv` layers (e.g., `k=128, pads=[64, 64]` -> `k=42, pads=[21, 21]` at `seq_len=21`), eliminating ~67% of redundant taps and ~6–12 MB of weight data with zero numerical drift and no-oping automatically when `seq_len` reaches full kernel width.
- **Non-standard RVC fallback**: `is_standard_boostable_rvc_graph()` skips specialization for graphs with unexpected inputs (such as Applio's `"rate"` input) and falls back to Standard Mode.

### Standard Mode `TensorRT-RTX` Optimizations (Unchanged)

When `boost_mode=False`, `TensorRT-RTX` continues to benefit from:

- Cached dynamic FP16-ResUNet `RMVPE` (`rmvpe_unet_fp16_<hash>.onnx` in `TensorrtRtxCacheDir`, `~183.5 MB`; voiced/unvoiced agreement `100.000%`, median pitch diff `0.0183–0.0196 cent` vs CPU FP32 across `jvs001`–`jvs003`).
- Cached selective-FP16 `Embedder` (`embedder_fp16_<hash>.onnx` in `TensorrtRtxCacheDir`, LRU max `2`).
- Pre-bound `"cuda"` `OrtValue` `IOBinding` + `cudart` D2H inside `OrtSingleOutputRunner` (`backend/vcclient/device/ort_runner.py`).

---

## 4. Tier-2 Derived ONNX Cache

Cached derived Boost graphs live under `<tempdir>/vcclient/boost_onnx_cache/` (`BoostOnnxCacheDir`):

- Content-addressed SHA-256 keys (24 hex chars) include `kind` (`"fused"`), `BOOST_RECIPE_VERSION` (`"v22"`), `ort.__version__`, provider/device type, source model fingerprints (size + mtime + path), `embedder_out`, `emb_channels`, `convert_size`, `hop_frames`, `extra_frame_sec`, `trim_plan` (`enc_frames`, `flow_frames`, `dec_frames`), rounded `formant_shift`, `ov_patch`, `cuda_cg`, `webgpu_cg`, `bake_p_len`, `rewrite_stft`, `promote_ct2d`, `rvc_enc_flow_im2col`, `rvc_dec_im2col`, `rmvpe_im2col`, `unroll_bigru`, `fp16`, `cpu_emb_q8`, `index_key`, `index_q`, and `index_ext_in`.
- Writes go to a temporary `.tmp` file, pass `onnx.checker.check_model(str(tmp_path))`, and commit via `os.replace()`.
- Strict LRU eviction keeps at most `BOOST_CACHE_MAX_ENTRIES = 2` derived `.onnx` files and `BOOST_INDEX_CACHE_MAX_ENTRIES = 2` shared `index_sq8_<hash>.bin` (+ `.meta.json`) files; tiny `.idxref` sidecars track `.onnx -> .bin` references so LRU eviction never deletes a `.bin` referenced by any surviving `.onnx`.
- Static `[out_samples]` dimensions on `audio_out` allow cache hits to read `out_samples` directly from session metadata without re-probing.
- Standard Mode `TensorRT-RTX` caches (`rmvpe_unet_fp16_<hash>.onnx` and `embedder_fp16_<hash>.onnx`) live under `TensorrtRtxCacheDir` (`<tempdir>/vcclient/tensorrt_rtx_cache/`) so they do not evict Boost entries.

---

## 5. UI & Session API Contract

- **`boost_mode: bool = False`**: Stored per model in `StoredModelParams` (`params.json`), `RVCSlotInfo`, and `Model` (`/api/models/{model_id}`), and carried in `SessionSnapshot` (`/api/session`, listed in `LOCKED_SESSION_FIELDS`). Placed in `.model-heading` (`Models.svelte`) right before the Advanced Settings button with its explanation shown on hover/focus via tooltip; staged while stopped and disabled while running. When connected to a macOS backend (`mlx` compute catalog or `Core Audio` host API), Boost Mode is enabled for `FCPE` F0 models and `noF0` models, and disabled with a tooltip when an F0 model uses `RMVPE` (forcing effective `boost_mode = false` in that state).
- **`Index Rate` (Plan B lifecycle)**: Remains editable in `VoiceControls.svelte` while stopped whenever `modelSettings.hasIndex` is true (preserving stored `params.json`).
  - Starting Boost Mode at `index_ratio == 0.0` skips index embedding completely (`0 ms` / `0 MB` overhead) and locks `"index_ratio"` in `SessionState.locked_fields` with `boost_index_disabled_reason = "zero_ratio"` (disabled slider tooltip while running; `PUT /api/session` rejects live changes with `409`).
  - Starting Boost Mode with `index_ratio > 0.0` on a supported index within the device memory budget embeds the SQ8 index and keeps `"index_ratio"` live-adjustable (`0.0..1.0`) while running (`boost_index_disabled_reason = null`).
  - Starting Boost Mode with `index_ratio > 0.0` on an oversized or unsupported index builds index-free Boost Mode, locks `"index_ratio"` with `boost_index_disabled_reason = "too_large" | "unsupported"`, and shows both a tooltip and an inline `role="status"` notice in `VoiceControls.svelte` directing users to Standard Mode.
  - `_build_pipeline_cache_key()` includes `bool(boost_mode and index_file is not None and index_ratio > 0.0)` so restarting after toggling between `0%` and `> 0%` rebuilds the pipeline.
- **`Formant Shift`**: Editable while stopped so Boost Mode builds exact static `FormantWarpSpec` and `dec_frames` (omitting the `+3` semitone live reserve when `formant_shift == 0.0`), and locked while starting/running (`SessionState.locked_fields` includes `"formant_shift"`; `PUT /api/session` returns `409 session_rebuild_required` with `conflicting_fields: ["formant_shift"]`).
- **Live pitch controls**: `pitch_shift` and `input_pitch_shift` remain live-adjustable during conversion.
- **Device auto-selection**: `device_selector.py` continues probing Standard Mode (`boost_mode=False`) as a conservative baseline.
