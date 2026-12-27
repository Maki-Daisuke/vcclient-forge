---
type: decision
title: "CPU Execution Provider SessionOptions & Threading Rationale"
description: "Empirical rationale across five CPU architectures, 2x2 CCD/grain-size isolation, and per-channel QUInt8 embedder dynamic quantization for configuring ONNX Runtime CPUExecutionProvider."
tags: [cpu, onnxruntime, session-options, threading, benchmark, performance]
timestamp: 2026-12-24T00:00:00Z
---

# CPU Execution Provider SessionOptions & Threading Rationale

## 1. Summary of the Decision

Forge configures `CPUExecutionProvider` sessions via `onnxruntime.SessionOptions` in `backend/vcclient/device/providers/cpu.py` (`get_default_cpu_intra_op_num_threads`, `configure_cpu_session_options`, `resolve_cpu_provider`) and applies those settings from `DeviceConfig._configure_session_options()` and `DeviceConfig.create_session()` in `backend/vcclient/device/data_types.py`:

- `resolve_cpu_provider()` returns `(["CPUExecutionProvider"], [{}])`, removing previously ignored keys from `provider_options`.
- When `self.is_cpu()` or `providers_list == ["CPUExecutionProvider"]` (covering both direct CPU selection and provider resolution to CPU), `configure_cpu_session_options(so)` sets:
  - `so.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL`
  - `so.intra_op_num_threads = max(1, min(MAX_CPU_INTRA_OP_THREADS, (os.cpu_count() or 2) // 2))` (`MAX_CPU_INTRA_OP_THREADS = 8`)
  - `session.intra_op.allow_spinning="1"` and `session.force_spinning_stop="1"` in both Standard and Boost modes. ORT stops spinning the session's workers when its last active inference returns.
- `resolve_or_build_cpu_embedder_payload()` caches per-channel asymmetric `QUInt8` dynamic quantization for constant-weight Transformer `MatMul` nodes in HuBERT/ContentVec embedders under `CpuOnnxCacheDir`, reused in Standard Mode, GPU-to-CPU fallback, and CPU Boost Mode (§5).

---

## 2. Root Cause: Ignored `provider_options` and Multi-Session Spin Contention

Previously, `resolve_cpu_provider()` placed `intra_op_num_threads: 8`, `execution_mode: ORT_PARALLEL`, and `inter_op_num_threads: 8` inside `CPUExecutionProvider`'s `provider_options` dictionary. ONNX Runtime ignores those keys in `provider_options` (`session.get_provider_options()` returns `{"CPUExecutionProvider": {}}`), leaving every CPU session at ONNX Runtime's defaults: `intra_op_num_threads=0` and `session.intra_op.allow_spinning="1"`.

Standard Mode uses separate `InferenceSession` instances for feature extraction, pitch estimation, and synthesis. Each session maintains its own intra-op thread pool. Before the overlap described in §9, all three ran sequentially. With `allow_spinning="1"` alone, worker threads from a finished stage can keep busy-spinning while subsequent stages execute, contending for the same cores:

- In our local test (`onnxruntime 1.32.0`, Ryzen 9 7950X), setting `session.use_per_session_threads` in Python did not merge thread pools across sessions (`cpu_cores_equiv` remained `15.66` cores).
- In single-session isolation on Ryzen 9 7950X, `allow_spinning="1"` was faster than `"0"` (`15.27` vs `17.19 ms` on `ContentVec`; `28.87` vs `33.60 ms` on `RVC`). The original multi-session tuning disabled spinning between stages by disabling it for the whole run. `force_spinning_stop` now lets threads spin during inference and releases them between stages in Standard Mode and between chunks in Boost Mode.

---

## 3. Five-Architecture Benchmark Evidence

Measurements used `misc/benchmark_cpu_session_options.py` (standalone Python stdlib + `numpy` + `onnxruntime`) across an 80 ms paced `intra × {s1, s0, u100}` matrix (`n=25` chunks after warmup, deterministic audio), plus follow-ups for 200 ms paced chunks (`n=16`), `ORT_PARALLEL (inter=2)`, and `session.set_denormal_as_zero="1"`.

Note on cross-host comparison: RVC model channel width differed between hosts (`768`-ch v2 on Ryzen 9 7950X and Apple M2; `256`-ch v1 on Core i7-12700H, Core Ultra 7 268V, and NVIDIA GB10). Absolute millisecond values compare settings within each host, not hardware performance across hosts.

### 80 ms Paced Results (`p50 / p99 ms`, `cpu_cores_equiv`)

| Host (CPU / OS / ORT) | Default (`i0, s1`) | `i0, s0` | `logical // 2` + `s0` | Best `s0` in Sweep |
| --- | --- | --- | --- | --- |
| **AMD Ryzen 9 7950X** (`16C/32T`, Win x64, ORT `1.32.0`) | `104.08 / 112.92` (`29.02c`) | `65.27 / 75.43` (`6.50c`) | `i16`: `64.71 / 68.84` (`5.19c`) | `i12`: `63.41 / 66.64` (`4.64c`) |
| **Intel Core i7-12700H** (`6P/12T + 8E/8T = 20T`, Win x64, ORT `1.24.4`) | `694.60 / 1095.00` (`19.45c`) | `108.90 / 120.86` (`8.16c`) | `i10`: `96.64 / 105.57` (`6.06c`) | `i6`: `95.12 / 111.38` (`4.35c`) |
| **Intel Core Ultra 7 268V** (`4P + 4 LPE = 8T`, Win x64, ORT `1.24.4`) | `868.97 / 1397.85` (`7.71c`) | `110.94 / 114.68` (`4.94c`) | `i4`: `112.15 / 123.01` (`3.06c`) | `i6`: `105.28 / 111.93` (`4.06c`) |
| **NVIDIA GB10** (`10 Cortex-X925 + 10 Cortex-A725 = 20T`, Linux `aarch64`, ORT `1.32.0`) | `1079.27 / 1204.29` (`19.43c`) | `225.61 / 624.67` (`6.59c`) | `i10`: `201.08 / 212.63` (`5.58c`) | `i10`: `201.08 / 212.63` (`5.58c`) |
| **Apple M2** (`4P + 4E = 8T`, macOS `arm64`, ORT `1.32.0`) | `126.87 / 142.39` (`4.64c`) | `120.45 / 124.79` (`3.50c`) | `i4`: `120.31 / 125.08` (`3.50c`) | `i8`: `112.08 / 117.93` (`5.75c`) |

Key observations across the five hosts:

- **Mac `intra=0` behavior**: On Apple M2, `i0` matched `i4` in both latency and CPU usage (`3.50c` with `s0`; `4.64c` vs `4.54c` with `s1`), indicating macOS ORT already chose 4 threads (P-core count) and left the 4 E-cores free. Forcing `i8, s1` reproduced the same spin contention seen on Windows and Linux (`219.31 / 293.06 ms` at 80 ms; `270.63 / 361.87 ms` at 200 ms).
- **Hybrid core tail spikes with `i0, s0`**: On NVIDIA GB10, `i0, s0` spawned across the A725 cluster and produced `p99 = 624.67 ms`, whereas `i10, s0` kept `p99 = 212.63 ms`. On Core Ultra 7 268V, `i8, s0` increased `p99` to `159.12 ms` compared to `123.01 ms` at `i4, s0` (`111.93 ms` at `i6, s0`).
- **200 ms paced follow-ups (`i0, s1` -> best-sweep `intra, s0`)**:
  - Ryzen 9 7950X: `108.15 -> 84.79 ms` (`i12`)
  - Core i7-12700H: `1094.50 -> 142.53 ms` (`i6`)
  - Core Ultra 7 268V: `1151.61 -> 166.82 ms` (`i6`)
  - NVIDIA GB10: `1426.81 -> 353.56 ms` (`i6`)
  - Apple M2: `188.68 -> 156.64 ms` (`i8`)
- **Production-path verification (Ryzen 9 7950X)**: Creating all three sessions via unmodified `DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU").create_session(...)` (`os_cpu_count=32` -> `intra_op_num_threads=16`, 80 ms paced, `n=25` after warmup, `model_39cbad9c6e1e.onnx`) measured `p50 65.85 ms` / `p99 74.92 ms` (`6.25` cores, active `provider_options={"CPUExecutionProvider": {}}`). Post-change production-path re-measurements on the other four hosts have not yet been run.

### Why `logical // 2` Approximates Fast Cores Across Topologies

Without OS-specific topology probing (§6), `os.cpu_count()` exposes only the total logical processor count, not physical core counts or P/E-core splits. Halving `logical` maps onto the intended fast-core budget across the three CPU classes measured above:

- **SMT-enabled symmetric CPUs** (e.g., Ryzen 9 7950X `16C/32T`): `logical // 2` equals the physical core count, avoiding SMT sibling contention on SIMD/matrix-heavy MLAS kernels where two hardware threads share the same execution units.
- **1:1 non-SMT hybrid CPUs** (e.g., Core Ultra 7 268V `4P + 4 LPE = 8T`, Apple M2 `4P + 4E = 8T`, NVIDIA GB10 `10 Cortex-X925 + 10 Cortex-A725 = 20T`): `logical // 2` matches the P/Big-core count, keeping intra-op work off slower E/LPE/A725 cores whose straggler barrier waits inflate `p99` tail latency.
- **Mixed SMT + hybrid CPUs** (e.g., Core i7-12700H `6P/12T + 8E/8T = 20T`): `logical // 2` (`10`, further capped to `8` in §4) avoids full-logical oversubscription across E-cores in one portable rule.

Section 7 records the trade-off for non-SMT low-core symmetric CPUs (whose thread count is halved) as well as unmeasured E-core-heavy desktop topologies.

---

## 4. Why `MAX_CPU_INTRA_OP_THREADS = 8` Caps `logical // 2`

Initial 5-architecture sweeps showed `logical // 2` tracking fast cores well without OS-specific topology detection, but subsequent profiling after progressive context trimming (`rvc_trim_patch.py`) showed that `intra=16` regressed on multi-CCD Ryzen 9 7950X (`2 × 8-core CCDs`). To separate hardware CCD topology from RVC's structural parallelism limit, a 2×2 thread/CCD factorial experiment ran on Ryzen 9 7950X (`onnxruntime 1.32.0`, Boost Mode `F0 + RMVPE`, `amitaro` 768-ch v2, `chunk = 0.08 s`, `extra = 0.50 s`):

| Thread Count & Physical Core Placement | Unpaced `p50` | `80 ms` Paced `p50 / p95` | Observation |
| --- | ---: | ---: | --- |
| **`8T` (`1 CCD`: `8 + 0` physical cores)** | **`47.04 ms`** | **`47.29 / 50.82 ms`** | Fastest single-L3 (`32 MB`) latency |
| **`8T` (OS default, unpinned)** | **`48.46 ms`** | **`48.45 / 53.22 ms`** | OS scheduler keeps `<= 8T` within one CCD automatically |
| `8T` (`2 CCDs`: `4 + 4` physical cores) | `57.09 ms` | `56.64 / 57.71 ms` | `+9.4–10.1 ms` cross-CCD Infinity Fabric barrier penalty at equal thread count |
| `16T` (`2 CCDs`: `8 + 8` physical cores) | `64.41 ms` | `60.28 / 63.73 ms` | `+3.6–7.3 ms` slower than `8T` even when both span 2 CCDs |

Two independent ceilings converge at `8`:

1. **Structural `batch=1` operator grain-size saturation**: With progressive context trimming, the pipeline executes `1,031–1,372` sequential operators in `~47 ms` (`~34 µs` per node on average) at fixed `batch=1` with narrow parallel dimensions (`ContentVec`: `31` frames × `768` dims = `6–12` MLAS tiles; `RVC TextEncoder`: `2` heads, `192` channels; trimmed `HiFi-GAN`: `14–16` frames, `32–64` channels in later upsampling blocks). Beyond `8` threads, per-thread work slices shrink to single-digit microseconds and per-node barrier synchronization outweighs compute reduction. On **NVIDIA GB10** (`10` homogeneous Cortex-X925 cores sharing one L3), `i8` (`201.87 / 211.16 ms`, `4.89c`) and `i10` (`201.08 / 212.63 ms`, `5.58c`) differed by `0.39%` (`+0.79 ms`) at `p50` while `i8` lowered `p99` (`-1.47 ms`) and CPU core usage (`-0.69c`).
2. **Client CPU single-L3 / P-core cluster ceiling**: AMD Zen 2/3/4/5 CCDs group at most `8` physical cores per L3 cache, and Intel Core / Core Ultra client lineups expose at most `8` P-cores (`4, 6, 8`). Capping `logical // 2` at `8` avoids cross-CCD spills on multi-CCD Ryzen (`80 ms` paced Boost on 7950X: `F0+RMVPE` `extra=0.50 s` `68.28 / 72.53 ms` at `15.82c` -> `54.99 / 60.39 ms` at `7.63c`; `noF0` `49.22 / 51.81 ms` at `14.83c` -> `38.42 / 42.50 ms` at `6.19c`; `F0+RMVPE` `extra=2.0 s` `116.90 / 122.74 -> 100.81 / 113.58 ms`; Standard Mode `F0+RMVPE` `64.33 / 67.44 ms` at `6.27c` -> `59.40 / 64.48 ms` at `3.57c`) and reduces E-core spillover on hybrid Intel (`Core i7-12700H`: `i10` `96.64 / 105.57 ms` at `6.06c` -> `i8` `95.42 / 102.92 ms` at `5.59c`), while leaving `Core Ultra 7 268V` (`i4`) and `Apple M2` (`i4`) unchanged.

---

## 5. Precision Optimization on CPU: Why `QUInt8` (Not `FP16`) Accelerates Embedders

On `CPUExecutionProvider`, `resolve_or_build_cpu_embedder_payload()` in `backend/vcclient/device/providers/cpu.py` dynamically quantizes constant-weight (`input[1]` is a 2D+ `FLOAT` initializer) Transformer `MatMul` nodes in HuBERT/ContentVec embedders (`contentvec-f.onnx`, `rinna_hubert_base-f.onnx`) to per-channel asymmetric `QUInt8` (`_quantize_matmul_per_channel_quint8()`).

### 5.1 Why `FP16` Regresses While `QUInt8` Accelerates CPU `MatMul`

- **Why selective `FP16` (`fp16_patch.py`) was rejected on x86-64 `CPUExecutionProvider`**: Slowed Boost Mode `1.6–1.8x` on Ryzen 9 7950X (`F0+RMVPE` `57.99 -> 91.05 ms`; `noF0` `49.69 -> 87.47 ms` unpaced) because `CPUExecutionProvider` lacks x86-64 FP16 `Conv`/`Gemm`/`LeakyRelu` kernels, inserting `342–356` `Cast` nodes, dropping `FusedConv` fusions (`44 -> 7`), and decomposing `LeakyRelu` into `Where` (`26–33 ms`).
- **Why per-channel `QUInt8` `MatMulInteger` accelerates CPU embedders**:
  - **Native integer SIMD dispatch via MLAS**: ONNX Runtime's MLAS (`QGemm`) dispatches 8-bit integer dot-product kernels via runtime CPUID detection (`AVX-512 VNNI` / `AVX-VNNI` `VPDPBUSD`, or `AVX2` fallback on x86-64; `ARM NEON` `UDOT`/`SDOT` on ARM64), executing quantized `MatMulInteger` natively without falling back to FP32 kernels.
  - **Weight bandwidth and cache footprint reduction**: Storing Transformer `MatMul` weights as 8-bit integers reduces each quantized weight tensor by ~4× and cuts total embedder size from `378.6` to `122.45 MB`, improving L2/L3 cache residency for `batch=1` 12-layer Transformer `MatMul` execution.
  - **Selective scope boundary**: Only constant-weight Transformer `MatMul` nodes in embedders are quantized; `feature_extractor` CNN layers, `InstanceNormalization`, pitch estimators (`RMVPE` / `FCPE`), and `RVC` HiFi-GAN synthesis remain in `FLOAT32`.

### 5.2 Pure ONNX/NumPy Graph Rewrite & Shared Cache

- **Why pure `onnx` + `numpy` instead of `onnxruntime.quantization.quantize_dynamic`**: On Windows `standard` builds (`onnxruntime-directml 1.24.4`), importing `onnxruntime.quantization` transitively executes `onnxruntime.tools` -> `onnxruntime.tools.pytorch_export_helpers` -> `import torch`, pulling PyTorch into runtime inference processes (and failing `test_onnx_exporter.py`'s `assert "torch" not in sys.modules` check). Replacing it with a direct `onnx` + `numpy` graph rewrite (`DynamicQuantizeLinear` deduplicated per shared activation + `MatMulInteger` + `Cast` + two `Mul` nodes, clearing stale `value_info` entries so ORT re-infers types and fuses `LayerNormalization`) eliminates the `onnxruntime.quantization` / `torch` import chain on both `onnxruntime-directml 1.24.4` and `onnxruntime 1.32.0` while avoiding `quantize_dynamic`'s pre-processing warning and temporary directory round-trip.
- **Shared cache & scope**: Derived files are stored under `<tempdir>/vcclient/cpu_onnx_cache/embedder_quint8_<hash>.onnx` (`CpuOnnxCacheDir`, `CPU_EMBEDDER_QUANT_VERSION = "v2"`, LRU `CPU_EMBEDDER_CACHE_MAX_ENTRIES = 2`), keeping canonical `.onnx` assets in `modules/` untouched FP32. `feature_extractor` CNN layers, `InstanceNormalization`, pitch estimators (`RMVPE` / `FCPE`), and `RVC` synthesis remain in `FLOAT32`. The same cache is reused across Standard Mode (`DeviceConfig.create_session(..., patch_type="embedder")`, including GPU-to-CPU fallback) and CPU Boost Mode (`_build_boost_fused_file(..., apply_cpu_embedder_quant=True)`, introduced in `BOOST_RECIPE_VERSION = "v11"`, currently `"v12"`).

### 5.3 Build Time, Latency & Fidelity Measurements

- **Compatibility, build time & standalone latency** (Ryzen 9 7950X, `intra=8`, `allow_spinning="1"`, voiced `10,080`-sample `jvs003.wav` window, `378.6 -> 122.45 MB`):
  - **Build time**: Pure ONNX/NumPy quantization takes `0.76–0.82 s` once per embedder, compared with `4.79–9.00 s` for `onnxruntime.quantization.quantize_dynamic`.
  - **`onnxruntime 1.32.0`** (same-run comparison): `contentvec-f.onnx` `ref=23.38 ms` -> `pure=18.98 ms` (`quantize_dynamic=20.43 ms`), `cos=[0.996683, 0.994213]` (`quantize_dynamic=[0.996612, 0.989702]`); `rinna_hubert_base-f.onnx` `ref=25.23 ms` -> `pure=19.87 ms` (`quantize_dynamic=20.30 ms`), `cos=[0.995610, 0.997590]` (`quantize_dynamic=[0.995610, 0.997588]`). Neither `torch` nor `onnxruntime.quantization` is imported.
  - **`onnxruntime-directml 1.24.4`** (Windows `standard` edition): `contentvec-f.onnx` `ref=21.05 ms` -> `pure=15.44 ms`, `cos=[0.996613, 0.990985]`; `rinna_hubert_base-f.onnx` `ref=21.24 ms` -> `pure=15.36 ms`, `cos=[0.995610, 0.997577]`. Neither `torch` nor `onnxruntime.quantization` is imported.
- **Prior `v1` (`quantize_dynamic`) feature, FAISS & audio fidelity baseline** (same per-channel asymmetric `QUInt8` math; not re-run across the full corpus for `v2`):
  - Across `jvs001`–`jvs003.wav` (`848` active 50-fps frames), `per_channel=True` avoids the accuracy drop seen with `per_channel=False` (`0.8758` single-window cosine), yielding raw feature cosine `mean 0.9854–0.9928` (`p50 0.9906–0.9971`). FAISS top-1 exact ID agreement was `61.91%` (`525/848`, `ContentVec unit12` + `つくよみちゃん`), `82.90%` (`703/848`, `ContentVec units9` + `Iroha`), and `84.91%` (`720/848`, `rinna_hubert unit12` + `minagi`), with `0.5`-blended feature cosine `mean 0.9624–0.9803` (`p50 0.9958–0.9991`).
  - End-to-end streaming `RVCPipeline` (`chunk = 0.08 s`, `extra = 0.50 s`, `jvs003.wav`, `intra=8`) reduced `80 ms` paced `p50` by `-4.16` to `-5.14 ms` across all 6 tested scenarios (`amitaro` `RMVPE` Boost `55.09 -> 50.30 ms`, `minagi` `rinna+FCPE` Boost `46.18 -> 41.50 ms`, `minagi` `rinna+FCPE` Standard `idx=0.6` `101.64 -> 97.48 ms`, `Iroha` `v1` Boost `53.49 -> 48.85 ms`, `Iroha` `v1` Standard `idx=0.5` `109.29 -> 104.15 ms`, `SARASARA` `noF0` Boost `39.38 -> 34.47 ms`).
  - Deterministic RNG-zeroed error was `LSD = 2.015 dB` / `MelCos = 0.996478` (`amitaro` `RMVPE`) and `LSD = 1.908 dB` / `MelCos = 0.993957` (`minagi` `rinna+FCPE`). On `noF0` models where pitch derives solely from ContentVec features, larger F0 variation appeared (`SARASARA`: `p50 = 29.64 cent`, `p95 = 107.34 cent`, `MelCos = 0.938603`). Subjective listening comparisons across all 6 scenarios showed no perceptible degradation.

---

## 6. Why Threading & Runtime Alternatives Were Rejected

- **`session.intra_op.spin_duration_us="100"`**:
  - Binary inspection of `onnxruntime-directml 1.24.4` (locked for Windows `standard` editions) confirmed `spin_duration_us` is absent and ignored; results stayed near `s1` (`822.06 ms` at `i0` and `887.04 ms` at `i8` on Core Ultra 7 268V; `792.79 ms` at `i0` and `637.92 ms` at `i12` on Core i7-12700H).
  - Even on `onnxruntime 1.32.0`, `u100` was slower than `s0` on Ryzen 9 7950X at 200 ms (`95.49` vs `84.79 ms`), on NVIDIA GB10 (`727.22` vs `353.56 ms` at 200 ms; `426.29–586.95 ms` at `intra >= 12` and `729.21 ms` at `i0` at 80 ms), and on Apple M2 at `i8` (`116.44 / 134.68 ms` vs `112.08 / 117.93 ms`).
- **`ORT_PARALLEL` (`inter=2`)**: Slower than `ORT_SEQUENTIAL` on all five hosts (`+9.15 ms` on Ryzen 9 7950X, `+20.82 ms` on Core i7-12700H, `+14.47 ms` on Core Ultra 7 268V, `2.91x` on NVIDIA GB10, `+29.49 ms` on Apple M2).
- **`session.set_denormal_as_zero="1"`**: No meaningful improvement across the five hosts (`+7.24 ms` on 7950X, `-0.44 ms` on i7-12700H, `+4.75 ms` on 268V, `2.80x` on GB10, `+1.77 ms` on M2).
- **OS-specific `fast_physical_cores` detection and host-specific caps**: ONNX Runtime's Python API (`get_ep_devices()`, `capi._pybind_state`) exposes only the CPU description string, not core counts or P/E topology. A host-specific cap such as `10` reflects a single machine (GB10) rather than a general property, whereas `MAX_CPU_INTRA_OP_THREADS = 8` reflects both RVC's `batch=1` operator grain-size saturation and the single-L3 / P-core cluster ceiling across client CPUs (§4) without per-OS `ctypes` / `sysctl` / `/sys` detection code.
- **Shared global spinning thread pool in Standard Mode (`set_global_thread_pool_sizes(8, 1)` + `so.use_per_session_threads = False`)**: Reduced Standard Mode `F0+RMVPE` `80 ms` paced latency on Ryzen 9 7950X from `59.40 / 64.48 ms` (`3.57c`) to `51.88 / 57.53 ms`, but kept worker threads spinning at `7.49c`, reducing CPU headroom for concurrent applications. `force_spinning_stop` applies to the per-session pools.
- **Manual `session.intra_op_thread_affinities` pinning**: Pinning 8 threads to specific logical processors degraded `noF0` `80 ms` paced `p95` from `42.50` to `59.24 ms` due to collisions with other OS threads, whereas unpinned `intra=8` stayed within 1 CCD via the OS scheduler (`48.45` vs `47.29 ms`).
- **Manual UI thread-count setting**: Omitted to avoid adding configuration burden when a single automatic rule stays near the best swept `s0` value on all five tested hosts.

---

## 7. Known Trade-Offs and Re-Evaluation Triggers

- **Non-SMT low-core symmetric CPUs** (e.g., 4C/4T N100 or 6C/6T desktops such as AMD Ryzen 5 3500): `logical // 2` halves available threads (`2` or `3`), reducing throughput. On an observed AMD Ryzen 5 3500 (`6C/6T`), `intra_op_num_threads = 5` outperformed the default `3`, but because these processors are already below practical real-time CPU RVC targets, the `min(8, logical // 2)` rule is kept unchanged rather than adding OS-specific topology probing.
- **Unmeasured CPU topologies**: E-core-heavy Intel desktops (e.g., Core i9-14900K, Core Ultra 9 285K) and high-core-count workstations (32+ physical cores) have not been measured. If oversubscription or E-core straggling appears on such hardware, `get_default_cpu_intra_op_num_threads()` isolates any future adjustment to one function.
- **Non-VNNI x86-64 CPUs**: `QUInt8` embedder speedups (§5.3) were measured on an `AVX-512 VNNI` Ryzen 9 7950X. Older non-VNNI `AVX2`-only CPUs have not been measured and may see smaller gains where `DynamicQuantizeLinear` overhead competes with weight-bandwidth savings.
- **CPU load and tail latency**: In a paced Windows test on Ryzen 9 7950X (ORT 1.32.0, amitaro, 80 ms chunks, 500 ms Extra, no Index), pairing both options lowered Standard RMVPE median conversion time from 62.82 to 54.69 ms while raising average process CPU use from 4.11 to 5.06 core equivalents. Boost RMVPE stayed around 50 ms and fell from 7.22 to 5.03 core equivalents. The measurements cover pipeline execution and exclude audio I/O. The five-architecture thread-count sweep above used the previous spinning policy.

## 8. CPU FCPE Preprocessing

CPU FCPE uses the existing FP32 STFT-to-Conv1D rewrite. Standard Mode caches a derived FCPE file in `CpuOnnxCacheDir/fcpe`, keyed by the source file and rewrite recipe. CPU Boost applies the rewrite during graph fusion and includes it in the fused cache key. CPU RMVPE keeps the native STFT and its existing input alignment.

On a Ryzen 9 7950X with eight intra-op threads and 10,080 input samples, FCPE median latency fell from 5.81 to 3.36 ms on ORT 1.32.0 and from 3.57 to 2.67 ms on ORT DirectML 1.24.4's CPU EP. In a paced Standard Mode test with 80 ms chunks and 500 ms Extra on the latter runtime, pipeline p50/p95 went from 43.9/50.0 to 43.5/46.8 ms. RMVPE improved at eight threads, while at two threads and 4,960 samples it went from 15.12 to 17.35 ms on ORT 1.32.0.

## 9. Parallel Pitch Estimation in Standard Mode

When the selected device is CPU and the Standard Mode model uses F0, `RVCPipeline` starts pitch estimation on one reusable worker. The conversion thread extracts features, applies the optional FAISS index, and upsamples the features before collecting the F0 result for synthesis. Both branches read the same chunk's audio window. If the feature path fails, it waits for pitch estimation to finish before allowing the audio buffer to be reused. Stopping conversion joins the conversion thread and releases the pitch worker. A cached pipeline can create a new worker on the next run.

The CPU sessions keep their existing intra-op thread settings. Boost Mode, models without F0, and other selected devices keep their existing dispatch. Overlap can increase CPU usage even when it reduces conversion time.

On Windows with a Ryzen 9 7950X and ORT 1.24.4, at 80 ms chunks and 500 ms Extra, the amitaro model with RMVPE went from 59.36/66.07 ms to 52.52/58.50 ms (p50/p95) and from 5.68 to 6.94 CPU core equivalents. FCPE went from 43.56/45.87 ms to 43.31/50.17 ms and from 4.19 to 4.62 core equivalents. These measurements cover 64 chunks per condition and exclude audio I/O. The two paths produced identical pitch history in this test.
