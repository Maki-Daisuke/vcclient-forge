---
type: decision
title: "CPU Execution Provider SessionOptions & Threading Rationale"
description: "Empirical rationale across five CPU architectures for configuring ONNX Runtime CPU SessionOptions (ORT_SEQUENTIAL, allow_spinning=0, and logical_cores // 2 intra-op threads) and moving settings out of ignored provider_options."
tags: [cpu, onnxruntime, session-options, threading, benchmark, performance]
timestamp: 2026-12-22T00:00:00Z
---

# CPU Execution Provider SessionOptions & Threading Rationale

## 1. Summary of the Decision

Forge configures `CPUExecutionProvider` sessions via `onnxruntime.SessionOptions` in `backend/vcclient/device/providers/cpu.py` (`get_default_cpu_intra_op_num_threads`, `configure_cpu_session_options`, `resolve_cpu_provider`) and applies those settings from `DeviceConfig._configure_session_options()` and `DeviceConfig.create_session()` in `backend/vcclient/device/data_types.py`:

- `resolve_cpu_provider()` returns `(["CPUExecutionProvider"], [{}])`, removing previously ignored keys from `provider_options`.
- When `self.is_cpu()` or `providers_list == ["CPUExecutionProvider"]` (covering both direct CPU selection and GPU/NPU fallback to CPU), `configure_cpu_session_options(so)` sets:
  - `so.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL`
  - `so.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)`
  - `so.add_session_config_entry("session.intra_op.allow_spinning", "0")`

---

## 2. Root Cause: Ignored `provider_options` and Multi-Session Spin Contention

Previously, `resolve_cpu_provider()` placed `intra_op_num_threads: 8`, `execution_mode: ORT_PARALLEL`, and `inter_op_num_threads: 8` inside `CPUExecutionProvider`'s `provider_options` dictionary. ONNX Runtime ignores those keys in `provider_options` (`session.get_provider_options()` returns `{"CPUExecutionProvider": {}}`), leaving every CPU session at ONNX Runtime's defaults: `intra_op_num_threads=0` and `session.intra_op.allow_spinning="1"`.

Because Forge runs three separate `InferenceSession` instances sequentially per chunk (`ContentVec` -> `RMVPE` -> `RVC`), each session maintains its own intra-op thread pool. With `allow_spinning="1"`, worker threads from a finished stage keep busy-spinning while subsequent stages execute, contending for the same cores:

- In our local test (`onnxruntime 1.32.0`, Ryzen 9 7950X), setting `session.use_per_session_threads` in Python did not merge thread pools across sessions (`cpu_cores_equiv` remained `15.66` cores).
- In single-session isolation on Ryzen 9 7950X, `allow_spinning="1"` was faster than `"0"` (`15.27` vs `17.19 ms` on `ContentVec`; `28.87` vs `33.60 ms` on `RVC`). Setting `allow_spinning="0"` is therefore a decision specifically for Forge's current multi-session sequential pipeline, not a general claim that spinning is slower for single-session execution.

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

---

## 4. Why Alternatives Were Rejected

- **`session.intra_op.spin_duration_us="100"`**:
  - Binary inspection of `onnxruntime-directml 1.24.4` (locked for Windows `standard` editions) confirmed `spin_duration_us` is absent and ignored; results stayed near `s1` (`822.06 ms` at `i0` and `887.04 ms` at `i8` on Core Ultra 7 268V; `792.79 ms` at `i0` and `637.92 ms` at `i12` on Core i7-12700H).
  - Even on `onnxruntime 1.32.0`, `u100` was slower than `s0` on Ryzen 9 7950X at 200 ms (`95.49` vs `84.79 ms`), on NVIDIA GB10 (`727.22` vs `353.56 ms` at 200 ms; `426.29–586.95 ms` at `intra >= 12` and `729.21 ms` at `i0` at 80 ms), and on Apple M2 at `i8` (`116.44 / 134.68 ms` vs `112.08 / 117.93 ms`).
- **`ORT_PARALLEL` (`inter=2`)**: Slower than `ORT_SEQUENTIAL` on all five hosts (`+9.15 ms` on Ryzen 9 7950X, `+20.82 ms` on Core i7-12700H, `+14.47 ms` on Core Ultra 7 268V, `2.91x` on NVIDIA GB10, `+29.49 ms` on Apple M2).
- **`session.set_denormal_as_zero="1"`**: No meaningful improvement across the five hosts (`+7.24 ms` on 7950X, `-0.44 ms` on i7-12700H, `+4.75 ms` on 268V, `2.80x` on GB10, `+1.77 ms` on M2).
- **OS-specific `fast_physical_cores` detection and hardcoded thread caps**: ONNX Runtime's Python API (`get_ep_devices()`, `capi._pybind_state`) exposes only the CPU description string, not core counts or P/E topology. A hardcoded cap such as `10` reflects a single host (GB10) rather than a general property. Across the five tested hosts, `max(1, (os.cpu_count() or 2) // 2)` matched `fast_physical_cores` on four hosts (`16, 4, 10, 4`) and stayed within `1.52 ms` `p50` (with lower `p99`: `105.57` vs `111.38 ms`) on Core i7-12700H (`i10` vs `i6`), avoiding per-OS `ctypes` / `sysctl` / `/sys` detection code.
- **Manual UI thread-count setting**: Omitted to avoid adding configuration burden when a single automatic rule stays within `0–8.2 ms` of the best swept `s0` value on all five tested hosts.

---

## 5. Known Trade-Offs and Re-Evaluation Triggers

- **Non-SMT low-core symmetric CPUs** (e.g., 4C/4T N100 or older 6C/6T desktops): `logical // 2` halves available threads (`2` or `3`), which would reduce throughput. These processors are already below practical real-time CPU RVC budgets and are outside target CPU hardware.
- **Unmeasured CPU topologies**: E-core-heavy Intel desktops (e.g., Core i9-14900K, Core Ultra 9 285K) and high-core-count workstations (32+ physical cores) have not been measured. If oversubscription or E-core straggling appears on such hardware, `get_default_cpu_intra_op_num_threads()` isolates any future adjustment to one function.
- **Single-session fused Boost Mode**: Because `allow_spinning="1"` was faster in single-session isolation (§2), [`configure_cpu_session_options()`](../backend/vcclient/device/providers/cpu.py) now accepts `allow_spinning: bool = False` and [`DeviceConfig._configure_session_options()`](../backend/vcclient/device/data_types.py) sets `allow_spinning=True` only for `patch_type == "rvc_boost_fused"`. Standard multi-session CPU execution remains at `allow_spinning="0"`. See [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md).
