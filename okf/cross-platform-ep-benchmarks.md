---
type: research
title: "Cross-Platform Execution Provider Benchmarks"
description: "Unified 80 ms paced VoiceChanger.convert_chunk() benchmark matrix across Windows, Linux, and macOS execution providers with Boost Mode OFF/ON and RMVPE/FCPE."
tags:
  [
    benchmark,
    performance,
    onnxruntime,
    boost-mode,
    tensorrt-rtx,
    cuda,
    directml,
    openvino,
    webgpu,
    mlx,
    cpu,
  ]
timestamp: 2026-12-27T00:00:00Z
---

# Cross-Platform Execution Provider Benchmarks

## 1. Measurement Conditions

All rows in Section 3 target the same end-to-end `VoiceChanger.convert_chunk()` pipeline conditions (including `48 kHz` input/output resampling):

- **Model**: Amitaro (`amitaro_v2_40k_e100_float.onnx`, RVC v2, `40 kHz`, F0, `768`-ch `ContentVec`; [model repository](https://huggingface.co/wok000/vcclient_model/tree/c46962577db8cf3fba2b3fc3526af98eb6611840/rvc_v2_alpha/amitaro), [direct ONNX download](https://huggingface.co/wok000/vcclient_model/resolve/c46962577db8cf3fba2b3fc3526af98eb6611840/rvc_v2_alpha/amitaro/amitaro_v2_40k_e100_float.onnx); voice material terms: [Amitaro's Voice Material Workshop](https://amitaro.net/voice/faq/#index_id6))
- **Chunk / Extra**: `chunk_sec = 0.08` (`80 ms`, `3,840` samples at `48 kHz`), `extra_frame_sec = 0.31` (`310 ms`)
- **I/O Sample Rate**: `48 kHz` input and `48 kHz` output (monitor disabled)
- **Voice Controls**: `index_ratio = 0%` (no `.index`), `formant_shift = 0.0`, `pitch_shift = 0`, `input_pitch_shift = 0`
- **Preprocessing**: `RNNoise = OFF`, `Noise Gate = OFF` (`-100 dB`), `HPF / LPF = OFF`
- **Pacing & Isolation**: Real-time `80 ms` paced interval; `10` warmup chunks followed by `60` measured chunks per `(device, Boost, pitch)` arm, each executed in a fresh subprocess
- **Clock Policy**: Because `80 ms` paced bursts leave fast NVIDIA GPUs idle between chunks and cause the driver to drop into `P5`/`P8` low-power states (downclocking both core and VRAM), NVIDIA GPU hosts lock GPU core clocks (`nvidia-smi -lgc`) and—where supported by discrete VRAM—memory clocks (`nvidia-smi -lmc`) prior to measurement (see [`docs/en/tips.md`](../docs/en/tips.md#prevent-nvidia-gpu-and-vram-downclocking)), with exact locked clock settings recorded in Section 4. Non-NVIDIA hosts use default OS/driver power management unless noted in Section 4.
- **Metric**: Reported values are **`p50 / p95 ms`** per chunk (`p95 < 80 ms` is the hard chunk-deadline threshold before buffer underruns accumulate, excluding audio device I/O buffering).

## 2. Reproduction

Run [`misc/benchmark_devices_80ms.py`](../misc/benchmark_devices_80ms.py) from the repository root with `--no-sync` so installed extras (`nvidia` or `standard`) are preserved:

```bash
# Check detected devices and installed ORT / EP package versions
uv run --project backend --no-sync python misc/benchmark_devices_80ms.py --list-devices

# Run all detected devices (Boost OFF/ON x RMVPE/FCPE) and print a Markdown table
uv run --project backend --no-sync python misc/benchmark_devices_80ms.py \
  --machine-label "Host CPU + GPU (OS)"
```

Asset handling:

- Missing RVC runtime modules (`contentvec-f.onnx`, `rinna_hubert_base-f.onnx`, `rmvpe_20231006.onnx`, `fcpe.onnx`) are downloaded into `modules/` via `download_rvc_modules()`.
- If Amitaro is not already in `model_dir/`, `amitaro_v2_40k_e100_float.onnx` is downloaded and SHA-256 verified into `tmp_dir/benchmarks/models/` from the URL recorded in [`frontend/src/lib/sample-models.json`](../frontend/src/lib/sample-models.json) (`Amitaro_o`).
- Input audio uses local `misc/context-study/audio/jvs002.wav` + `jvs003.wav` when both files are present, and otherwise uses a deterministic voiced multi-harmonic synthetic waveform. Pass `--audio <wav...>` for explicit speech clips or `--synthetic-audio` to select the synthetic waveform directly.

### JVS vs. Synthetic Audio Sanity Check

Back-to-back comparison on Windows 11 (`AMD Ryzen 9 7950X`, `RTX 4090`, `onnxruntime-gpu 1.32.0`, `chunk = 80 ms`, `extra = 310 ms`, `48 kHz`, `10` warmup + `30` paced chunks, `RMVPE`; run with unlocked NVIDIA clocks as a relative A/B check, not representative of locked-clock RTX 4090 throughput):

| Device   | Boost Mode | `jvs002+jvs003` (`p50 / p95 ms`) | Synthetic (`p50 / p95 ms`) |
| -------- | ---------- | -------------------------------: | -------------------------: |
| `cuda:0` | OFF        |                  `30.65 / 37.32` |            `32.46 / 44.48` |
| `cuda:0` | ON         |                    `8.67 / 9.16` |              `8.61 / 9.17` |
| `cpu`    | OFF        |                  `65.89 / 68.38` |            `65.83 / 67.17` |
| `cpu`    | ON         |                  `71.22 / 73.49` |            `67.93 / 72.25` |

Because `Noise Gate`, `RNNoise`, and `Index` retrieval are disabled and shapes are static, JVS speech and the synthetic waveform produced comparable latencies within normal run-to-run variation.

## 3. Benchmark Matrix (`p50 / p95 ms`)

| Machine / OS                                                | EP             | Boost OFF (RMVPE) | Boost OFF (FCPE) | Boost ON (RMVPE) | Boost ON (FCPE) |
| ----------------------------------------------------------- | -------------- | ----------------: | ---------------: | ---------------: | --------------: |
| AMD Ryzen 9 7950X + NVIDIA RTX 4090 (Win11)                 | TensorRT-RTX   |       10.6 / 13.6 |        6.5 / 7.1 |        6.2 / 6.6 |       4.1 / 4.5 |
|                                                             | CUDA           |       28.3 / 35.4 |      20.3 / 27.2 |        8.9 / 9.6 |       6.9 / 7.4 |
|                                                             | DirectML       |       23.1 / 24.1 |      20.1 / 21.1 |        6.6 / 7.0 |       5.2 / 5.6 |
| AMD Ryzen 9 7950X (Win11)                                   | CPU            |       41.3 / 47.2 |      37.8 / 41.9 |      40.2 / 44.5 |     34.9 / 39.7 |
| Intel Core Ultra 7 268V + Intel Arc 140V iGPU (Win11)       | OpenVINO (GPU) |       34.6 / 36.9 |      28.4 / 30.8 |      18.6 / 19.9 |     14.7 / 16.1 |
|                                                             | DirectML       |       87.7 / 90.2 |      51.9 / 54.6 |      20.2 / 21.8 |     16.8 / 18.1 |
| Intel Core Ultra 7 268V (Win11)                             | OpenVINO (CPU) |       65.2 / 71.7 |      62.0 / 70.7 |      59.5 / 66.4 |     55.3 / 59.0 |
|                                                             | CPU            |       88.1 / 93.0 |     91.3 / 103.1 |      92.9 / 98.6 |     88.9 / 93.6 |
| Intel Core i7-12700H + NVIDIA RTX 3050 Laptop (Win11, dGPU) | TensorRT-RTX   |       19.1 / 22.4 |      15.8 / 17.2 |      12.2 / 13.4 |      9.8 / 11.3 |
|                                                             | CUDA           |       42.2 / 46.0 |      31.0 / 35.0 |      22.8 / 23.6 |     18.2 / 19.1 |
|                                                             | DirectML       |       45.4 / 49.0 |      38.0 / 40.6 |      25.8 / 27.0 |     18.7 / 19.8 |
| Intel Core i7-12700H + Intel Iris Xe Graphics (Win11, iGPU) | OpenVINO (GPU) |     132.7 / 239.2 |    106.1 / 107.7 |      69.0 / 70.7 |     51.8 / 54.1 |
|                                                             | DirectML       |     172.6 / 178.4 |    108.6 / 109.8 |    109.8 / 112.9 |     93.3 / 95.0 |
| Intel Core i7-12700H (Win11)                                | OpenVINO (CPU) |       57.6 / 76.5 |      58.2 / 77.3 |      53.8 / 73.5 |     55.3 / 68.5 |
|                                                             | CPU            |       71.1 / 79.8 |      70.9 / 78.7 |      74.5 / 84.0 |     68.3 / 82.6 |
| AMD Ryzen 5 3500 + AMD Radeon RX 9060 XT (Ubuntu 26.04)     | WebGPU         |       72.5 / 73.2 |      47.8 / 67.6 |      53.3 / 78.3 |     37.9 / 54.1 |
| AMD Ryzen 5 3500 (Ubuntu 26.04)                             | CPU            |      89.5 / 103.4 |     89.5 / 105.3 |     97.1 / 112.4 |    88.0 / 103.5 |
| DGX Spark (GB10) (Ubuntu 24.04)                             | TensorRT-RTX   |         7.4 / 7.5 |        6.0 / 6.2 |        5.6 / 5.8 |       4.1 / 4.2 |
|                                                             | CUDA           |       23.9 / 24.2 |      14.8 / 14.9 |      10.6 / 10.7 |       7.2 / 7.4 |
|                                                             | WebGPU         |       59.4 / 61.0 |      35.3 / 36.9 |      33.1 / 34.0 |     22.6 / 23.3 |
| DGX Spark (Grace CPU) (Ubuntu 24.04)                        | CPU            |       42.9 / 43.3 |      41.4 / 41.7 |      42.4 / 42.8 |     35.1 / 35.4 |
| Apple MacBook Air 2022 (Apple M2, macOS)                    | MLX            |       68.9 / 83.5 |      63.8 / 85.6 |      45.9 / 55.9 |     47.1 / 59.1 |
|                                                             | CPU            |       87.2 / 90.3 |      79.3 / 84.2 |      87.4 / 92.0 |     74.8 / 91.3 |

Notes:

- **`nvidia` vs. `standard` packages on Windows**: `TensorRT-RTX` and `CUDA` require the `nvidia` package (`onnxruntime-gpu`), while `DirectML` uses the `standard` package (`onnxruntime-directml`). Record which package produced each `CPU` row in Section 4, because ORT version differences affect `CPUExecutionProvider` latency.
- **Intel Core i7-12700H blocks**: The `RTX 3050 Laptop` (dGPU), `Iris Xe Graphics` (iGPU), and `Intel Core i7-12700H` CPU rows are from the same laptop, split into three blocks for readability.
- **Related documents**: [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md), [CPU Execution Provider SessionOptions & Threading Rationale](./cpu-session-options-and-threading-rationale.md), and [OpenVINO CPU Graph Experiments](./openvino-cpu-graph-experiments.md).

## 4. Per-Host Runtime & Environment Metadata

| Host                                                    | OS           | Package / ORT & EP Versions                                                                                                                                                                  | Audio Source    | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ------------------------------------------------------- | ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| AMD Ryzen 9 7950X + NVIDIA RTX 4090                     | Win11        | `nvidia`: `onnxruntime-gpu 1.32.0`, `onnxruntime-ep-nv-tensorrt-rtx-cu13 0.5.0`, `onnxruntime-ep-openvino 1.9.0`; `standard`: `onnxruntime-directml 1.24.4`, `onnxruntime-ep-openvino 1.9.0` | `jvs002+jvs003` | Driver `621.47`; `nvidia-smi` reported `P0`, `2520 MHz` core (`max 3105 MHz`) / `10501 MHz` VRAM (`max 10501 MHz`); all 20 arms had `over=0, missed=0`. `CPU` row uses `nvidia` (`1.32.0`); `standard` (`1.24.4`) `CPU` measured `42.1 / 45.9` (OFF RMVPE), `39.6 / 46.8` (OFF FCPE), `40.2 / 48.4` (ON RMVPE), `36.6 / 44.1` (ON FCPE) ms.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Intel Core Ultra 7 268V + Intel Arc 140V iGPU           | Win11        | `standard`: `onnxruntime-directml 1.24.4`, `onnxruntime-ep-openvino 1.9.0`                                                                                                                   | `jvs002+jvs003` | Windows 11 (`10.0.26300`); Intel Graphics driver `32.0.101.8425` (`Arc 140V`, `16 GB` shared, bundled OpenVINO `2026.5.1`), AC power with default OS/driver power management; `Core Ultra 7 268V` (`8C/8T`, `intra_op_num_threads = 4` on `CPU`; static `U8`/`S8` QDQ with `LATENCY`, `NUM_STREAMS=1` on `OpenVINO (CPU)`). All `OpenVINO (GPU)` arms had `over=0, missed=0`; `DirectML` Boost OFF `RMVPE` had `over=60, missed=60` (other 3 `DirectML` arms `over=0, missed=0`); `OpenVINO (CPU)` Boost OFF `FCPE` had `over=1, missed=2` (other 3 `OpenVINO (CPU)` arms `over=0, missed=0`); all 4 `CPU` arms had `over=60, missed=60`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Intel Core i7-12700H + NVIDIA RTX 3050 Laptop / Iris Xe | Win11        | `nvidia`: `onnxruntime-gpu 1.32.0`, `onnxruntime-ep-nv-tensorrt-rtx-cu13 0.5.0`, `onnxruntime-ep-openvino 1.9.0`; `standard`: `onnxruntime-directml 1.24.4`, `onnxruntime-ep-openvino 1.9.0` | `jvs002+jvs003` | Windows 11 Pro (`10.0.26300`); NVIDIA driver `621.40` (`RTX 3050 Laptop`, `4 GB` VRAM), `nvidia-smi` reported `P0`, `1500 MHz` core (`max 2100 MHz`) / `5501 MHz` VRAM (`max 5501 MHz`); Intel Graphics driver `32.0.101.7095` (`Iris Xe Graphics`, bundled OpenVINO `2026.5.1`), default OS/driver power management; `Core i7-12700H` (`14C/20T`, `intra_op_num_threads = 8` on `CPU`). All `TensorRT-RTX`, `CUDA`, and `DirectML (RTX 3050 Laptop)` arms had `over=0, missed=0`; `OpenVINO (GPU)` Boost OFF had `over=60, missed=60` (both Boost ON arms `over=0, missed=0`); all 4 `DirectML (Iris Xe)` arms had `over=60, missed=60`; `OpenVINO (CPU)` had `over=1, missed=6` (OFF RMVPE), `over=2, missed=7` (OFF FCPE), `over=2, missed=5` (ON RMVPE), `over=1, missed=1` (ON FCPE); `CPU` (`nvidia`, `1.32.0`) had `over=3, missed=4` (OFF RMVPE), `over=2, missed=3` (OFF FCPE), `over=11, missed=25` (ON RMVPE), `over=6, missed=6` (ON FCPE). `CPU` row uses `nvidia` (`1.32.0`); `standard` (`1.24.4`) `CPU` measured `102.5 / 114.9` (OFF RMVPE, `over=35, missed=35`), `71.6 / 77.4` (OFF FCPE, `over=1, missed=1`), `77.4 / 81.7` (ON RMVPE, `over=12, missed=17`), `71.3 / 96.5` (ON FCPE, `over=10, missed=10`) ms. |
| AMD Ryzen 5 3500 + AMD Radeon RX 9060 XT                | Ubuntu 26.04 | `standard`: `onnxruntime 1.32.0`, `onnxruntime-ep-webgpu 0.6.0`, `onnxruntime-ep-openvino 1.9.0`                                                                                             | `synthetic`     | `Ubuntu 26.04.1 LTS` (`Linux 7.0.0-56-generic`); Mesa `26.2.4` (`RADV GFX1200`), default OS/driver power management; `Ryzen 5 3500` (`6C/6T`, no SMT, `intra_op_num_threads = 3`). All 4 `WebGPU` arms had `over=0, missed=0`; all 4 `CPU` arms had `over=60, missed=60`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| DGX Spark (GB10)                                        | Ubuntu 24.04 | `nvidia`: `onnxruntime-gpu 1.32.0`, `onnxruntime-ep-nv-tensorrt-rtx-cu13 0.5.0`, `onnxruntime-ep-webgpu 0.6.0`                                                                               | `synthetic`     | `Ubuntu 24.04.5 LTS` (`Linux 7.0.0-1028-nvidia`, `aarch64`); driver `580.196.07` (`CUDA 13.0`); `nvidia-smi` reported `P0`, `2411 MHz` core before and after measurement (`max 3003 MHz`, unified memory so VRAM clock `N/A`); Grace CPU (`10x Cortex-X925 + 10x Cortex-A725`, `20C/20T`, `intra_op_num_threads = 8`). All 16 arms had `over=0, missed=0`. Idle background `llama-server` held `15927 MiB` of unified memory during the run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Apple MacBook Air 2022 (Apple M2)                       | macOS 15.6   | `standard`: `onnxruntime 1.32.0`, `onnxruntime-ep-mlx 0.31.2`                                                                                                                                | `synthetic`     | `macOS 15.6` (`24G84`, `arm64`); `Apple M2` (`8C`: `4P+4E`, `8`-core GPU, `8 GB` unified memory), AC power with default OS/driver power management; `intra_op_num_threads = 4` on `CPU`. `MLX` Boost ON arms were re-measured under `v16` (`RMVPE` intermediate and RVC `enc_p`/`flow` `Im2Col + MatMul FP16`): `RMVPE` had `over=0, missed=0` (`p99=61.54 ms`) and `FCPE` had `over=0, missed=2` (`p99=68.93 ms`; prior `v12`/`v15` runs measured `44.4 / 58.9 ms` `FCPE` and `46.1 / 53.5 ms` `RMVPE` with `over=0, missed=0`). `MLX` Boost OFF had `over=6, missed=10` (RMVPE) and `over=4, missed=8` (FCPE). `CPU` had `over=60, missed=60` (OFF RMVPE), `over=9, missed=58` (OFF FCPE), `over=60, missed=60` (ON RMVPE), and `over=9, missed=29` (ON FCPE).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
