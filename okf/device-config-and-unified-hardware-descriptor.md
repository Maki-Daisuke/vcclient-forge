---
title: "DeviceConfig & Catalog Index Architecture"
version: "0.2.0"
okf_version: "0.2"
description: "Architectural specification for transitioning from overloaded integer sentinels to a sequential hardware catalog index (DeviceConfig) across API contracts, UI compatibility, and inference pipelines."
---

# DeviceConfig & Catalog Index Architecture

Forge represents each available compute target as a pairing of an execution provider and an adapter. The catalog replaces upstream's overloaded integers, where values such as `-1` and `1000` mixed fallback behavior and provider selection.

## Catalog and settings

[`device_manager.py`](../backend/vcclient/device/device_manager.py) builds a list of [`DeviceConfig`](../backend/vcclient/device/data_types.py) records. Each record has:

- `id`: its position in the current catalog. CPU is always at index `0`.
- `canonical_id`: a provider-scoped identifier such as `cpu`, `tensorrt_rtx:0`, `cuda:0`, `dml:0`, `openvino:gpu:0`, `mlx:0`, or `webgpu:0`.
- `provider`, `device_type`, and `device_index`: the execution provider, hardware class, and provider-local adapter index.
- `name`, `adapter_ram`, and `metadata`: display information and provider-specific details.

The session and settings APIs accept a catalog index as `compute_device_id` (reading the legacy alias `gpu_device_id_int`). Because catalog indices can shift as providers or adapters appear and disappear—or become invalid when a portable folder is moved to another machine—persisted settings (`settings/vc_conf.json`) also store `compute_device_key` (`"{canonical_id}|{name}"`, `str | null`) and `default_chunk_sec` (`float | null`, `[0.05..5.0]`):

- **Exact or shifted match on the same hardware**: If `compute_device_key` matches the entry at `compute_device_id`, or matches another catalog entry after an index shift, loading updates `compute_device_id` to the matching entry's current index and keeps `default_chunk_sec`.
- **Hardware or edition mismatch (portable folder copy / GPU swap)**: If a non-null `compute_device_key` matches no entry in the current catalog, loading resets `compute_device_id` to `0` (CPU) and clears both `compute_device_key` and `default_chunk_sec` to `null` so startup or the next stopped model import re-runs auto-selection on the new machine.
- **Pre-key settings upgrade**: Settings files without a `compute_device_key` field retain their resolved `compute_device_id`, populate `compute_device_key` for that entry, and leave `default_chunk_sec` as `null` until measured.
- **Unprobed initial state**: Settings saved before any model exists keep `compute_device_key = null` until auto-selection or an explicit device change runs. Session writes still reject out-of-range `compute_device_id` values with `422`.

## Discovery, auto-selection, and chunk sizing

`openvino:cpu:0` is a [manual QDQ option](./openvino-cpu-graph-experiments.md) when the plugin reports `ov_device=CPU`. Both CPU targets support parallel Standard inference. The provider determines the session configuration and quantization recipe. Index zero remains the native CPU EP.

- `GET /api/devices/compute` reads the catalog. `POST /api/devices/compute/reload` rescans devices while conversion is stopped.
- `POST /api/devices/compute/auto-select` tries ranked candidates against a valid RVC model at `PROBE_CHUNK_SEC = 0.20` s, verifies that all three ONNX sessions (`pitch_estimator`, `embedder`, and `rvc`) expose the requested provider with `session.disable_fallback()`, warms up the pipeline, and benchmarks 3 post-warmup iterations to derive `recommended_chunk_sec` (`0.15`, `0.20`, `0.35`, or `0.50` s from median latency thresholds `<= 60`, `<= 80`, `<= 115`, and `> 115` ms). It returns `{"compute_device_id", "device", "recommended_chunk_sec"}` without mutating persisted settings or reporting per-node placement.
- Startup runs auto-selection and chunk measurement when `vc_conf.json` is new or `compute_device_key` is `null` and at least one model is available. When startup begins with zero models, or when `default_chunk_sec` was cleared by a manual device switch or upgrade, the next model import while conversion is stopped runs the probe once (falling back to `0.50` s on error; imports during an active session skip probing and keep `0.50` s for that model). Probing adds 3 post-warmup inference passes once per hardware/device selection in exchange for matching default chunk size to the target device.
- The probe tries `TensorRT-RTX` GPUs first, then `CUDA` GPUs, then `MLX` GPUs on Apple Silicon, then discrete GPUs ahead of integrated GPUs ordered `OpenVINO > DirectML > WebGPU`. `CPU` is the last candidate. See [the selector](../backend/vcclient/device/device_selector.py) and [API reference](./api-reference.md).

## Provider routing

`DeviceConfig.create_session()` delegates session options and model preparation to the provider modules. `TensorRT-RTX` binds the plugin device via `SessionOptions.add_provider_for_devices` with model-specific shape profiles, CUDA Graph enabled, and persistent runtime caching. `CUDA` and `DirectML` use provider-specific adapter indices. `OpenVINO` targets a named device (retaining the RVC 4D `Resize` workaround on GPU and the RMVPE `Clip` workaround only on NPU), and macOS `MLX` (`onnxruntime-ep-mlx`, macOS 14+ ARM64) caches selective-FP16 / `STFT -> Conv1D` Standard Mode graphs in `MlxCacheDir`, configures `ep.mlx.wired_limit_bytes` (`2 GiB`), and wraps sessions in `MlxInferenceSession` so all `Run()` calls execute on a dedicated `mlx-execution-worker` thread (`QOS_CLASS_USER_INTERACTIVE`). Linux `WebGPU` registers the plugin, enumerates Vulkan adapters through the system loader, and binds the adapter index using ONNX Runtime session options. See the [hardware and edition matrix](./npu-cpu-hardware-acceleration-and-universal-distribution.md#54-consolidated-production-edition-matrix).

A session selects one compute target for its inference pipeline. Individual operations may still run on CPU depending on provider support. Separate analysis and synthesis devices are a [planned experiment](./implementation-roadmap.md#4-evaluate-inference-optimizations).
