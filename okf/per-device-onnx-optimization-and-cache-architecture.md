---
type: design
title: "Per-Device ONNX Optimization & Cache Architecture"
description: "Design rationale for keeping canonical FP32 ONNX models device-agnostic while introducing export-time graph optimization and a proposed per-EP, per-device derived ONNX cache layer."
tags: [onnx, optimization, caching, execution-providers, openvino, mlx, tensorrt-rtx, directml]
timestamp: 2026-12-03T00:00:00Z
---

# Per-Device ONNX Optimization & Cache Architecture

> **Implementation Status Notice**:
> - **Implemented**: Device-agnostic export-time ONNX graph optimization via `onnxscript.optimizer.optimize` in [`backend/vcclient/voice_changer/slot_manager/onnx_exporter/export2onnx.py`](../backend/vcclient/voice_changer/slot_manager/onnx_exporter/export2onnx.py), Standard Mode derived ONNX caches invoked by `DeviceConfig.create_session()` (`TensorrtRtxCacheDir`, `MlxCacheDir`, and `CpuOnnxCacheDir`), and the Boost Mode Tier-2 LRU derived ONNX cache (`<tempdir>/vcclient/boost_onnx_cache/`, max `2` entries) in [`backend/vcclient/device/rvc_boost.py`](../backend/vcclient/device/rvc_boost.py). See [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md).
> - **Proposed (Not Yet Implemented)**: Extending the Tier-2 derived cache to remaining uncached Standard Mode EPs (e.g., OpenVINO), plus optional import-time cleanup of pre-exported `.onnx` files.

---

## 1. Problem Statement & Why Canonical Models Stay Generic FP32

Inspection of Forge's downloaded core modules and sample RVC models shows that canonical models are shipped and stored as FP32 ONNX graphs:

- Core modules (`modules/`): `contentvec-f.onnx` (`378.6 MB`, opset `16`), `rinna_hubert_base-f.onnx` (`378.6 MB`, opset `16`), `rmvpe_20231006.onnx` (`362.0 MB`, opset `17`), and `fcpe.onnx` (`43.6 MB`, opset `17`).
- Sample RVC models (`model_dir/`): FP32 graphs (`~110 MB`, opset `17`), and `export2onnx.py` exports FP32 by default.

Applying execution-provider-specific precision lowering or quantization (such as NVIDIA Model Optimizer `nvidia-modelopt` `AutoCast`/PTQ or `onnxruntime.transformers.optimizer`) directly to canonical `model_dir/` models during `.pth` export or model import would create cross-platform and packaging problems:

1. **Cross-EP Portability & Compatibility**:
   - **OpenVINO and MLX**: Both runtimes compile FP32 ONNX models to hardware-appropriate lower precision (such as FP16) at load time. Feeding pre-cast FP16 ONNX graphs has historically caused type mismatches (e.g., `ScatterNDUpdate`/`Gather` precision conflicts recorded in [npu-cpu-hardware-acceleration-and-universal-distribution.md](./npu-cpu-hardware-acceleration-and-universal-distribution.md)), whereas CPU execution can incur `Cast` overhead when hardware lacks native FP16 vector units.
   - **Custom Domain Ops**: `onnxruntime.transformers.optimizer` introduces `com.microsoft` fused operators that do not transfer portably to non-ORT-native execution providers such as OpenVINO or MLX.
   - **User Portability**: Keeping `model_dir/` in generic FP32 ensures a user's model folder works unchanged when moving between NVIDIA GPUs, Intel GPUs/NPUs, AMD GPUs, Apple Silicon, or CPU fallback.
2. **Audio Quality Risk**:
   - HiFi-GAN vocoder transposed convolutions and RMVPE BiGRU recurrent layers are sensitive to naive INT8 post-training quantization, risking metallic artifacts, noise, or pitch drift without careful layer exclusions and calibration datasets.
3. **Packaging & Python Constraints**:
   - `nvidia-modelopt` does not currently declare support for Python 3.14 (`backend/pyproject.toml` requires `>=3.14,<3.15`) and adds heavy framework dependencies against Forge's `2.00 GiB` portable archive limit.

Therefore, **canonical models in `model_dir/` and `modules/` remain device-agnostic FP32 ONNX graphs**, while any hardware- or EP-specific graph specialization belongs downstream in a disposable derived cache.

---

## 2. Implemented Step 1: Device-Agnostic Export-Time Graph Optimization

Previously, `export_pth_to_onnx()` in [`export2onnx.py`](../backend/vcclient/voice_changer/slot_manager/onnx_exporter/export2onnx.py) attempted an optional `import onnxsim`, which was silently skipped in Forge environments because `onnxsim` is not installed.

Forge now runs `onnxscript.optimizer.optimize(model_onnx)` unconditionally during `export_pth_to_onnx()` before attaching ONNX metadata:

- **No Additional Package Dependencies**: `onnxscript` is already a declared pure-Python dependency in `backend/pyproject.toml` and remains isolated to the `export-onnx` subprocess without pulling `faiss` or `sounddevice` or affecting server startup.
- **Verified Graph Simplification Metrics (Local Test Checks)**:
  - Synthetic `export-onnx` RVC v2 F0 checkpoint: `1,965 -> 896` nodes.
  - Synthetic `export-onnx` RVC v1 noF0 checkpoint: `1,563 -> 707` nodes.
  - Existing local models tested in memory: `V2-AISO-SARASARA.onnx` reduced `3,247 -> 1,207` nodes, while the already-simplified `tsukuyomi_v2_40k_e100_float.onnx` stayed `1,273 -> 1,273` nodes; stochastic nodes (`RandomNormalLike`, `RandomUniformLike`) and downstream OpenVINO 4D `Resize` / CoreML static-shape patches remained intact.
- **Scope & Unmeasured Items**:
  - Steady-state inference latency differences across EPs (`OpenVINO`, `DirectML`, `CoreML`, `WebGPU`, `CPU`, `CUDA`, `TensorRT-RTX`) have not been benchmarked yet. The immediate, guaranteed benefit is cleaner exported graphs with dead `Constant` and redundant shape-calculation nodes removed before EPs inspect the graph.
  - `onnxslim` (pure Python, `requires-python >= 3.8`) remains a candidate to benchmark against `onnxscript.optimizer` if future measurements show static-shape folding gaps.

---

## 3. Proposed Two-Tier Architecture: Canonical Models + Derived Per-Device Cache

To unlock per-accelerator optimizations (such as EP-specific mixed precision, static-shape folding, or graph surgery) without sacrificing `model_dir/` portability, future work should separate models into two tiers:

- **Tier 1 — Canonical Master (`model_dir/`, `modules/`)**:
  - Stores portable, device-agnostic FP32 ONNX files (plus device-agnostic cleanup during `.pth` export and optionally at model import).
  - User backups remain small and portable across machines and accelerators.
- **Tier 2 — Derived Per-Device ONNX Cache (`<tempdir>/vcclient/optimized_onnx_cache/`)**:
  - Generated lazily during `DeviceConfig.create_session()` / pipeline warm-up when a matching cached `.onnx` artifact does not exist yet.
  - Stored outside `model_dir/` under the system temporary cache hierarchy (alongside existing native EP caches), so cache files can be safely deleted and regenerated on demand.

### Relationship with Native EP Caches

Tier 2 sits directly in front of each EP's own compiled binary cache:

1. **Tier 2 (Derived ONNX Graph Cache)**: Materializes EP-prepared ONNX graphs (e.g., OpenVINO 4D `Resize` patches, RMVPE static `Shape` folding, MLX static input shapes, or future per-EP `AutoCast` FP16 transforms for EPs such as TensorRT-RTX / DirectML).
2. **Tier 2b (Existing Native & Derived EP Caches)**: `openvino_cache`, `mlx_cache`, and `tensorrt_rtx_cache` cache EP-prepared graphs and backend-compiled kernels/engines.

Passing a **cached `.onnx` file path** to `onnxruntime.InferenceSession` instead of serialized in-memory `bytes` also avoids holding duplicate `110–380 MB` model buffers in Python memory during session initialization and integrates more cleanly with EP cache keys.

---

## 4. Cache Key Design (Including Physical Device Identity)

An execution provider name alone (`DeviceConfig.provider`) is insufficient as a cache key because different hardware targets under the same EP have distinct operator limits, graph-patch rules, and precision behavior:

- **OpenVINO**: Targets distinct silicon classes (`GPU.0` integrated GPU vs. discrete Intel Arc GPU vs. `NPU` vs. `CPU`). For example, RVC synthesis falls back from `NPU` to `CPU`, while GPU execution requires the 4D `Resize` patch (`openvino_patch.py`).
- **MLX**: Caches selective-FP16 and `STFT -> Conv1D` Standard Mode graphs (`embedder`, `fcpe`, `rmvpe`, `rvc`) in `mlx_cache` (`MlxCacheDir`).
- **TensorRT-RTX / CUDA / DirectML / WebGPU**: Devices on the same system can have different architectures (`target_architecture`), VRAM limits, or driver behavior, and TensorRT-RTX builds architecture-specific strongly typed plans.

The proposed content-addressed cache key combines the following components:

1. **`source_model_sha256`**: SHA-256 digest of the canonical `.onnx` file. A digest may be recorded at import time, but runtime lookup should verify a `(file_size, mtime_ns)` fast path and recompute SHA-256 on miss or file change so manually replaced models, legacy catalogs, and `modules/*.onnx` remain consistent.
2. **`provider`**: `DeviceConfig.provider` (`openvino`, `mlx`, `tensorrt_rtx`, `directml`, `webgpu`, `cuda`, `cpu`).
3. **`device_identity`**: Hardware-qualified target extracted from `DeviceConfig`: `device_type` (`GPU` / `NPU` / `CPU`), provider target metadata (`metadata["ov_device"]`, `metadata["compute_units"]`, `metadata["target_architecture"]`), and normalized physical device name (`DeviceConfig.name` and adapter vendor/device IDs when exposed).
4. **`model_role_and_shape`**: `patch_type` (`rvc`, `embedder`, `rmvpe`, `fcpe`) plus any shape-specialization parameters (`target_frames`, `upsample_rate`, or `"dynamic"`).
5. **`recipe_version`**: Explicit Forge graph-transformation version plus relevant library versions (`onnxscript` / `onnxruntime` / EP plugin version) so Forge or runtime upgrades automatically invalidate incompatible cached `.onnx` artifacts.

---

## 5. Operational Safeguards, Trade-Offs & Open Questions

- **Atomic Cache Writes**: Write derived `.onnx` files to a sibling temporary file and publish with `os.replace()` so interrupted warm-ups never leave truncated files in the cache.
- **Bounding Disk Usage Across `chunk_sec` Changes**: Full RVC (`~110 MB`) and embedder/RMVPE (`360–380 MB`) models would quickly consume gigabytes if duplicated on every `chunk_sec` / `extra_frame_sec` tweak. Separate shape-independent transforms (preferred for persistent caching) from shape-dependent transforms, and enforce an LRU / byte-budget eviction policy on shape-dependent cache entries.
- **Open Questions for Future Implementation**:
  - Whether user-imported `.onnx` files (not exported from `.pth`) should also run through device-agnostic cleanup at import time, while keeping `onnxscript` isolated from the long-running server process if needed.
  - Which per-EP transformations (for example, static-shape folding via `onnxscript.optimizer` or `onnxslim`, or on-demand mixed-precision FP16 for TensorRT-RTX / DirectML) yield measurable end-to-end latency and startup improvements on target hardware (`Intel Arc/NPU`, `AMD DirectML/WebGPU`, `Apple Silicon MLX`, `NVIDIA TensorRT-RTX`, and `CPU`) without audio-quality regressions.
