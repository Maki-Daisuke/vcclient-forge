---
title: "Pitch Estimation: AstraF0 Default, FCPE, and RMVPE"
date: "2026-12-31"
author: "VCClient Forge Team"
category: "Architecture & Engineering Decisions"
tags:
  - pitch-estimation
  - rmvpe
  - fcpe
  - astraf0
  - onnx
  - pure-onnx
  - ux
  - simplicity
---

# Pitch Estimation: AstraF0 Default, FCPE, and RMVPE

## Executive Summary

VCClient Forge currently supports three fundamental-frequency ($f_0$) estimators: **AstraF0** (default), **FCPE**, and **RMVPE** (listed alphabetically in the UI), using ONNX Runtime for model inference and NumPy-based surrounding processing.

Forge promotes **AstraF0** to the default pitch estimator (and the fallback for missing or unsupported legacy estimator values) because its compact (~4.46 MiB) feed-forward graph is bundled directly with the application, avoids BiGRU compatibility hurdles, and clears the `80 ms` real-time chunk boundary on several older or lower-power PC configurations where RMVPE falls behind (see [Cross-Platform Execution Provider Benchmarks](./cross-platform-ep-benchmarks.md)). Existing models with `"pitch_estimator": "rmvpe"` or `"fcpe"` saved in `params.json` are preserved unchanged, and `RVC_REQUIRED_MODULES` continues to download `rmvpe_20231006.onnx` and `fcpe.onnx` on first start so existing workflows remain available without interruption.

---

## 1. Context & Modern Reality

### AstraF0 as the Default for First-Launch Real-Time Experience

Traditional estimators such as `harvest` (WORLD vocoder) and `dio` were used in older RVC workflows. Previously, Forge defaulted to **RMVPE** for compatibility with community RVC models trained around RMVPE pitch extraction. After cross-platform `80 ms` paced benchmarking ([Cross-Platform Execution Provider Benchmarks](./cross-platform-ep-benchmarks.md)), Forge switched the default for new models and unsupported legacy estimator fallbacks to **AstraF0**:

`RMVPE` remains pre-downloaded and selectable for users who want strict compatibility with RMVPE-trained models or prefer its tracking for singing or specific voices. Note that existing `params.json` files with an explicit `"pitch_estimator"` value are never overwritten.

### Decompilation Finding

During reverse-engineering of v2.0.78-beta, several legacy estimator classes (`harvest`, `dio`, and an older `fcpe` implementation) were reconstructed as empty stubs. Forge did not restore those implementations and supports `AstraF0`, `FCPE`, and `RMVPE` through pure-ONNX implementations.

---

## 2. Core Reasons for Focusing on AstraF0, FCPE, and RMVPE

The decision to default to AstraF0 alongside FCPE and RMVPE rests on these project-specific reasons:

### 1. AstraF0 as a Compact Bundled Default

**AstraF0** (`v0.1.0`, MIT License, `1.080M` parameters) is a compact, low-latency feed-forward ONNX estimator. The `astraf0` package is locked in `backend/uv.lock` under the `build` dependency group (with `[tool.uv] override-dependencies` excluding `torchaudio` and `torchcodec`). Because the exported `astraf0.onnx` model is small (~4.46 MiB), Forge converts the installed wheel's weights offline at build time and bundles the ONNX file directly into the package (excluding the `astraf0` Python package from PyInstaller) rather than downloading it into `modules/` on first launch or shipping export logic inside the backend runtime. Making it the default reduces first-time audio dropouts and keeps initial device probing responsive.

### 2. FCPE as an Established Lightweight Fallback

Although AstraF0 matches or outperforms FCPE on most benchmarked hosts, AstraF0 (`v0.1.0`) is still relatively new. Retaining FCPE (`Lynx-Net`, pure feed-forward 1D depthwise separable convolutions without BiGRU) provides an established lightweight fallback when AstraF0 does not track a specific voice or model well. Keeping it also preserves compatibility for existing saved `params.json` configurations, pre-calibrated static `U8`/`S8` QDQ quantization on Intel `[OpenVINO] CPU (QDQ)`, and verified Intel AI Boost NPU 4000 measurements (`4.07 ms`; see [Modern Client Hardware Acceleration and Universal Distribution](./npu-cpu-hardware-acceleration-and-universal-distribution.md#211-structural-pitch-estimator-comparison-rmvpe-vs-fcpe-on-npus)). AstraF0 is also feed-forward without BiGRU, though it has not yet been benchmarked on NPU 4000.

### 3. RMVPE Compatibility

Many community RVC models and workflows use RMVPE-derived pitch features. Keeping RMVPE pre-downloaded (`RVC_REQUIRED_MODULES`) and selectable ensures existing users and singing/compatibility-sensitive workflows continue working seamlessly.

### 4. Focused Code Maintainability ("Less Code is Better")

Keeping the supported estimator set focused limits maintenance surface. Dependency and distribution-size effects should be described separately and backed by the actual package contents.

### 5. Fewer Choices, Less Decision Friction

The user-facing goal is to keep the pitch-estimator list small and easy to compare, presented alphabetically (`AstraF0`, `FCPE`, `RMVPE`). AstraF0 provides a fast bundled default, while FCPE and RMVPE remain one click away when stopped.

---

## 3. ONNX Runtime Implementations

All three supported estimators use ONNX Runtime for model inference, with NumPy-based surrounding processing:

- **RMVPE**: Runs `rmvpe_20231006.onnx` on the audio window, including available Extra context. At 16 kHz, the oldest Extra samples are trimmed to an input length `160 * (32 * n - 1)`, giving a multiple of 32 centered STFT mel frames. If trimming would remove audio outside Extra, or if the window is too short for the model, silence is prepended to reach the next boundary instead. Direct `estimate()` calls retain the original pitch length with zeros for any missing oldest pitch frames, whereas `RVCPipeline` uses `estimate_raw()` and fills those trimmed oldest Extra frames from its rolling raw-Hz F0 history buffer. Padding can increase inference cost. NumPy also handles key-shifting and mel-scale coarse pitch quantization. See [RMVPE Input-Length Alignment, Causal Accuracy, and the 2-Second Extra-Frame Cap](./rmvpe-input-length-and-extra-frame-rationale.md) for the causal accuracy and latency measurements behind 32-frame alignment and the 2.0-second Extra limit.
- **FCPE**: Uses the community-exported `fcpe.onnx` model. It accepts 16 kHz audio and returns fundamental frequency in Hz for the RVC pipeline.
- **AstraF0**: Uses `astraf0.onnx` (~4.46 MiB, opset 18, `16 kHz` / `hop=160` / `N_FFT=1024`, 360-bin local decode, `ASTRAF0_MIN_SAMPLES = 1600`), exported offline on each build by standalone `scripts/export_astraf0.py` from `astraf0/astraf0.pt` in the `uv`-locked `astraf0` build dependency (read via `importlib.metadata` without importing `astraf0`), using a pure-NumPy Slaney mel filterbank and `onnxscript.optimizer.optimize` (no `torchaudio`/`torchcodec`, and no runtime export code in `backend/vcclient/`). Builds write it to `backend/vcclient/assets/astraf0.onnx`, and `scripts/build_package.py` bundles it via PyInstaller `--add-data` into `vcclient/assets/astraf0.onnx` while passing `--exclude-module astraf0`.

---

## 4. Summary of Benefits

| Aspect                   | Legacy Approach                                     | Forge Modern Approach                                         |
| :----------------------- | :-------------------------------------------------- | :------------------------------------------------------------ |
| **Supported Estimators** | Historical estimator options vary by upstream version | **AstraF0** (default, bundled), **FCPE**, & **RMVPE**         |
| **Runtime Dependency** | Mixed (PyWorld C extensions + PyTorch) | **ONNX Runtime + NumPy** (no PyTorch in runtime inference) |
| **User Experience** | More estimator choices to compare | Fast bundled AstraF0 default with FCPE and RMVPE available |
| **Code Surface** | High maintenance overhead | Minimal, clean, and easily auditable |
