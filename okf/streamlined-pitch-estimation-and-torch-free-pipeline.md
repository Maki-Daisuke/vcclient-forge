---
title: "Pitch Estimation: RMVPE Default, FCPE, and AstraF0"
date: "2026-10-15"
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

# Pitch Estimation: RMVPE Default, FCPE, and AstraF0

## Executive Summary

VCClient Forge currently supports three fundamental-frequency ($f_0$) estimators: **RMVPE** (default), **FCPE**, and **AstraF0**, using ONNX Runtime for model inference and NumPy-based surrounding processing.

The primary selection rationale is ecosystem compatibility: RMVPE is the de facto standard in the current RVC ecosystem, and many RVC models/workflows are trained or configured with RMVPE-derived pitch features. FCPE and AstraF0 remain available as lightweight alternatives. Unsupported legacy estimator settings are normalized to RMVPE; this preserves a usable configuration path but does not guarantee identical output quality for every older model.

---

## 1. Context & Modern Reality

### RMVPE as the Ecosystem Default

Traditional estimators such as `harvest` (WORLD vocoder) and `dio` were used in older RVC workflows. Forge chooses RMVPE as its default because it is widely used in the current RVC ecosystem and is the compatibility-oriented choice for models trained/configured around RMVPE pitch extraction. This is an ecosystem-compatibility decision, not a claim that RMVPE wins every accuracy, robustness, or latency comparison against every alternative.

### Decompilation Finding

During reverse-engineering of v2.0.78-beta, several legacy estimator classes (`harvest`, `dio`, and an older `fcpe` implementation) were reconstructed as empty stubs. Forge did not restore those implementations; it selected RMVPE as the ecosystem-compatible default and supports a separate ONNX FCPE implementation as an alternative.

---

## 2. Core Reasons for Focusing on RMVPE, FCPE, and AstraF0

The decision to support RMVPE as the default alongside FCPE and AstraF0 rests on these project-specific reasons:

### 1. RMVPE Compatibility

Many RVC models and workflows use RMVPE-derived pitch features. Making it the default therefore best matches common training and configuration assumptions in the model ecosystem.

### 2. FCPE as an Alternative and NPU Offload Candidate

FCPE is retained as an alternative supported ONNX estimator. Beyond providing an accurate alternative to RMVPE, FCPE possesses a critical structural advantage: its **Lynx-Net** backbone is composed entirely of **Depthwise Separable 1D Convolutions** without recurrent feedback layers (no BiGRU). This pure feed-forward topology maps directly to the spatial systolic MAC arrays of client NPUs (Intel AI Boost, AMD XDNA), making FCPE the prime architectural candidate for low-power NPU pitch estimation. See [Modern Client Hardware Acceleration and Universal Distribution](./npu-cpu-hardware-acceleration-and-universal-distribution.md#211-structural-pitch-estimator-comparison-rmvpe-vs-fcpe-on-npus).

### 3. AstraF0 as a Compact Bundled Alternative

**AstraF0** (`v0.1.0`, MIT License, `1.080M` parameters) is added as a compact, low-latency ONNX alternative. The `astraf0` package is locked in `backend/uv.lock` under the `build` dependency group (with `[tool.uv] override-dependencies` excluding `torchaudio` and `torchcodec`). Because the exported `astraf0.onnx` model is small (~4.46 MiB), Forge converts the installed wheel's weights offline at build time and bundles the ONNX file directly into the package (excluding the `astraf0` Python package from PyInstaller) rather than downloading it into `modules/` on first launch or shipping export logic inside the backend runtime.

### 4. Focused Code Maintainability ("Less Code is Better")

Keeping the supported estimator set focused limits maintenance surface. Dependency and distribution-size effects should be described separately and backed by the actual package contents.

### 5. Fewer Choices, Less Decision Friction

The user-facing goal is to keep the pitch-estimator list small and easy to compare. RMVPE is the compatibility-oriented default, while FCPE and AstraF0 provide lightweight alternatives. This is about reducing decision friction, not claiming other estimators are universally inferior.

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
| **Supported Estimators** | Historical estimator options vary by upstream version | **RMVPE** (default), **FCPE**, & **AstraF0** (bundled)        |
| **Runtime Dependency** | Mixed (PyWorld C extensions + PyTorch) | **ONNX Runtime + NumPy** (no PyTorch in runtime inference) |
| **User Experience** | More estimator choices to compare | RMVPE default with FCPE and AstraF0 as lightweight alternatives |
| **Code Surface** | High maintenance overhead | Minimal, clean, and easily auditable |
