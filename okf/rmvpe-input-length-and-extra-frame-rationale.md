---
type: decision
title: "RMVPE Input-Length Alignment, Causal Accuracy, and the 2-Second Extra-Frame Cap"
description: "Empirical rationale for aligning RMVPE inputs to 32-mel-frame boundaries, tracking extra_frame_sec with rolling raw-Hz F0 history for trimmed remainder frames, and capping extra_frame_sec at 2.0 seconds."
tags: [rmvpe, pitch-estimation, extra-frames, context-length, benchmark, latency]
timestamp: 2026-12-22T00:00:00Z
---

# RMVPE Input-Length Alignment, Causal Accuracy, and the 2-Second Extra-Frame Cap

## 1. Summary of the Decision

- **2.0-second `extra_frame_sec` cap**: `extra_frame_sec` defaults to `0.5 s` and is bounded to `[0.01, 2.0]` seconds across the frontend logarithmic slider (`frontend/src/components/Controls.svelte`, `frontend/src/lib/session.svelte.ts`) and backend validation (`UserSettings` in `backend/vcclient/voice_changer/settings_manager/settings_manager.py`, `SessionSnapshot` in `backend/vcclient/voice_changer/session_manager/session_manager.py`), replacing the legacy `10 s` slider maximum.
- **32-mel-frame alignment tracking `extra_frame_sec`**: `RMVPEOnnxPitchEstimator.estimate_raw()` (`backend/vcclient/voice_changer/voice_change_manager/pitch_estimator/onnxrmvpe_pitch_estimator.py`) trims only the oldest `Extra` samples of the 16 kHz audio window to the largest 32-mel-frame boundary `samples = 160 * (32 * n - 1)` (`n >= 1`, yielding `floor(samples / 160) + 1 = 32 * n` centered STFT mel frames). If trimming would remove non-Extra audio or drop below `4,960` samples (`310 ms`, 32 frames), it prepends `0.0` silence to reach the next 32-frame boundary instead.
- **Rolling raw-Hz F0 history for trimmed remainder frames**: `RVCPipeline._update_rolling_f0()` (`backend/vcclient/voice_changer/voice_change_manager/vc_pipelines/rvc_pipeline.py`) overwrites the trailing `32 * n` frames of its double-buffered raw-Hz F0 history with each chunk's fresh RMVPE output while preserving previously estimated raw-Hz values across the `0–31` oldest Extra frames trimmed off by 32-frame alignment, so `TextEncoder` receives continuous F0 across all `enc_frames` without `0.0 Hz` gaps.

---

## 2. Why 32-Frame Boundary Alignment Is Required Before Scaling Context

`rmvpe_20231006.onnx` applies a centered STFT (`hop_length = 160` at 16 kHz), a 5-stage U-Net (`2^5 = 32` downsampling factor), and a bidirectional GRU (`/rmvpe/model/fc/fc.0/gru/GRU`). When `(samples // 160 + 1)` is not a multiple of `32`, internal padding inside the U-Net path perturbs trailing frame estimates in a non-monotonic sawtooth pattern (`w-okada/voice-changer#930`).

Comparing `misc/context-study/rmvpe_jvs5.py` (unaligned `160`-sample rounding) and `misc/context-study/rmvpe_jvs5_aligned.py` (`160 * (32 * n - 1)` alignment) on 3 JVS speakers × 7 s of the same Japanese utterance (trailing chunk frames vs. a causal `Extra = 5.0 s` reference ending at the same chunk boundary `end`; `2,100` total frames and `1,311` voiced frames at `chunk = 0.1 s`):

| Chunk (`s`) | Nominal `Extra` (`s`) | Unaligned Mean Diff (`cents`) | Unaligned Voicing Mismatch | 32-Frame Aligned Mean Diff (`cents`) | 32-Frame Aligned Voicing Mismatch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.1` | `1` | `1.1622` | `0.762%` | `0.2315` | `0.048%` |
| `0.1` | `2` | `1.7362` | `0.810%` | `0.0226` | `0.000%` |
| `0.1` | `3` | `2.4156` | `1.048%` | `0.0101` | `0.000%` |
| `0.1` | `4` | `0.3278` | `0.143%` | `0.0057` | `0.000%` |
| `0.5` | `1` | `0.9983` | `0.429%` | `0.1412` | `0.048%` |
| `0.5` | `2` | `0.5456` | `0.238%` | `0.0185` | `0.048%` |
| `0.5` | `3` | `0.3745` | `0.143%` | `0.0083` | `0.048%` |
| `0.5` | `4` | `0.2475` | `0.143%` | `0.0057` | `0.048%` |
| `1.0` | `1` | `0.5679` | `0.286%` | `0.0764` | `0.048%` |
| `1.0` | `2` | `0.5045` | `0.286%` | `0.0139` | `0.048%` |
| `1.0` | `3` | `0.4618` | `0.286%` | `0.0073` | `0.048%` |
| `1.0` | `4` | `0.4242` | `0.190%` | `0.0028` | `0.000%` |

Without 32-frame alignment, increasing `Extra` from `1 s` to `3 s` at `chunk = 0.1 s` worsened both pitch error (`1.1622 -> 2.4156 cents`) and voicing mismatch (`0.762% -> 1.048%`). With 32-frame alignment, error decreased monotonically across `Extra = 1..4 s` for all three tested chunk durations.

---

## 3. Causal RMVPE Accuracy vs. Input Length (310 ms to 2.23 s)

### Evaluation Methodology: Causal Same-Right-Edge Reference

Because RMVPE's BiGRU integrates both past (left) and future (right) mel frames, comparing a streaming window `wav[end - L : end]` against full-utterance (~9 s) offline RMVPE mixes in missing future audio beyond `end` that no causal real-time window can observe. In an internal check on `jvs001..003` (`80 ms` chunks, trailing `120 ms` evaluated against ~9 s offline RMVPE), that unreachable future-context gap created a ~`1.8–2.0 cents` median / ~`30 cents` `p95` / ~`2.3–2.6%` voicing-difference floor across `310–1,270 ms` windows, obscuring past-context convergence.

To isolate the left-context BiGRU convergence governed by `extra_frame_sec`, `misc/context-study/rmvpe_sweet_spot.py` compares each candidate window `wav[end - L : end]` against a causal `Extra ≈ 5.0 s` window (`wav[end - L_ref : end]`) terminating at the identical right edge `end`.

### 1–7 Block Sweep (`chunk = 0.1 s`)

Measured on JVS 3 speakers × 7 s (`base = 2,592` samples = `100 ms` chunk + `50 ms` crossfade + `12 ms` SOLA, trailing 10 frames/chunk = `2,100` total frames, reference `L_ref = 81,760` samples ≈ `Extra 4.95 s`; measured with `misc/context-study/rmvpe_sweet_spot.py --chunk 0.1` extended across `1–7` blocks):

| Blocks (`32n` frames) | Input Length (`samples`) | Effective `Extra` (`s`) | Mean Diff (`cents`) | `p50` (`cents`) | `p95` (`cents`) | `p99` (`cents`) | Max Diff (`cents`) | Voicing Mismatch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` (`32f`) | `310 ms` (`4,960`) | `+0.148` | `2.2568` | `0.5944` | `10.1969` | `28.8542` | `96.85` | `22 / 2,100` (`1.048%`) |
| `2` (`64f`) | `630 ms` (`10,080`) | `+0.468` | `1.3851` | `0.4071` | `5.3093` | `17.5967` | `93.23` | `19 / 2,100` (`0.905%`) |
| `3` (`96f`) | `950 ms` (`15,200`) | `+0.788` | `0.8061` | `0.1686` | `3.0604` | `11.0223` | `61.44` | `6 / 2,100` (`0.286%`) |
| `4` (`128f`) | `1,270 ms` (`20,320`) | `+1.108` | `0.2315` | `0.0762` | `0.6895` | `2.8192` | `20.53` | `1 / 2,100` (`0.048%`) |
| `5` (`160f`) | `1,590 ms` (`25,440`) | `+1.428` | `0.1006` | `0.0260` | `0.2918` | `0.9101` | `22.54` | `0 / 2,100` (`0.000%`) |
| `6` (`192f`) | `1,910 ms` (`30,560`) | `+1.748` | `0.0339` | `0.0132` | `0.1207` | `0.2702` | `2.18` | `0 / 2,100` (`0.000%`) |
| `7` (`224f`) | `2,230 ms` (`35,680`) | `+2.068` | `0.0226` | `0.0085` | `0.0796` | `0.1659` | `2.12` | `0 / 2,100` (`0.000%`) |

### Consistency Across Chunk Durations

Measured with `misc/context-study/rmvpe_sweet_spot.py` (`--chunk 0.5` and `--chunk 1.0`, JVS 3 speakers × 7 s vs. causal `Extra ≈ 5.0 s` reference: `86,880` samples at `0.5 s` and `97,120` samples at `1.0 s`; for `chunk = 0.1 s`, see blocks 4–7 above):

| Chunk (`s`) | `base` (`samples`) | Input Length (`samples`) | Effective `Extra` (`s`) | Mean Diff (`cents`) | Voicing Mismatch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.5` | `8,992` | `1,590 ms` (`25,440`) | `+1.028` | `0.1412` | `0.048%` |
| `0.5` | `8,992` | `1,910 ms` (`30,560`) | `+1.348` | `0.0403` | `0.048%` |
| `0.5` | `8,992` | `2,230 ms` (`35,680`) | `+1.668` | `0.0301` | `0.048%` |
| `0.5` | `8,992` | `2,550 ms` (`40,800`) | `+1.988` | `0.0185` | `0.048%` |
| `1.0` | `16,992` | `1,910 ms` (`30,560`) | `+0.848` | `0.0764` | `0.048%` |
| `1.0` | `16,992` | `2,230 ms` (`35,680`) | `+1.168` | `0.0581` | `0.095%` |
| `1.0` | `16,992` | `2,550 ms` (`40,800`) | `+1.488` | `0.0283` | `0.095%` |
| `1.0` | `16,992` | `2,870 ms` (`45,920`) | `+1.808` | `0.0199` | `0.095%` |
| `1.0` | `16,992` | `3,190 ms` (`51,040`) | `+2.128` | `0.0139` | `0.048%` |

Across all three tested chunk durations, the convergence elbow sits around **`effective Extra ≈ 1.75–2.0 s`**, where tail spikes (`max = 96.85 -> 2.12 cents` at `chunk = 0.1 s`) and voicing mismatches flatten out.

---

## 4. Why Forge Tracks `extra_frame_sec` Up to a 2.0-Second Cap

### Why RMVPE Is Not Clamped to 1 Block (`310 ms`)

Clamping RMVPE to the minimal `310 ms` (32-frame) block while relying solely on rolling F0 history leaves `p99 = 28.85 cents`, `max = 96.85 cents` (~1 semitone), and `1.048%` voicing mismatches relative to converged causal RMVPE, and prevents users on capable GPUs from obtaining the `1.75–2.0 s` BiGRU convergence by raising `extra_frame_sec`. Keeping `aligned_samples` tied to `extra_frame_sec` allows default `0.5 s` to run at 2 blocks (`630 ms`), while `1.5–2.0 s` reaches 5–6 blocks (`1,590–1,910 ms` at `80 ms` chunks).

### Why `extra_frame_sec` Is Capped at `2.0 s` (Down From Legacy `10 s`)

1. **Diminishing pitch returns past `2.0 s`**: Extending `Extra` from `2 s` to `4 s` reduces aligned RMVPE mean pitch difference by `< 0.02 cents` (`0.0226 -> 0.0057 cents` at `chunk = 0.1 s`).
2. **Per-chunk front-end compute scaling**: Even with progressive context trimming bounding `Flow` (`min(enc_frames, dec_frames + 24)`) and `HiFi-GAN` (`dec_frames = 16` for `80 ms` F0 chunks), `ContentVec`, `RMVPE`, and RVC `TextEncoder` still evaluate the `Extra`-extended window on each chunk:
   - Standalone RMVPE (`misc/context-study/benchmark_rmvpe_latency.py`, `100` runs after `20` warmups, `onnxruntime 1.31.1`, `intra_op_num_threads = 8`, `median / p95 ms` on Ryzen 9 7950X CPU and RTX 4090 CUDA):
     - `0.31 s` (`4,960` samples, 1 block; `chunk = 0.1 s, target_past = 0.0 s`): CPU `8.04 / 9.30 ms` (`7.63–7.77 ms` median at `chunk = 0.2 / 0.3 s`), CUDA `8.29 / 10.48 ms` (`7.85–7.93 ms` median at `chunk = 0.2 / 0.3 s`).
     - `1.59 s` (`25,440` samples, 5 blocks; `chunk = 0.1 s, target_past = 1.5 s`): CPU `24.05 / 26.85 ms` (`23.70 / 26.33 ms` at `chunk = 0.2 s`), CUDA `15.22 / 16.11 ms` (`15.22 / 16.45 ms` at `chunk = 0.2 s`).
     - `1.91 s` (`30,560` samples, 6 blocks; `chunk = 0.3 s, target_past = 1.5 s`): CPU `27.73 / 31.03 ms`, CUDA `17.11 / 18.04 ms`.
   - Full `RVCPipeline.run` (`amitaro_v2_40k_e100_float.onnx`, `chunk = 0.08 s`, `jvs003.wav`, unpaced median over 106 chunks after warmup): across `extra_frame_sec = 0.40 / 1.00 / 2.00 s`, `p50` increases from `78.72 -> 104.06 -> 113.25 ms` on CPU, `27.00 -> 31.13 -> 32.54 ms` on CUDA, and `12.51 -> 16.38 -> 20.41 ms` on TensorRT-RTX.
3. **UI slider usability**: Lowering the logarithmic slider ceiling from `10 s` to `2.0 s` prevents accidental multi-second compute stalls and allocates slider resolution across the useful `0.01–2.0 s` range (legacy persisted values `> 2 s` remain visible as out-of-range in the UI until adjusted).

---

## 5. Known Trade-Offs and Scope Boundaries

- **Irreducible causal right-edge difference**: Real-time streaming cannot supply future audio past the current chunk boundary to RMVPE's backward GRU pass; `extra_frame_sec` converges only the causal left-context component.
- **`ContentVec` vs. `RMVPE` convergence beyond `2.0 s`**: Unlike RMVPE F0, `ContentVec` layer-12 Transformer embeddings (`misc/context-study/full_extra10.py`, `--chunk {0.1, 0.5, 1.0}`, LibriSpeech 3 speakers × 6 s, mean L2 distance vs. causal `Extra = 10 s`) continue shifting gradually beyond `2.0 s` across `Extra = 1..9 s`:
  - `chunk = 0.1 s`: `5.27 -> 4.27 -> 3.63 -> 3.16 -> 2.78 -> 2.45 -> 2.05 -> 1.70 -> 1.42`
  - `chunk = 0.5 s`: `4.06 -> 3.25 -> 2.71 -> 2.31 -> 2.01 -> 1.78 -> 1.50 -> 1.23 -> 0.99`
  - `chunk = 1.0 s`: `3.56 -> 2.88 -> 2.40 -> 2.08 -> 1.78 -> 1.59 -> 1.37 -> 1.05 -> 0.90`

  Capping at `2.0 s` prioritizes bounded real-time latency over multi-second offline feature convergence.
- **Perceptual evaluation scope**: Measurements above quantify F0 difference, voicing agreement, and inference latency on Japanese (JVS) and English (LibriSpeech) speech samples. Blind listening tests isolating `extra_frame_sec = 2.0 s` against `> 2.0 s` across singing or broader speaker sets have not been run.
