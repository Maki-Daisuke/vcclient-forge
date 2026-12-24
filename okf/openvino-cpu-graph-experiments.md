---
type: roadmap
title: "OpenVINO CPU Graph Experiments"
description: "Ordered ONNX rewrite experiments for five RVC components on Intel CPUs."
tags: [openvino, cpu, onnx, performance, benchmark]
timestamp: 2026-12-24T00:00:00Z
---

# OpenVINO CPU graph experiments

**Status** — Proposed experiments for Standard Mode on Intel CPUs. Forge currently exposes OpenVINO GPU and NPU. Keep the existing [CPU EP optimizations](./cpu-session-options-and-threading-rationale.md) as production controls. Evaluate [Boost](./boost-mode-architecture-and-ep-dispatch-rationale.md) separately after individual wins reproduce in the parallel pipeline.

## Starting evidence

Exploratory Windows runs used a Core Ultra 7 268V, ORT 1.24.4, OpenVINO EP 1.8.1 and synthetic input. Times below are warm medians in ms. These short runs guide the order of experiments. They exclude audio I/O and provide no listening results.

| Workload | CPU EP | OpenVINO CPU | Interpretation |
| --- | ---: | ---: | --- |
| ContentVec, 8,800 samples, unit12, FP32 | 31.47 | 23.96 | Compare each rewrite with this EP's own FP32 baseline. |
| Same input, Forge dynamic QUInt8 | 22.16 | 34.16 | CPU EP fused 74 MatMulInteger paths. ORT saw one OpenVINO partition. Internal kernel precision remains unknown. |
| amitaro, 100 ms chunk, 400 ms extra, parallel ContentVec + RMVPE | 113.31 | 96.60 | Only synthesis moved to OpenVINO. Repeats gave 122.58 vs 102.15. Both configurations missed deadlines. |

At 150 ms, synthesis on OpenVINO gave pipeline medians of 122.22 and 127.16 ms with dynamic inputs and 118.62 ms with fixed frame counts. Repeat in alternating order before attributing the difference to specialization. The original probes used temporary adaptations of [the CPU benchmark](../misc/benchmark_cpu_session_options.py). Its serial loop and legacy frame calculation cannot reproduce these pipeline numbers directly.

## Experiment queue

Run the first candidate for each component in order **C1 → H1 → R1 → F1 → S1**. Then test the remaining FP32 candidates individually, prioritizing measured bottlenecks. Try calibrated variants last. Each ID denotes a comparison with its own unchanged control. Record zero matches and compiler-eliminated work as such.

### ContentVec

The local opset 16 export has 98 MatMuls and three outputs. Walking input dependencies from each output gives the following counts for **both** embedders. The compiler may already skip unused branches.

| Required output | Channels | Reachable nodes | MatMul | Softmax |
| --- | ---: | ---: | ---: | ---: |
| `units9` | 256 | 675 | 74 | 9 |
| `unit12` | 768 | 871 | 97 | 12 |

- **C1 — Select one output.** Compare requesting only the required output on the full graph with keeping only that graph output and calling `prune_dead_nodes` as Boost does. Drop `unit12s`. Test both channel counts. Never substitute layer 9 for layer 12 to save time.
- **C2 — Fix audio length.** Set `audio=[1,convert_size]` before shape inference. Fold constant Shape/Gather/Concat/Reshape inputs. Compare dynamic and fixed inputs with and without C1 to isolate interaction.
- **C3 — Pack attention projections.** Where Q, K and V share an input, concatenate constant projection weights and biases, then Split before head reshaping. Preserve order, scales and transposes. Check whether fewer MatMuls offset the split cost.
- **C4 — Static INT8.** Insert calibrated QuantizeLinear/DequantizeLinear (QDQ) around constant-weight projections and feed-forward MatMuls. Start with per-output-channel signed weights and unsigned activations. Keep attention scores, Softmax and normalization FP32. Compare against OpenVINO FP32 and CPU EP dynamic QUInt8.

### Japanese HuBERT (rinna)

- **H1 — Repeat C1 on rinna.** Check reachability on the actual file and measure both outputs independently. Matching operator counts allow shared rewrite code. Weights, calibration ranges and results remain model-specific.
- **H2 — Repeat C2 and C3 separately.** Check Q/K/V consumers and dimensions before packing. Compare framewise features on Japanese speech, including silence and consonant onsets.
- **H3 — Canonicalize LayerNorm.** Match the 26 candidate ReduceMean pairs only when axes, variance, epsilon placement and affine terms agree. Test standard LayerNormalization with a validated opset 17 conversion. Use the converted graph alone as an extra control. Repeat on ContentVec if useful.
- **H4 — Repeat C4 with rinna calibration.** Exclude sensitive layers one at a time if feature drift concentrates near the selected output. Validate both direct synthesis and FAISS neighbor stability when an index is available.

### RMVPE

- **R1 — Specialize the aligned waveform.** Use `compute_rmvpe_window_spec` and the [existing alignment and history rules](./rmvpe-input-length-and-extra-frame-rationale.md). Fix the actual padded or sliced input length, then fold shape arithmetic and constant slices. Keep `threshold` live. Match the same right edge and output frame count.
- **R2 — Compare STFT implementations.** Replace the single constant-parameter, one-sided STFT with `rewrite_stft_nodes_to_conv1d`. Preserve padding, window, hop and bin order. Compare magnitudes before Log and F0 after decoding. The dense DFT may cost more than native STFT.
- **R3 — Fold decoder normalization.** Five BatchNormalization nodes follow ConvTranspose. Fold inference-mode scale and offset into constant weights and bias only for single-consumer outputs. Scale along the output-channel dimension of ConvTranspose weights, respecting groups. Leave the input normalization after Unsqueeze intact. Verify activations before the GRU.
- **R4 — Quantize the convolutional core.** Try calibrated QDQ on encoder Conv blocks first, then decoder Conv blocks separately. Keep STFT, GRU, logits and pitch decoding FP32. Check voiced decisions around the threshold.

### FCPE

- **F1 — Simplify control flow.** Specialize `audio=[1,N,1]` using the observed FCPE feed. Compare fixed shape alone against `fold_fcpe_squeeze_if` with the singleton dimension proven. Check the time and channel axes of `f0_hz`.
- **F2 — Compare STFT and Conv1D.** Use the same rewrite as R2. Compare both OpenVINO variants with Forge's existing CPU EP Conv1D path. Verify mel values and low-energy frames.
- **F3 — Simplify gating.** Test `rewrite_fcpe_splits_to_slices` on the six Split sites with known channel widths. Preserve gate order and Sigmoid inputs. Count remaining layout conversions and reject regressions.
- **F4 — Quantize selected Conv blocks.** Add calibrated QDQ to the repeated Conv blocks. Keep LayerNormalization, gating nonlinearities, ArgMax and local weighted pitch decoding FP32. Check octave errors and unvoiced leakage.

### RVC Synthesizer

Start both arms with [progressive trim](../backend/vcclient/device/rvc_trim_patch.py). The local amitaro v2 40k F0 export has 152 Conv and four ConvTranspose nodes. Other local exports include 256-channel F0 and 768-channel non-F0 graphs. Match by connectivity, ranks and attributes. Skip unsupported variants without changing the source model.

- **S1 — Specialize frame counts.** Set the time axis of `feats` and any `pitch` / `pitchf` to `trim_plan.enc_frames`. Preserve distinct flow and decoder lengths. For 100 ms + 400 ms extra in Standard F0 mode, verify 54 / 42 / 18 frames respectively.
- **S2 — Simplify masks.** Only if the caller guarantees full length, specialize `p_len` and fold Range/Less masks and constant Slice bounds. Test varying speaker IDs. Keep `sid`, latent noise and excitation randomness live.
- **S3 — Compare decoder layouts.** Test `rewrite_1d_conv_transpose_to_2d` on eligible upsamplers. Verify stride, padding, dilation, output padding and exact sample alignment after Squeeze. Measure reorder costs.
- **S4 — Isolate SineGen.** For F0 exports only, compare native 3D Resize with the [GPU compatibility rewrite](../backend/vcclient/device/openvino_patch.py) as a separate experiment. Check phase continuity, voiced transitions and harmonic energy. Keep the CPU baseline free of GPU workarounds.
- **S5 — Selective QDQ.** Start with encoder projections only. Test Flow independently if justified. Keep SineGen and the waveform decoder FP32 initially. Calibration must cover the actual voice weights, speakers and pitch range.

## Measurement and acceptance

1. **Bind explicitly.** Select the exact `ov_device=CPU` via [the provider helpers](../backend/vcclient/device/providers/openvino.py) and `add_provider_for_devices`. Disable CPU EP fallback and ORT graph optimizations for OpenVINO. Start with LATENCY, ACCURACY and one stream. Profile a separate run to verify placement. A single partition does not prove INT8 execution.
2. **Control inputs.** Preserve canonical ONNX files. Validate derived graphs with the ONNX checker. Record model digest, recipe, output, shapes, CPU, runtime versions, thread settings and cache state. Use [existing rewrite helpers](../backend/vcclient/device/rvc_boost.py) where compatible. Keep calibration and evaluation speakers disjoint.
3. **Measure.** Start at 100 and 150 ms with 400 ms extra. Replay identical windows in A/B then B/A order. Separate compilation and first inference from at least 10 warmups and 100 measured chunks per arm. Report p50/p95/p99, deadline misses, process CPU time and peak memory. Repeat promising results with paced parallel feature and pitch extraction, then synthesis.
4. **Verify quality.** Compare each rewrite with its own FP32 reference on silence, speech, pitch sweeps and chunk boundaries. Record shape, finite values, max absolute error and framewise cosine for features, voiced/unvoiced disagreement and cents error on jointly voiced frames for F0. For stochastic synthesis compare repeated baseline variation, output length, RMS, spectral bands, seam artifacts and listening samples. Set tolerances from baseline variation before ranking variants.
5. **Decide.** Keep a candidate only when improvements exceed run-to-run variation, quality passes and pipeline tail latency and deadline misses remain acceptable. A microbenchmark win can disappear behind parallel work. Record negative results before combining winners.

| ID / model / shape | Control → variant | p50 / p95 / p99 (ms) | Misses / runs | CPU / memory / startup | Quality / placement | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| C1 / ContentVec / 8,800 samples / units9 | Full → pruned | Pending | — | — | — | First experiment |
