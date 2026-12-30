---
type: roadmap
title: "OpenVINO CPU Graph Experiments"
description: "Ordered ONNX rewrite experiments for five RVC components on Intel CPUs."
tags: [openvino, cpu, onnx, performance, benchmark]
timestamp: 2026-12-24T00:00:00Z
---

# OpenVINO CPU graph experiments

**Implemented** — Select `[OpenVINO] CPU (QDQ)` manually when the plugin exposes an exact CPU target and the runtime exact-INT8 probe (`supports_int8_qdq()`) passes (VNNI-capable CPUs); non-VNNI AVX2 CPUs stay FP32 and appear as `[OpenVINO] CPU` to avoid `VPMADDUBSW` 16-bit saturation overflow. Existing CPU EP settings and automatic selection are unchanged. Results below describe the experiments that informed this implementation.

Standard runs ContentVec and pitch in parallel, retaining live formant adjustment and optional retrieval. Boost fuses the same prepared modules with fixed formant and optional in-graph SQ8 retrieval. Both use native STFT and FP32 synthesis with eligible 1D transposed convolutions promoted to 2D.

[Module preparation](../backend/vcclient/device/providers/openvino_cpu.py) matches SHA-256 against [offline calibration](../backend/vcclient/device/providers/openvino_bounds.py). When `supports_int8_qdq()` passes (a 1-node `u8 × s8` probe confirming `255 * 127 * 2 = 64770` rather than saturated `32767`), ContentVec transformer projections, RMVPE decoder convolutions and FCPE Conformer convolutions use static U8/S8 QDQ; otherwise they keep FP32 while retaining output pruning and static input shapes. AstraF0 keeps FP32 with 2D `ConvTranspose`, `Conv1D` STFT, and static `ORT_ENABLE_BASIC` constant folding. Rinna and unrecognized module versions keep FP32. Derived graphs are cached under the OpenVINO cache. Originals stay unchanged.

Regenerate bounds with `uv run --project backend python misc/calibrate_openvino_cpu.py` using local JVS001. All settings reuse the 150 ms / 400 ms calibration. No recording is required or bundled for inference. Listening tests covered one voice without retrieval. Other speakers, settings and index matches can differ.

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

## First pass on Intel Core Ultra 7 268V

Run [the benchmark](../misc/benchmark_openvino_cpu.py) from the repository root with the backend environment, local modules and the amitaro v2 40k F0 model installed.

```powershell
uv run --project backend python misc/benchmark_openvino_cpu.py C1 H1 R1 F1 S1
```

The default inputs are local, untracked `misc/context-study/audio/jvs001.wav` through `jvs003.wav`. Pass `--audio` followed by mono speech paths to substitute clips. The harness concatenates the resampled 16 kHz clips and replays the first 100 windows at each hop. JSON in `tmp_dir/ov-cpu/` records model hashes, shapes, session creation, first call, CPU time, placement, numerical differences and timing distributions.

Windows 11, ORT 1.24.4, OpenVINO EP 1.8.1, automatic OpenVINO thread count, 400 ms extra. Each block used 10 warmups and 100 timed calls. Cells show **control → variant**, with the two block results separated by a slash, in ms. Run order was ABBA (ABCCBA for FCPE, C adds If folding to B). Misses count individual calls exceeding the chunk length out of 200 per arm. Each profiled graph ran as one OpenVINO CPU partition.

| Experiment | Chunk | p50 | p95 | p99 | Misses |
| --- | ---: | --- | --- | --- | ---: |
| C1 unit12 pruned | 100 | 23.6/23.59 → 25.44/24.68 | 28.35/28.62 → 31.01/28.21 | 32.41/33.44 → 36.42/30.91 | 1 → 0 |
| C1 units9 pruned | 100 | 23.64/25.16 → 20.24/20.25 | 25.67/31.73 → 23.04/23.29 | 27.28/32.61 → 24.5/25.06 | 0 → 0 |
| C1 unit12 pruned | 150 | 26.19/27.37 → 28.94/30.1 | 39.77/35.68 → 37.31/37.97 | 44.93/37.53 → 38.6/43.11 | 0 → 0 |
| C1 units9 pruned | 150 | 25.83/25.79 → 21.33/21.44 | 34.82/34.29 → 28.21/29.0 | 52.82/39.95 → 29.3/30.53 | 0 → 0 |
| F1 f0_hz fixed | 100 | 4.87/5.29 → 4.72/4.85 | 6.35/6.61 → 6.04/5.99 | 6.53/6.82 → 6.62/6.79 | 0 → 0 |
| F1 f0_hz folded | 100 | 4.87/5.29 → 4.81/4.83 | 6.35/6.61 → 6.2/5.99 | 6.53/6.82 → 6.56/7.06 | 0 → 0 |
| F1 f0_hz fixed | 150 | 5.38/5.76 → 5.25/5.38 | 6.61/6.91 → 6.61/6.42 | 7.3/7.14 → 7.54/6.96 | 0 → 0 |
| F1 f0_hz folded | 150 | 5.38/5.76 → 5.37/5.34 | 6.61/6.91 → 6.55/6.39 | 7.3/7.14 → 7.41/6.57 | 0 → 0 |
| H1 unit12 pruned | 100 | 26.9/28.41 → 27.72/28.03 | 39.35/40.69 → 38.62/34.49 | 42.27/43.15 → 45.05/37.99 | 1 → 0 |
| H1 units9 pruned | 100 | 24.99/27.74 → 21.83/22.5 | 32.47/32.86 → 27.28/27.73 | 34.08/35.58 → 28.8/30.13 | 0 → 0 |
| H1 unit12 pruned | 150 | 28.68/30.63 → 29.27/29.72 | 35.02/36.83 → 39.84/38.32 | 37.35/43.75 → 44.63/45.48 | 0 → 0 |
| H1 units9 pruned | 150 | 29.95/29.87 → 24.67/24.91 | 41.45/39.84 → 32.49/30.72 | 49.75/45.53 → 42.86/32.48 | 0 → 0 |
| R1 pitchf fixed | 100 | 8.55/8.75 → 8.35/8.01 | 10.5/9.98 → 9.62/9.69 | 10.71/11.02 → 9.98/11.02 | 0 → 0 |
| R1 pitchf fixed | 150 | 8.69/8.48 → 8.25/7.82 | 10.04/10.29 → 9.68/9.41 | 10.52/10.65 → 10.57/9.95 | 0 → 0 |
| S1 audio fixed | 100 | 67.26/64.63 → 62.47/61.16 | 82.78/76.72 → 69.29/66.95 | 124.54/87.21 → 70.59/69.5 | 2 → 0 |
| S1 audio fixed | 150 | 84.51/83.15 → 80.65/82.27 | 94.49/88.94 → 86.94/94.46 | 99.17/90.96 → 91.32/109.71 | 0 → 1 |

- **C1/H1** — Keep pruning for further testing on `units9` only. Both models improved on every paired median and p95 there. `unit12` kept all 12 attention layers and showed no consistent benefit. Every tested feature tensor matched exactly.
- **R1** — Both chunk sizes produced 4,960-sample RMVPE inputs. Fixing that dimension saved 0.20–0.74 ms on paired medians. This tests one aligned length. Shape folding was left to the compiler.
- **F1** — Fixed input alone gave a small median improvement. Folding the If added no repeatable benefit. Both pitch models returned identical Hz values with zero voicing flips.
- **S1** — Replay the same CPU ContentVec and rolling RMVPE features with progressive trim in both arms. Fixing 54 frames improved 100 ms p95 in both orders. At 58 frames the second 150 ms p95 regressed and one call missed its deadline. Relative to the first dynamic run, maximum absolute RMS changes were 0.13 dB for fixed and 0.10 dB for repeated dynamic. Across four equal FFT bands the corresponding maxima were 0.62 and 0.49 dB. These stochastic differences need more repetitions and listening checks.

These are isolated component measurements. Peak memory, seams, listening quality and paced pipeline performance remain unverified. No runtime default changed.

## Second pass on the same system

Run `uv run --project backend python misc/benchmark_openvino_cpu.py C2 H2 H2Q R2 F2 S2`. Same inputs and settings as the first pass except S2 alternates speaker IDs 0 and 1. Each cell gives **p50 / p95 in ms**, averaging the two block percentiles (forward and reverse order, 100 timed windows each). Compare arms within rows. Absolute times drifted during the run. All OpenVINO sessions were checked separately for single-partition placement.

### Input specialization

C2 and H2 set the audio length to 8,800 or 9,600 samples. OpenVINO handles constant folding. Compare the first two columns of times for full graphs and the last two for pruned graphs.

| Model / output | Chunk | Dynamic | Fixed | Pruned | Pruned + fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 unit12 | 100 | 24.47 / 29.28 | 23.76 / 27.97 | 24.09 / 27.40 | 23.65 / 26.86 |
| C2 units9 | 100 | 24.17 / 30.11 | 23.26 / 26.26 | 19.69 / 22.02 | 19.65 / 25.43 |
| C2 unit12 | 150 | 28.45 / 40.79 | 27.39 / 34.54 | 28.38 / 40.47 | 27.81 / 34.22 |
| C2 units9 | 150 | 26.63 / 34.05 | 26.05 / 33.07 | 22.58 / 32.82 | 22.18 / 29.83 |
| H2 unit12 | 100 | 27.77 / 35.01 | 27.73 / 34.05 | 28.48 / 35.60 | 28.44 / 34.57 |
| H2 units9 | 100 | 27.04 / 33.83 | 27.01 / 33.67 | 23.24 / 29.34 | 23.01 / 28.75 |
| H2 unit12 | 150 | 29.29 / 34.77 | 28.74 / 34.96 | 35.15 / 44.49 | 30.61 / 33.18 |
| H2 units9 | 150 | 29.01 / 36.23 | 29.22 / 36.84 | 25.00 / 31.38 | 24.88 / 34.47 |

**C2/H2** — Retain pruning for `units9`. Fixing its length after pruning saved at most 0.40 ms on averaged medians and sometimes raised p95. The apparent H2 `unit12` gain at 150 ms depends on one slow pruned block (39.92 vs 30.37 ms on repeat). The maximum absolute feature difference from fixing shapes was 0.000168 for ContentVec and 0.000257 for rinna. Mean framewise cosine rounded to 1.0. Keep dynamic inputs until a paced test shows a reliable gain.

### Operator rewrites

| Test | Chunk | Control | Rewrite | CPU EP Conv1D |
| --- | ---: | ---: | ---: | ---: |
| F2 f0_hz | 100 | 4.23 / 5.88 | 4.16 / 5.66 | 6.83 / 8.90 |
| F2 f0_hz | 150 | 4.97 / 6.74 | 4.93 / 6.44 | 7.70 / 9.85 |
| H2Q unit12 | 100 | 27.17 / 32.96 | 29.29 / 31.95 | — |
| H2Q units9 | 100 | 22.73 / 26.60 | 23.07 / 28.86 | — |
| H2Q unit12 | 150 | 28.29 / 33.33 | 30.57 / 33.19 | — |
| H2Q units9 | 150 | 23.78 / 28.92 | 25.40 / 28.97 | — |
| R2 pitchf | 100 | 7.56 / 9.23 | 7.45 / 9.17 | — |
| R2 pitchf | 150 | 7.91 / 9.99 | 7.63 / 9.34 | — |
| S2 audio | 100 | 61.75 / 74.76 | 61.87 / 71.03 | — |
| S2 audio | 150 | 81.18 / 87.82 | 81.54 / 85.33 | — |

- **H2Q** — Compare pruned dynamic rinna with the same graph packing each layer's Q/K/V weights and biases into one MatMul, Add and Split. Features matched exactly. Averaged medians increased for all four rows, including about 8% on `unit12`. Skip packing for this export.
- **R2/F2** — Compare fixed native STFT with fixed Conv1D DFT on OpenVINO. Both implementations used the same right edge. Pre-log mel relative L2 error stayed below 4e-7 and the silence probe matched exactly. Maximum pitch difference was below 0.00037 Hz with zero voicing flips. The small median savings changed sign in individual blocks. Prefer native STFT for simplicity.
- **FCPE control** — Forge's CPU EP path uses dynamic Conv1D and four threads here. Native OpenVINO with fixed inputs took 35–38% less time. This comparison changes both EP and graph. Test CPU EP with the same shapes before attributing the gap to a specific optimization. Per 100 windows, CPU EP produced 388 / 298 non-finite raw bins at 100 / 150 ms, of which 383 / 294 survived right alignment. Both OpenVINO variants had zero. After the standard FCPE zero replacement and clamp, the CPU control agreed on voicing and differed by at most 0.00043 Hz. Timing excludes this cleanup.
- **S2** — Compare S1 fixed inputs against constant all-one encoder and trimmed flow masks with full `p_len`. Check both original masks using IDs 0 and 1 before pruning. Keep speaker lookup and synthesis noise live. Median time did not improve. At 100 ms the masks missed 3/200 deadlines vs 2/200 for the control. Maximum absolute RMS and band changes were 0.037 and 0.70 dB, compared with 0.047 and 0.48 dB for repeated controls. Keep the original masks.

These 10,800 timed calls measure components only. No production change follows from this pass. The most promising follow-up is to replay FCPE under parallel feature extraction and measure whole-pipeline deadlines.

## Third pass on the same system

Run `uv run --project backend python misc/benchmark_openvino_cpu.py C3 H3 R3 F3 S3`, then repeat `S3 --reverse`. The second run reverses both session creation and execution order, saving separate JSON files. Same JVS replay, chunk sizes, 400 ms extra and FP32 settings as before. The main run covers 6,400 timed calls and the repeat adds 800. Cells show the mean of two block percentiles as **p50 / p95 in ms**. All timed variants were separately verified as single OpenVINO CPU partitions.

| Test | Chunk | Control | Opset 17 only | Rewrite |
| --- | ---: | ---: | ---: | ---: |
| C3 unit12 | 100 | 23.64 / 26.72 | — | 24.09 / 26.86 |
| C3 units9 | 100 | 19.57 / 21.77 | — | 19.81 / 22.13 |
| C3 unit12 | 150 | 26.31 / 37.82 | — | 25.56 / 33.33 |
| C3 units9 | 150 | 21.25 / 28.86 | — | 21.43 / 30.81 |
| F3 f0_hz | 100 | 4.55 / 6.27 | — | 4.60 / 5.93 |
| F3 f0_hz | 150 | 4.98 / 6.55 | — | 5.14 / 6.52 |
| H3 unit12 | 100 | 26.71 / 32.92 | 26.87 / 34.28 | 27.16 / 34.65 |
| H3 units9 | 100 | 21.54 / 26.80 | 21.48 / 27.54 | 21.41 / 28.65 |
| H3 unit12 | 150 | 29.16 / 38.07 | 29.26 / 37.46 | 29.76 / 37.43 |
| H3 units9 | 150 | 24.57 / 33.58 | 24.72 / 31.40 | 24.59 / 32.75 |
| R3 pitchf | 100 | 7.97 / 11.11 | — | 9.37 / 14.22 |
| R3 pitchf | 150 | 7.56 / 9.08 | — | 7.83 / 9.75 |
| S3 audio | 100 | 62.03 / 71.97 | — | 60.18 / 64.94 |
| S3 audio | 150 | 81.34 / 99.00 | — | 78.34 / 84.22 |
| S3 repeat | 100 | 64.08 / 71.56 | — | 59.09 / 73.61 |
| S3 repeat | 150 | 81.74 / 86.69 | — | 79.89 / 86.91 |

- **C3** — Pack the Q/K/V projections of pruned ContentVec. Both outputs matched exactly. Only `unit12` at 150 ms showed a lower average median and that advantage reversed with order. Keep separate projections.
- **H3** — Compare pruned rinna at opset 16, the same model converted to 17, then standard LayerNormalization on the last axis with the original epsilon and affine parameters. All outputs matched exactly. Differences from the conversion-only control were below 0.51 ms on averaged medians. No consistent latency win.
- **R3** — Fold five decoder BatchNormalization operations into bias-free ungrouped ConvTranspose weights and new biases. The relative L2 difference at the GRU input was below 2.1e-7. Pitch differed by less than 0.00031 Hz with zero voicing flips. All four paired medians regressed. Retain the original graph.
- **F3** — Replace six FCPE Split nodes with Slice on the fixed native STFT path. No non-finite values or pitch differences. Median time increased slightly in all four pairs. Keep Split.
- **S3** — Promote all four 1D ConvTranspose stages to 2D with a singleton axis in the fixed, progressively trimmed amitaro graph. Control always denotes 1D, including repeat rows. All eight paired medians improved. Across four blocks per arm the mean median fell from 63.06 to 59.64 ms at 100 ms (5.4%) and 81.54 to 79.11 ms at 150 ms (3.0%). Process CPU time per call fell from 226.64 to 215.59 ms and 296.76 to 291.02 ms respectively. At 100 ms, deadline misses went from 1 to 2 out of 400, and at 150 ms from 1 to 0. The repeat did not reliably improve p95. Treat this as a candidate for paced pipeline testing.

For S3 the timed models retained their random operations. In separate untimed copies, replaying the same random tensors in both graphs on every tenth window produced aligned 7,200 and 9,600 sample outputs with a maximum absolute difference below 3.2e-6. This checks numerical alignment for one export. Listening, seam checks, other voice models and end-to-end deadlines remain open.

## Fourth pass — static quantization and SineGen

Use the same CPU, runtime and timing protocol as above. Run from the repository root with local speech files. For this pass the **first** file supplies 24 evenly spaced calibration windows (JVS001). The 100 evaluation windows per block come from the concatenated JVS002 and JVS003 recordings. S5 uses separate rolling pitch histories for calibration and evaluation. Compare within rows because the clips and machine load differ from earlier passes.

```powershell
uv run --project backend python misc/benchmark_openvino_cpu.py C4 H4 R4 F4 S4 S5
uv run --project backend python misc/benchmark_openvino_cpu.py H4F --chunks 100
uv run --project backend python misc/benchmark_openvino_cpu.py C4 --chunks 100 --index "<local 256-channel ContentVec index>"
```

ORT static MinMax calibration on CPU inserts QDQ with unsigned 8-bit activations and per-channel signed 8-bit constant weights. The benchmark checks that every selected weight passes through DequantizeLinear. Each OpenVINO graph ran in one partition with CPU fallback disabled. This verifies placement, not the instruction precision of every kernel. Calibration, graph generation and compilation are outside timed calls.

### Embedder latency versus feature drift

C4 and H4 use pruned dynamic-shape FP32 controls and quantize the 54 or 72 constant-weight Transformer projections in the retained 9 or 12 layers. The feature extractor and final projection stay FP32. H4F limits QDQ to the feed-forward sublayers. The CPU control uses Forge's existing dynamic QUInt8 graph. Times are **p50 / p95 in ms**, averaged over forward and reverse blocks. Cosine is the framewise similarity to OpenVINO FP32 on the same input, shown as mean / fifth percentile. Larger is closer.

| Test | Chunk | OV FP32 | OV QDQ | CPU dynamic | QDQ cosine | CPU cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 unit12 | 100 | 24.95 / 30.68 | 15.53 / 19.86 | 22.43 / 25.43 | 0.9548 / 0.8791 | 0.9867 / 0.9652 |
| C4 units9 | 100 | 19.55 / 23.47 | 13.12 / 15.16 | 21.84 / 23.85 | 0.9855 / 0.9733 | 0.9934 / 0.9845 |
| C4 unit12 | 150 | 26.67 / 36.78 | 16.65 / 23.40 | 24.32 / 27.84 | 0.9522 / 0.8770 | 0.9861 / 0.9627 |
| C4 units9 | 150 | 22.06 / 29.28 | 14.72 / 19.67 | 23.49 / 26.96 | 0.9818 / 0.9679 | 0.9941 / 0.9860 |
| H4 unit12 | 100 | 27.30 / 33.01 | 17.98 / 21.96 | 25.09 / 29.57 | 0.9350 / 0.6951 | 0.9801 / 0.9532 |
| H4 units9 | 100 | 22.25 / 29.37 | 14.93 / 20.46 | 24.90 / 29.14 | 0.8956 / 0.6206 | 0.9791 / 0.9478 |
| H4 unit12 | 150 | 30.24 / 40.83 | 21.08 / 23.78 | 29.61 / 31.93 | 0.9311 / 0.5979 | 0.9720 / 0.8735 |
| H4 units9 | 150 | 24.94 / 30.42 | 17.40 / 22.58 | 30.43 / 35.12 | 0.9026 / 0.6696 | 0.9775 / 0.9210 |
| H4F unit12 | 100 | 28.35 / 38.79 | 23.99 / 29.27 | 28.18 / 30.57 | 0.9437 / 0.7437 | 0.9801 / 0.9532 |
| H4F units9 | 100 | 23.34 / 27.16 | 20.25 / 22.25 | 27.35 / 29.96 | 0.9092 / 0.7165 | 0.9791 / 0.9478 |

- **C4/H4** — Static QDQ reduced the averaged median by 28–43% relative to CPU dynamic QUInt8 across eight comparisons. QDQ also lowered p95 in all eight. The larger drift is especially visible in rinna's lower tail. The production CPU comparison includes full-graph versus pruned execution and different quantization coverage. Only the two OpenVINO arms isolate the QDQ effect.
- **H4F** — Excluding attention from quantization improved the 100 ms fifth-percentile cosine from 0.621 to 0.717 on layer 9 and 0.695 to 0.744 on layer 12. Both remain well below CPU dynamic. Avoid automatic substitution.
- **Index probe** — A separate C4 100 ms repeat queried all 2,700 layer-9 frame vectors against the local 256-channel Iroha ContentVec index. Top-1 IDs matched FP32 on 73.96% with QDQ and 81.63% with CPU dynamic. Different IDs can refer to similar vectors. This diagnostic measures retrieval changes, not audible quality. No matching rinna index was available.

### Pitch and synthesis

All controls below use fixed shapes. R4 quantizes the 45 encoder or 45 decoder Conv nodes separately. F4 targets 18 FCPE Conformer convolutions. Both retain the native STFT. S4 tests only the GPU SineGen Resize rank workaround. S5 applies QDQ to 38 encoder Conv/MatMul operations, keeping Flow and the waveform decoder in FP32. Both synthesis arms retain progressive trim.

| Test | Chunk | OV FP32 | Rewrite (R4 encoder) | R4 decoder |
| --- | ---: | ---: | ---: | ---: |
| F4 f0_hz | 100 | 4.13 / 5.91 | 2.25 / 4.09 | — |
| F4 f0_hz | 150 | 4.85 / 6.46 | 2.39 / 4.72 | — |
| R4 pitchf | 100 | 7.59 / 9.16 | 6.69 / 8.54 | 6.37 / 8.10 |
| R4 pitchf | 150 | 8.31 / 13.46 | 7.05 / 10.33 | 6.48 / 7.89 |
| S4 audio | 100 | 71.09 / 85.06 | 70.16 / 87.36 | — |
| S4 audio | 150 | 93.34 / 105.98 | 89.69 / 97.12 | — |
| S5 audio | 100 | 66.62 / 71.79 | 66.02 / 73.78 | — |
| S5 audio | 150 | 90.24 / 97.26 | 87.59 / 93.97 | — |

F0 errors below use one pass over the 100 evaluation windows. Overlapping windows repeat some speech. Count voicing disagreements separately from absolute cents error on jointly voiced frames. No paired error exceeded 1,100 cents.

| Test | Chunk | Voicing flips / frames | p95 cents | Max cents |
| --- | ---: | ---: | ---: | ---: |
| F4 qdq | 100 | 28 / 5500 | 5.35 | 209.63 |
| F4 qdq | 150 | 26 / 6000 | 5.04 | 168.13 |
| R4 encoder | 100 | 6 / 3200 | 1.60 | 19.29 |
| R4 decoder | 100 | 9 / 3200 | 0.81 | 16.64 |
| R4 encoder | 150 | 4 / 3200 | 1.59 | 75.16 |
| R4 decoder | 150 | 4 / 3200 | 0.79 | 37.09 |

- **R4/F4** — Decoder-only R4 offered a better speed and pitch-error tradeoff than encoder-only, with three extra voicing disagreements at 100 ms. F4 roughly halved inference time but changed 0.43–0.51% of voicing decisions and shifted some jointly voiced frames by more than a semitone. Retain FP32 as the reference. Verify voiced transitions in longer recordings before adopting either.
- **S4** — The matched-noise probe reproduced the waveform exactly at both lengths. At 100 ms the p95 increased and the median advantage reversed with order. At 150 ms both blocks improved. Keep this optional pending broader testing.
- **S5** — The averaged median fell by 0.9% at 100 ms and 2.9% at 150 ms. The controlled probe binds random tensors by name because QDQ can reorder nodes. Over ten matched windows per length, relative waveform L2 error was 4.31% and 4.30% respectively, with absolute band energy changes below 0.14 dB. The modest savings do not justify enabling this by default.

The 19 completed result files cover 10,200 timed calls, including the retrieval repeat and H4F. No application defaults changed. One calibration speaker, two evaluation speakers, one retrieval index and one synthesis model limit generalization. These component checks do not measure perceived voice quality or end-to-end latency. Next compare parallel FCPE and RMVPE with the existing CPU embedder and fixed OpenVINO synthesis. Evaluate wider, representative calibration and converted speech before adopting QDQ.

## Paced conversion through VoiceChanger

[Pipeline harness](../misc/benchmark_openvino_pipeline.py) on the same Core Ultra 7 268V. Each call to `VoiceChanger.convert_chunk` takes 48 kHz float32 input through resampling, overlapping ContentVec and F0 inference, rolling pitch history, trimmed amitaro v2 40k synthesis, SOLA/crossfade and 48 kHz output resampling. The benchmark routes session creation only. All arms use Standard Mode with 400 ms extra, zero pitch/formant shift, no FAISS, filters, RNNoise, monitoring or recording. Each timed chunk must pass the gate and return the expected sample count. No PortAudio, device buffering, transport, GUI or startup time is included.

```powershell
uv run --project backend python misc/benchmark_openvino_pipeline.py
uv run --project backend python misc/benchmark_openvino_pipeline.py --chunks 100 --routes ccc cco qco qqo --count 12 --rotate --name rotated
```

Routes list **ContentVec / pitch / synthesis** in order. `c` uses the current CPU EP recipe, including dynamic QUInt8 ContentVec and FCPE Conv1D. `o` uses OpenVINO CPU FP32 with output pruning for ContentVec, fixed native STFT for pitch and S3 fixed-shape 2D ConvTranspose for synthesis. `q` uses OpenVINO CPU with the fourth-pass static QDQ recipes (C4, R4 decoder or F4). Calibration uses JVS001. Evaluation speech is JVS002 and JVS003 resampled from the benchmark's 16 kHz stream to 48 kHz.

The main run replays the same speech across routes within each block. It uses 50 timed chunks from the start of the recording in forward order, then 50 from the end in reverse order, each after six warmups. The second pass changes both speech and machine state. Pool the 100 individual durations, not block percentiles. **Over** counts calls taking longer than one chunk. **Late** counts completions after the next scheduled arrival, including accumulated delay. The clock resets between blocks and never drops chunks. CPU time is process-wide ms per chunk across threads. Raw durations and scheduled response times are in `tmp_dir/ov-cpu/pipeline-{100,150}.json`.

| Chunk | Pitch | Route | p50 ms | p95 ms | p99 ms | CPU ms | Over | Late |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | rmvpe | ccc | 128.56 | 155.84 | 163.09 | 528.12 | 71 | 99 |
| 100 | rmvpe | cco | 107.07 | 138.19 | 146.93 | 431.25 | 62 | 63 |
| 100 | rmvpe | coo | 110.08 | 124.39 | 177.16 | 427.19 | 67 | 83 |
| 100 | rmvpe | cqo | 106.35 | 117.53 | 123.39 | 410.62 | 76 | 100 |
| 100 | rmvpe | ooo | 117.1 | 155.26 | 216.19 | 405.78 | 100 | 100 |
| 100 | rmvpe | qoo | 106.25 | 120.96 | 130.38 | 367.81 | 71 | 99 |
| 100 | rmvpe | qqo | 97.49 | 112.79 | 118.55 | 339.69 | 31 | 57 |
| 100 | fcpe | ccc | 131.6 | 159.06 | 183.91 | 505 | 79 | 90 |
| 100 | fcpe | cco | 105.26 | 114.45 | 116.33 | 406.56 | 64 | 69 |
| 100 | fcpe | coo | 106.49 | 122.63 | 140.23 | 397.5 | 71 | 95 |
| 100 | fcpe | cqo | 104.15 | 112.7 | 122.05 | 383.75 | 71 | 94 |
| 100 | fcpe | ooo | 113.81 | 123.49 | 129.75 | 396.4 | 100 | 100 |
| 100 | fcpe | qoo | 97.49 | 113.33 | 116.12 | 341.41 | 31 | 62 |
| 100 | fcpe | qqo | 93.05 | 108.13 | 116.36 | 335.62 | 23 | 34 |
| 150 | rmvpe | ccc | 163.76 | 186.39 | 204.08 | 659.07 | 59 | 59 |
| 150 | rmvpe | cco | 135.48 | 154.94 | 164.13 | 575 | 11 | 18 |
| 150 | rmvpe | coo | 132.79 | 144.37 | 149.78 | 548.91 | 1 | 2 |
| 150 | rmvpe | cqo | 131.96 | 143.52 | 149.16 | 538.44 | 1 | 1 |
| 150 | rmvpe | ooo | 136.68 | 148.94 | 154.65 | 488.12 | 4 | 6 |
| 150 | rmvpe | qoo | 128.95 | 150.33 | 167.4 | 456.09 | 6 | 12 |
| 150 | rmvpe | qqo | 121.9 | 135.88 | 139.33 | 437.19 | 0 | 0 |
| 150 | fcpe | ccc | 160.68 | 181.94 | 187.74 | 653.75 | 76 | 89 |
| 150 | fcpe | cco | 131.18 | 142.91 | 150.4 | 538.12 | 2 | 3 |
| 150 | fcpe | coo | 131.19 | 141.81 | 159.59 | 532.82 | 2 | 2 |
| 150 | fcpe | cqo | 127 | 140.82 | 146.94 | 485.94 | 1 | 1 |
| 150 | fcpe | ooo | 146.54 | 189.52 | 207.36 | 517.03 | 39 | 63 |
| 150 | fcpe | qoo | 120.17 | 140.98 | 150.64 | 427.65 | 2 | 2 |
| 150 | fcpe | qqo | 121.09 | 136.69 | 139.52 | 428.9 | 1 | 1 |

**Main findings.** Keeping the existing CPU embedder and moving pitch and synthesis to OpenVINO FP32 (`coo`) cut pooled medians by 18.9% (RMVPE) and 18.4% (FCPE) at 150 ms, with 2 late completions per 100 for each. The same route missed 83 and 95 at 100 ms. With both QDQ stages (`qqo`), the 100 ms medians fell below 100 ms, but p95 remained above 108 ms with 57 and 34 late completions respectively. At 150 ms `qqo` met 100/100 RMVPE and 99/100 FCPE deadlines. FCPE's `qoo` median was marginally lower than `qqo` despite retaining FP32 pitch. The component benchmark's F0 gains do not add directly to elapsed time when feature extraction and pitch overlap.

**Order sensitivity.** CPU baseline block medians at 100 ms changed from 99.41 to 146.39 ms for RMVPE and 100.72 to 141.77 ms for FCPE. At 150 ms they changed from 135.60 to 177.17 ms and 150.15 to 169.70 ms. No clock or temperature telemetry was captured. The pooled differences describe this run and should not be interpreted as hardware-independent speedups.

### Short counterbalanced check

The second command tests the isolated effect of moving ContentVec to QDQ with pitch still on CPU (`cco` → `qco`). Four 12-chunk blocks rotate route order so each occupies each position once per estimator. Each route sees the same four speech excerpts with six warmups per block. Both counts are out of 48. Short blocks reset accumulated lag more often, so compare late counts only within this table.

| Chunk | Pitch | Route | p50 ms | p95 ms | p99 ms | CPU ms | Over | Late |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | rmvpe | ccc | 132.32 | 140.48 | 141.56 | 532.55 | 40 | 44 |
| 100 | rmvpe | cco | 105.58 | 115 | 124.15 | 428.06 | 35 | 37 |
| 100 | rmvpe | qco | 101.23 | 108.28 | 118.62 | 386.39 | 31 | 34 |
| 100 | rmvpe | qqo | 97.95 | 103.73 | 106.97 | 353.84 | 11 | 20 |
| 100 | fcpe | ccc | 130.7 | 140.62 | 142.52 | 508.46 | 38 | 40 |
| 100 | fcpe | cco | 99.85 | 109.18 | 113.47 | 404.95 | 23 | 31 |
| 100 | fcpe | qco | 97.77 | 114.67 | 126.25 | 384.76 | 16 | 29 |
| 100 | fcpe | qqo | 93.29 | 105.77 | 114.07 | 327.8 | 9 | 14 |

Moving synthesis alone reduced median time by 20.2% with RMVPE and 23.6% with FCPE. Replacing CPU dynamic ContentVec with QDQ on top of that saved only 4.35 and 2.08 ms respectively. FCPE p95 increased for that step. With QDQ on both branches, median reductions reached 26.0% and 28.6% relative to CPU, but neither p95 reached 100 ms.

**Decision** — Prioritize `coo` at 150 ms for a quality-preserving validation run before changing defaults. It keeps the existing CPU embedding recipe and adds no new quantization. Keep `qqo` experimental given the fourth-pass feature drift and pitch changes. No configuration demonstrated reliable 100 ms deadlines here. Test longer sessions with multiple models, listening checks and real device buffering before setting a latency target.

## OpenVINO CPU Boost versus parallel Standard Mode

[Boost harness](../misc/benchmark_openvino_boost.py) uses the same paced conversion setup on the 268V. Run `uv run --project backend python misc/benchmark_openvino_boost.py` and repeat with `--qdq`. All three stages use OpenVINO CPU. `ooo` uses FP32 and `qqo` quantizes selected ContentVec and pitch layers only. This is a benchmark-only CPU path.

- **S** runs three Standard sessions with overlapping ContentVec and pitch, reserving synthesis context for up to +3 semitones of formant shift.
- **M** keeps the parallel sessions but fixes ContentVec length, applies the same eligible FCPE Split rewrites and trims for zero formant shift. Flow/decoder frames drop from 42/18 to 40/16 at 100 ms and 48/24 to 45/21 at 150 ms.
- **B** uses the Boost builder and runner with one ONNX graph, fixed length, I/O binding and no separate pitch worker. M to B estimates the additional effect of this execution path, including scheduling and data movement. It cannot isolate individual kernel fusions.

Three held-out audio segments, rotating S/M/B order, six warmups then 16 timed calls per segment and mode. Times are pooled p50 / p95 in ms. Savings use p50. Late counts include backlog within each segment. Compare within rows only. The machine ran substantially faster than in the previous experiment.

| Chunk ms | Pitch | Route | S | M | B | B saves vs S | B saves vs M | Late / 48 S/M/B | CPU ms/chunk S/M/B |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 100 | fcpe | ooo | 81.88 / 99.34 | 84.17 / 94.43 | 79.54 / 92.65 | 2.9% | 5.5% | 2 / 2 / 1 | 318 / 304.4 / 299.5 |
| 100 | fcpe | qqo | 72.06 / 78.07 | 68.99 / 86.08 | 68.09 / 76.16 | 5.5% | 1.3% | 0 / 0 / 0 | 253.3 / 253.3 / 243.2 |
| 100 | rmvpe | ooo | 86.32 / 104.32 | 86.47 / 96.42 | 82.64 / 102.25 | 4.3% | 4.4% | 5 / 1 / 7 | 313.8 / 307 / 307.6 |
| 100 | rmvpe | qqo | 73.87 / 89.15 | 69.72 / 79.89 | 70.02 / 83.87 | 5.2% | -0.4% | 1 / 1 / 0 | 270.8 / 257.5 / 256.2 |
| 150 | fcpe | ooo | 111.9 / 133.34 | 98.34 / 117.4 | 98.36 / 111.73 | 12.1% | 0.0% | 1 / 0 / 0 | 387 / 345.4 / 345.7 |
| 150 | fcpe | qqo | 90.87 / 105.94 | 83.01 / 107.52 | 84.48 / 116.76 | 7.0% | -1.8% | 0 / 0 / 0 | 326.5 / 292.3 / 306.3 |
| 150 | rmvpe | ooo | 110.54 / 123.99 | 101.01 / 120.85 | 102.01 / 109.85 | 7.7% | -1.0% | 0 / 0 / 0 | 388 / 356.4 / 349 |
| 150 | rmvpe | qqo | 97.05 / 118.75 | 86.52 / 103.9 | 88.96 / 133.14 | 8.3% | -2.8% | 0 / 0 / 0 | 348.3 / 305 / 306 |

At 100 ms FP32, Boost saved 4.4–5.5% against M, but RMVPE missed seven deadlines versus one for M. At 150 ms, M matched or beat Boost on median in all four cases. Boost lowered FP32 p95 but increased both QDQ p95s relative to M. F0 histories matched exactly between M and B within each route. This does not establish waveform or listening parity, or resolve the QDQ drift against FP32.

**Decision** — Preserve the full live formant range in Standard. The matched trim control assumes a fixed shift and would constrain live adjustments. Keep Boost optional. One synthesizer and 48 calls per cell are insufficient for a reliability claim.

## QDQ listening comparison

Run `uv run --project backend python misc/listen_openvino_qdq.py` for local WAVs in `tmp_dir/ov-cpu/listen`. Standard retains the full live formant range. The test uses 150 ms chunks, JVS001 calibration, JVS002/003 speech and FP32 amitaro synthesis. For each pitch estimator, compare FP32 (`ooo`) with ContentVec only (`qoo`), pitch only (`oqo`) and both (`qqo`). Each AB file plays FP32 then both after a 500 ms gap. All four renders share one gain per speaker and estimator. Three synthesis noise tensors vary per chunk and replay across variants. A second FP32 render checks repeatability. These offline runs are excluded from timing results.

## Paced 80 ms comparison with external cooling

Run `uv run --project backend python misc/benchmark_devices_80ms.py fcpe` then repeat with `rmvpe`. The operator reported an external fan running. Fan speed, CPU temperature, throttling flags and a fan-off baseline were not measured.

Core Ultra 7 268V, Arc 140V, amitaro v2 40k, JVS002/003, Extra 400 ms, default shifts, no retrieval or physical audio devices. Each pitch run keeps five production pipelines loaded and runs one at a time. Rotate the order across five audio segments, resetting buffers and warming up eight times per segment. Each row pools 5 × 30 timed `VoiceChanger.convert_chunk` calls at 48 kHz. Session construction is excluded. Checked the requested EP on every session and QDQ counts on the CPU OpenVINO graphs. Only the CPU Boost row uses fusion.

Over counts individual calls longer than 80 ms. Late includes scheduling and accumulated delay until the next arrival, resetting the clock for each block. The last two columns omit the first block for every device to show the impact of early outliers. All times in ms.

| Pitch | Device | p50 | p95 | Over / 150 | Late / 150 | Later p95 | Later late / 120 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fcpe | CPU EP | 104.58 | 118.8 | 150 | 150 | 119.05 | 120 |
| fcpe | OpenVINO CPU QDQ | 85.02 | 100.19 | 108 | 125 | 101.39 | 95 |
| fcpe | OpenVINO CPU QDQ Boost | 71.49 | 89.2 | 35 | 58 | 91.49 | 57 |
| fcpe | OpenVINO GPU | 48.57 | 82.62 | 11 | 30 | 51.12 | 0 |
| fcpe | DirectML | 61.98 | 65.67 | 2 | 3 | 65.56 | 3 |
| rmvpe | CPU EP | 108.66 | 118.76 | 150 | 150 | 119.66 | 120 |
| rmvpe | OpenVINO CPU QDQ | 91.95 | 114.3 | 131 | 134 | 115.32 | 104 |
| rmvpe | OpenVINO CPU QDQ Boost | 83.01 | 99.06 | 93 | 118 | 99.64 | 92 |
| rmvpe | OpenVINO GPU | 63.39 | 72.33 | 4 | 6 | 69.34 | 5 |
| rmvpe | DirectML | 109.11 | 119.17 | 150 | 150 | 120.16 | 120 |

OpenVINO GPU had the lowest median with both estimators. Its FCPE deadline misses were confined to the first segment. FCPE CPU Boost medians progressed through 66.93, 63.29, 69.16, 78.11 and 81.08 ms. These short interleaved runs do not establish sustained 80 ms operation or a causal effect of cooling.

### Arc 140V Boost follow-up

Repeat the 80 ms harness with `--gpu-boost` for both pitch estimators. Alternate the two GPU providers across the same five segments. Both ran real fused sessions. Each cell shows p50 / p95 in ms across 150 calls. All 600 calls met the paced deadline.

| Pitch | OpenVINO GPU Boost | DirectML Boost |
| --- | ---: | ---: |
| FCPE | 21.51 / 27.88 | 19.22 / 20.31 |
| RMVPE | 25.65 / 35.01 | 22.31 / 23.59 |

A separate `--dml-control` run rotates three DirectML configurations. The FP32 control skips selective FP16 conversion in a separate benchmark cache while preserving fusion, static lengths, fixed formant trimming and I/O binding. Times below are medians in ms.

| Pitch | Standard | Boost FP32 | Boost selective FP16 |
| --- | ---: | ---: | ---: |
| FCPE | 72.33 | 24.93 | 19.08 |
| RMVPE | 109.33 | 29.6 | 22.12 |

Most of the observed DirectML median reduction was already present with FP32 Boost. The measurement does not distinguish fusion, shape specialization, reduced synthesis context or scheduling costs. Compare within each run because the Standard timings vary between runs.

### Does the DirectML Boost graph help OpenVINO GPU?

[Arc Boost harness](../misc/benchmark_arc_boost.py) on the same Arc 140V and 80 ms amitaro setup. Run `uv run --project backend python misc/benchmark_arc_boost.py rmvpe` and repeat for `fcpe`. Four blocks per case, eight warmup calls then 30 timed calls per block, reversing and rotating the order. Each column pools 120 calls. Burst measures back-to-back fused runner calls on 16 kHz windows. Paced measures the full 48 kHz conversion every 80 ms. Session construction is excluded. All sessions exposed their expected EP. Per-node kernel placement was not profiled.

| Boost configuration | FCPE burst p50 | FCPE paced p50 / p95 | RMVPE burst p50 | RMVPE paced p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| OpenVINO stock | 11.67 | 17.38 / 19.17 | 16.48 | 21.43 / 23.38 |
| DirectML, same OpenVINO ONNX file | 12.80 | 17.10 / 18.33 | 15.30 | 20.36 / 21.74 |
| DirectML stock | 12.99 | 17.35 / 18.57 | 15.21 | 20.49 / 21.57 |
| OpenVINO, latency hint and one stream | 11.80 | 17.55 / 19.62 | 16.51 | 21.46 / 24.83 |
| Above plus high queue priority and throttle hints | 11.85 | 17.22 / 19.66 | 16.30 | 21.47 / 23.57 |
| OpenVINO, both STFT and upsampler rewrites | 12.04 | 17.45 / 19.12 | 16.24 | 21.14 / 23.26 |
| OpenVINO, neither rewrite | 19.89 | 24.34 / 26.34 | 20.97 | 26.20 / 28.39 |

OpenVINO retained its Resize and Clip compatibility fixes throughout. Removing the FCPE STFT-to-Conv1D rewrite cost 6.96 ms. Removing the RMVPE 1D-to-2D ConvTranspose promotion cost 4.77 ms. Keep both existing specializations. Adding the STFT rewrite to RMVPE saved only 0.29 ms overall and lost in one of the four blocks. No consistent queue setting win. Comparing the same ONNX file on the two EPs still includes differences in ORT optimization, graph partitioning, drivers and scheduling. The previous 150-call timings came from separate runs and the gap did not fully reproduce.

### Separate pacing from audio processing

Append `--name tune --cases ov same qkv basic thread --pace-runner`. Compare back-to-back and paced calls on identical 16 kHz inputs to the same fused runner, then repeat the full paced conversion. Values are burst p50 / paced runner p50 / full p50 / full p95 in ms.

| Configuration | FCPE | RMVPE |
| --- | ---: | ---: |
| OpenVINO GPU | 11.88 / 15.81 / 17.25 / 19.45 | 16.32 / 20.35 / 21.79 / 23.50 |
| DirectML on the OpenVINO graph | 12.74 / 15.29 / 17.16 / 18.27 | 14.99 / 18.70 / 20.35 / 21.81 |
| OpenVINO, packed ContentVec Q/K/V | 12.37 / 16.27 / 17.60 / 19.48 | 17.22 / 21.00 / 22.51 / 24.70 |
| OpenVINO, ORT basic graph optimization | 11.75 / 15.78 / 17.46 / 18.91 | 16.13 / 19.58 / 21.12 / 23.53 |
| OpenVINO, ORT intra-op threads = 1 | 12.03 / 14.82 / 16.37 / 19.08 | 16.54 / 19.13 / 20.72 / 23.13 |

Pacing changed the FCPE ranking before resampling or crossfade. With RMVPE the gap was already present in back-to-back inference. One ORT intra-op thread reduced the paced median despite slightly slower bursts. No GPU frequency or kernel traces were collected, so idle-state transitions and dispatch overhead remain hypotheses. The sampled rolling F0 values matched OpenVINO stock exactly for the thread setting. Between providers the largest differences were 5.91 Hz (FCPE) and 1.66 Hz (RMVPE), with no voicing flips in these windows. Synthesized waveforms were not compared.

Repeat with only OpenVINO sessions loaded using `--name repeat --cases ov thread spin`. Full paced p50 / p95 in ms:

| ORT setting | FCPE | RMVPE |
| --- | ---: | ---: |
| Default | 17.45 / 19.21 | 21.54 / 23.78 |
| `intra_op_num_threads=1` | 17.52 / 19.40 | 21.65 / 24.77 |
| `session.intra_op.allow_spinning=0` | 16.47 / 18.83 | 21.40 / 23.94 |

The single-thread gain did not repeat. Disabling spinning improved all four FCPE block medians in this run but had little effect on RMVPE. A fresh FCPE process with `--name spincheck --cases ov spin` yielded 17.26 / 19.46 by default and 17.41 / 19.18 without spinning. Keep runtime defaults. The next useful measurement is a time trace separating CPU submission, GPU execution and output synchronization at both cadences.

### OpenVINO 2026.5.1 on Arc 140V

Updated `onnxruntime-ep-openvino` from 1.8.1 to 1.9.0 with ORT 1.24.4 unchanged. Run `misc/check_openvino_workarounds.py` with the backend interpreter, then repeat with `--boost clip resize both`. The Boost baseline restores both workarounds before omitting each named patch.

- **Remove the GPU RMVPE Clip patch.** On 24 JVS002/003 windows at each of 4,960 and 10,080 samples, all 2,304 F0 values matched exactly with and without the explicit minimum. Maximum deviation from CPU EP was 0.1412 Hz with no voicing changes. All 24 rolling 52-frame Boost histories also matched at 80 ms. NPU retains the patch pending hardware validation.
- **Keep the RVC Resize patch.** The Arc compiler rejected 3D `linear_onnx` in Standard at 80 and 150 ms and in Boost at 80 ms, regardless of Clip. The 4D rewrite produced finite nonzero audio. A separate deterministic-noise control hit a oneDNN compilation error on a modified graph at 80 ms. No waveform equivalence claim.

Repeat the paced 80 ms runs above with `--output-dir tmp_dir/ov19` for each estimator, with and without `--gpu-boost`. Each row covers 150 calls. Times are in ms. Over counts calls longer than 80 ms. Late includes scheduling and backlog. The baseline comes from earlier runs on the same machine. Cooling and load were uncontrolled, and unchanged CPU EP and DirectML also moved. These differences cannot isolate the version effect.

| Pitch | Device | Previous p50 | Current p50 | Current p95 | Over | Late |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FCPE | CPU EP | 104.58 | 127.08 | 139.25 | 150 | 150 |
| FCPE | OpenVINO CPU QDQ | 85.02 | 68.74 | 92.82 | 23 | 58 |
| FCPE | OpenVINO CPU QDQ Boost | 71.49 | 64.50 | 84.91 | 12 | 20 |
| FCPE | OpenVINO GPU | 48.57 | 36.89 | 45.35 | 0 | 0 |
| FCPE | DirectML | 61.98 | 70.83 | 81.55 | 12 | 18 |
| FCPE | OpenVINO GPU Boost | 21.51 | 20.01 | 27.24 | 0 | 0 |
| FCPE | DirectML Boost | 19.22 | 18.94 | 20.34 | 0 | 0 |
| RMVPE | CPU EP | 108.66 | 130.66 | 149.54 | 150 | 150 |
| RMVPE | OpenVINO CPU QDQ | 91.95 | 81.34 | 117.68 | 81 | 111 |
| RMVPE | OpenVINO CPU QDQ Boost | 83.01 | 73.80 | 97.24 | 48 | 77 |
| RMVPE | OpenVINO GPU | 63.39 | 41.97 | 52.22 | 0 | 0 |
| RMVPE | DirectML | 109.11 | 129.77 | 141.72 | 150 | 150 |
| RMVPE | OpenVINO GPU Boost | 25.65 | 24.09 | 34.20 | 0 | 0 |
| RMVPE | DirectML Boost | 22.31 | 22.33 | 23.70 | 0 | 0 |

OpenVINO GPU met all 600 deadlines across both modes. DirectML Boost led by 1.07 ms with FCPE and 1.76 ms with RMVPE at the median. CPU QDQ Boost still missed 20 FCPE and 77 RMVPE deadlines, including backlog.
