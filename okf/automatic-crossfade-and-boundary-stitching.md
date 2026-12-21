# Automatic Crossfade and Buffer-Boundary Stitching

## 1. Context and Problem Statement

In the legacy `w-okada/voice-changer` architecture, the crossfade duration (`crossfade_sec`) was exposed as a user-configurable setting in `VoiceChangerConfiguration` (defaulting to `0.05` s = 50 ms).

Exposing this parameter as an unconstrained user setting created three operational issues:

1. **Acoustic Degradation on Overly Short Crossfades and Latency Tradeoffs**:
   When `crossfade_sec` was reduced manually below ~40–50 ms in legacy builds (for instance, in UI prototypes allowing 1 ms step adjustments down to 0 ms), the audio output suffered from audible phase-cancellation and window-modulation artifacts, manifesting as a thin, raspy, or hollow vocal timbre. Subsequent code inspection showed that legacy `CrossfadeProcessor` also pre-multiplied `prev_rest_buffer` by the fade-out $\cos^2$ window prior to cross-correlation, shrinking the effective correlation template length by roughly half.
   Regarding end-to-end latency:
   - Crossfade overlap is drawn from *past* input samples already held in the ring buffer, so it adds no input chunk-accumulation wait time. On parallel hardware (GPUs, NPUs, and SIMD CPUs), the sequence length difference of $\le 50\text{ ms}$ ($\le 800$ samples at 16 kHz) also has a negligible effect on per-chunk inference execution time.
   - However, retaining a trailing `prev_rest_buffer` of length $L$ shifts the emitted waveform backward by $L + (S_{\text{sola}} - \Delta_{\text{opt}})$ relative to the latest input sample. Therefore, reducing `CROSSFADE_SEC` from `0.05` s (50 ms) to `0.03` s (30 ms) directly lowers algorithmic hold latency by ~20 ms.

2. **Buffer Overrun and Shape Mismatches on Short Output Chunks**:
   In legacy `VoiceChanger._convert_chunk` direct-streaming mode (`direct_from_server=True`, since removed along with the legacy REST streaming endpoints), `output_size` was derived from the incoming `waveform.shape[0]` rather than the slot's nominal `vc_chunk_sec`. Previously, `real_crossfade_sec` was clamped only against `vc_chunk_sec` (`min(vc_chunk_sec, conf.crossfade_sec)`), and integer truncation vs. rounding could also allow `crossfade_frame` to exceed `output_size`. When `crossfade_size > output_audio_size`, array slicing in `CrossfadeProcessor.apply` attempted to broadcast buffers of incompatible shapes, raising unhandled exceptions (`ValueError: operands could not be broadcast together with shapes`).

3. **UI Consolidation**:
   In the Svelte 5 UI (`frontend/`), the user control for `crossfade_sec` is omitted from the control panels, and the legacy Classic (`v2.0.78`) and Modern (`v2.1.4`) `web_front/` bundles have been removed.

---

## 2. Acoustic Mechanics of SOLA Crossfading

VCClient Forge stitches consecutive audio chunks in `CrossfadeProcessor` (`backend/vcclient/voice_changer/voice_change_manager/crossfade_processor.py`) using the **Synchronized OverLap-Add (SOLA)** algorithm.

### 2.1 The Role of SOLA and Implementation Mechanics

When converting real-time streaming audio chunk-by-chunk, each chunk is synthesized independently by the acoustic pipeline (pitch estimation, ContentVec / Japanese HuBERT feature extraction, and RVC neural vocoder). Consequently, the boundary between chunk $k-1$ and chunk $k$ exhibits discontinuities in waveform phase.

Rather than performing a crossfade at a fixed offset—which causes destructive interference when harmonics are out of phase—`CrossfadeProcessor.apply` searches for an alignment offset $\Delta \in [0, S_{\text{sola}}]$ (where $S_{\text{sola}}$ corresponds to `SOLA_SEARCH_FRAME_SEC = 0.012` s = 12 ms).

At the end of chunk $k-1$, `CrossfadeProcessor.apply` extracts the trailing $L$ samples (`crossfade_size`) immediately following the emitted chunk and stores the unwindowed waveform $y_{k-1}(n)$ in `prev_rest_buffer`.

When chunk $k$ arrives (`audio_with_overlap_buffer`, denoted $x_k$), `CrossfadeProcessor.apply` evaluates the cross-correlation score against the unwindowed `prev_rest_buffer` across the search window using 1D valid cross-correlation (`np.correlate`):

$$R(\Delta) = \frac{\sum_{n=0}^{L-1} x_k(n + \Delta) \cdot y_{k-1}(n)}{\sqrt{\sum_{n=0}^{L-1} x_k^2(n + \Delta) + \epsilon}}, \quad 0 \le \Delta \le S_{\text{sola}}$$

where $\epsilon = 0.001$ prevents division by zero during silence. Using the unwindowed $y_{k-1}(n)$ matches the uniform energy window in the denominator and avoids envelope-induced offset bias. Because the energy of $y_{k-1}$ is constant with respect to the candidate shift $\Delta$, omitting $\sum y_{k-1}^2(n)$ from the denominator preserves $\Delta_{\text{opt}} = \arg\max_{\Delta} R(\Delta)$ without redundant computation.

Once $\Delta_{\text{opt}}$ is selected, the current chunk is sliced from $\Delta_{\text{opt}}$ and blended with `prev_rest_buffer` over the first $L$ samples using both complementary raised-cosine windows (`np_cur_strength` and `np_prev_strength`) at overlap-add blending time:

$$y_{\text{out}}(n) = x_k(n + \Delta_{\text{opt}}) \cdot \cos^2\left(\left(1 - \frac{n}{L}\right)\frac{\pi}{2}\right) + y_{k-1}(n) \cdot \cos^2\left(\frac{n}{L}\frac{\pi}{2}\right), \quad 0 \le n < L$$

Since $\cos^2(\theta) + \cos^2\left(\frac{\pi}{2} - \theta\right) = 1$, in-phase signals maintain constant amplitude across the transition.

### 2.2 Why 30 ms is the Acoustic and Latency Sweet Spot

Human voice fundamental frequencies ($F_0$) typically span:
- Male voices: 80 Hz to 160 Hz (period $T_0 \approx 6.25\text{ ms} \text{ to } 12.5\text{ ms}$)
- Female voices: 150 Hz to 300 Hz (period $T_0 \approx 3.3\text{ ms} \text{ to } 6.7\text{ ms}$)

Combined with the 12 ms SOLA search range ($S_{\text{sola}}$, covering one full fundamental period down to $\approx 83.3\text{ Hz}$), the crossfade window length $L$ is governed by competing physical constraints once unwindowed `prev_rest_buffer` correlation is used:

1. **Why Overly Short Crossfades ($\le 20\text{ ms}$) Narrow Safety Margins**:
   - **Feature Frame Granularity**: ContentVec / HuBERT operates with a 320-sample hop size at 16 kHz (**20 ms per feature frame**). At **20 ms**, overlap sits right on the 1-frame boundary (and below 20 ms drops under one full feature frame); at **30 ms**, overlap preserves **1.5 feature frames**.
   - **Pitch Period Coverage & Window Modulation**: At **20 ms**, an 80 Hz male fundamental ($T_0 = 12.5\text{ ms}$) drops below 2 full cycles (**1.6 cycles**), and window modulation bandwidth rises to $50\text{ Hz}$ (approaching the vocal pitch band, and reaching $67\text{–}200\text{ Hz}$ at 5–15 ms). At **30 ms**, even an 80 Hz voice spans **2.4 full cycles** (100 Hz: 3.0 cycles), and window modulation ($1/0.030\text{ s} \approx 33.3\text{ Hz}$) stays well below the vocal pitch band.

2. **Why Extending Crossfades to 50 ms or Beyond Trades Latency for Diminishing Returns**:
   - **Algorithmic Hold Latency**: Retaining $L$ trailing samples for the next chunk delays emitted audio by $L + (S_{\text{sola}} - \Delta_{\text{opt}})$, so 50 ms adds ~20 ms of output hold latency compared to 30 ms.
   - **Limits of Speech Quasi-Stationarity & Phase Drift**: Human speech is only quasi-stationary over ~20–40 ms intervals; across longer windows, $F_0$ and formant structure shift while SOLA applies a single constant offset $\Delta_{\text{opt}}$, and slight inter-chunk phase drift accumulates while both signals are audible.
   - **Redundant Re-Inference**: Every additional millisecond of crossfade overlap increases the audio length re-evaluated on each chunk (`convert_size`).

#### Empirical Evaluation (RTX 4090 CUDA, Unwindowed Correlation)

Tested across Japanese speech (`input.wav` ~103 Hz male speech and JVS samples) with `extra_frame_sec = 1.4` s, `SOLA_SEARCH_FRAME_SEC = 0.012` s, and `chunk_sec` $\in \{0.05, 0.10, 0.20\}$ s across `V2-AISO-SARASARA` (non-F0), `つくよみちゃん` (F0 + Index), `黄琴まひろ` (`pitch_shift=0`), and `黄琴まひろ` (`pitch_shift=-3`, ~80 Hz male range):

- **Effect of Unwindowed Correlation**: Removing the pre-applied fade-out window from `prev_rest_buffer` during correlation improved voiced cosine similarity (`CosSim`) and fade energy retention across all tested widths at `chunk_sec = 0.10` s (`sarasara` `cf50` `0.377 → 0.412`, `cf20` `0.528 → 0.577`; `tsukuyomi` `cf50` `0.762 → 0.787`, `cf20` `0.738 → 0.754`).
- **50 ms vs. 30 ms (`chunk_sec = 0.10` s)**: Reducing `CROSSFADE_SEC` from 50 ms to 30 ms cut measured alignment delay by ~15–23 ms (`mahiro` `50.5 → 35.1 ms`, `tsukuyomi` `52.6 → 33.7 ms`, `sarasara` `53.5 → 30.9 ms`) while maintaining positive fade energy retention across all models and chunk sizes (`+0.75` to `+1.23` dB, including `+0.78` to `+0.83` dB on ~80 Hz `mahiro` at `-3` semitones), minimal difference in offline log-mel distance (`mahiro` `5.80 → 5.82` dB; `sarasara` `8.65 → 8.76` dB; `tsukuyomi` `7.27 → 7.03` dB), and no audible degradation in A/B listening.
- **Why 20 ms Is Too Aggressive**: Dropping further from 30 ms to 20 ms (`chunk_sec = 0.10` s) yielded a much smaller practical delay reduction (`mahiro` `35.1 → 28.0 ms` [-7.1 ms], `tsukuyomi` `33.7 → 28.8 ms` [-4.9 ms], `sarasara` `30.9 → 29.4 ms` [-1.5 ms]), and reallocating those few milliseconds to a slightly longer chunk has negligible effect (even a +100 ms increase from `chunk_sec = 0.10` s to `0.20` s improved `tsukuyomi` log-mel distance by ~0.35 dB). In exchange, tail boundary stability degraded at 20 ms: `mahiro` (`chunk_sec = 0.10` s) p10 `CosSim` dropped `0.389 → 0.304`, `FluxRatio` rose `1.038 → 1.058`, and 90th-percentile inter-chunk volume steps (`VolStep` p90) widened (`mahiro` `8.16 → 9.32` dB; `tsukuyomi` `10.43 → 11.67` dB; `mahiro` `-3` semitones at `chunk_sec = 0.20` s: `6.70 → 11.11` dB).
- **Tradeoffs and Partial-Fade Variants**: At 30 ms, boundary spectral flux ratio (`FluxRatio`) rose slightly over 50 ms (`~0.97–1.02` at 50 ms vs. `~1.02–1.05` at 30 ms, most noticeable at `chunk_sec = 0.05` s), and `mahiro` at `chunk_sec = 0.05` s showed a small offline log-mel increase (`5.86 → 6.13` dB). Partial-fade subsets (`crossfade_offset` / `crossfade_end` within a 50 ms overlap) showed no audible improvement over full-window crossfading while retaining the 50 ms hold latency.

Because **30 ms is the sweet spot**—delivering ~20 ms lower hold latency than 50 ms without audible loss across standard, minimum, and low-pitch workloads, whereas **20 ms is too aggressive** with diminishing latency returns and reduced tail-boundary margin—Forge fixes `CROSSFADE_SEC = 0.03` rather than exposing `crossfade_sec` as a user setting.

### 2.3 Why 12 ms SOLA Search Is Retained over 10 ms (and Continuous-Margin Frame Rounding)

With `CROSSFADE_SEC = 0.03` (30 ms) and 10 ms-aligned chunk sizes (e.g., `80 ms`), `SOLA_SEARCH_FRAME_SEC = 0.012` (12 ms) produces a non-integer 10 ms frame total (`80 + 30 + 12 = 122 ms = 12.2` frames), whereas a `10 ms` search window lands on an exact frame multiple (`120 ms = 12.0` frames). Under planned progressive decoder trimming ([Consolidated Implementation Roadmap](./implementation-roadmap.md#4-evaluate-inference-optimizations), not yet implemented in `RVCPipeline`), where HiFi-GAN synthesizes only a trailing `dec_frames` slice at 10 ms per frame, this raises the question of whether the extra `2 ms` wastes an entire 10 ms vocoder frame.

#### Controlled Measurement (5 Models × 3 JVS Utterances)

Measured across `jvs001`, `jvs002`, and `jvs003` (resampled 24 kHz → 16 kHz, 314 total `80 ms` chunks; `n = 194–220` voiced boundary pairs per condition with `prev_tail` RMS `> 0.015`), using a rolling 52-frame (`520 ms`) raw-Hz RMVPE pitch history (`310 ms` trailing RMVPE window), progressive `Flow` slicing (`min(52, dec_frames + 24)`), `80 ms` chunk, `30 ms` crossfade, and `RandomNormalLike` nodes zeroed so only HiFi-GAN left-boundary slicing (`dec_frames`) and `SOLA` search width vary. Lag-adjusted `prev_rest_buffer` updates followed `CrossfadeProcessor.apply`.

Tested models (all 40 kHz RVC `.onnx`): `amitaro` (v2, F0, ContentVec 768-ch), `tsukuyomi` (v2, F0, ContentVec 768-ch), `iroha` (v1, F0, ContentVec 256-ch `units9`), `minagi_v2` (v2, F0, Japanese HuBERT `rinna` 768-ch), and `V2-AISO-SARASARA` (v2, non-F0 `onnxRVCNono`, ContentVec 768-ch). The four F0 models were evaluated in two pitch regimes: high register (`p25 / p50 / p75 = 141.1 / 186.6 / 227.5 Hz`) and low male register (`p25 / p50 / p75 = 62.8 / 83.1 / 101.4 Hz`). Values below are normalized SOLA correlation (`median / p10`).

Here, `normalized SOLA correlation` is evaluated as the two-sided cosine similarity over the $L$-sample crossfade window (`1,200` samples = `30 ms` at `40 kHz`):

$$C(\Delta_{\text{opt}}) = \max_{0 \le \Delta \le S_{\text{sola}}} \frac{\sum_{n=0}^{L-1} x_k(n + \Delta) \cdot y_{k-1}(n)}{\sqrt{\max\!\left(10^{-8},\; \sum_{n=0}^{L-1} x_k^2(n + \Delta) \cdot \sum_{n=0}^{L-1} y_{k-1}^2(n)\right)}}$$

Whereas `CrossfadeProcessor.apply`'s runtime search score $R(\Delta)$ in §2.1 normalizes only by the candidate-window energy $\sqrt{\sum_{n=0}^{L-1} x_k^2(n + \Delta) + 0.001}$ (because $\sum_{n=0}^{L-1} y_{k-1}^2(n)$ is constant across candidate shifts $\Delta$), $C(\Delta_{\text{opt}})$ normalizes by both windows' energies with a $10^{-8}$ floor so boundary similarity is comparable on $[-1, 1]$ across chunks of different loudness.

**High Register (`141.1 / 186.6 / 227.5 Hz`)**

| Model | `10 ms` `dec=12`<br>(`0 ms` discard) | `10 ms` `dec=13`<br>(`10 ms` discard) | `12 ms` `dec=13`<br>(`8 ms` discard) | **`12 ms` `dec=14`**<br>(`18 ms` discard) | `10 ms` `dec=14`<br>(`20 ms` discard) | `12 ms` `dec=52`<br>(`398 ms` discard) | `10 ms` `dec=52`<br>(`400 ms` discard) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `amitaro` | `0.8046 / 0.3354` | `0.8402 / 0.3460` | `0.8414 / 0.3565` | **`0.8475 / 0.3817`** | `0.8417 / 0.2815` | `0.8802 / 0.3729` | `0.8801 / 0.3711` |
| `tsukuyomi` | `0.8598 / 0.3122` | `0.8668 / 0.3680` | `0.8696 / 0.3674` | **`0.8724 / 0.3982`** | `0.8715 / 0.4089` | `0.8789 / 0.4247` | `0.8777 / 0.4134` |
| `iroha` (v1 256-ch) | `0.8300 / 0.3956` | `0.8518 / 0.3713` | `0.8583 / 0.4645` | **`0.8666 / 0.4834`** | `0.8634 / 0.4834` | `0.8830 / 0.5141` | `0.8814 / 0.5091` |
| `minagi_v2` (Rinna) | `0.8000 / 0.3381` | `0.8317 / 0.3423` | `0.8290 / 0.3403` | **`0.8512 / 0.3862`** | `0.8370 / 0.3793` | `0.8672 / 0.4756` | `0.8597 / 0.4379` |

**Low Male Register (`62.8 / 83.1 / 101.4 Hz`)**

| Model | `10 ms` `dec=12`<br>(`0 ms` discard) | `10 ms` `dec=13`<br>(`10 ms` discard) | `12 ms` `dec=13`<br>(`8 ms` discard) | **`12 ms` `dec=14`**<br>(`18 ms` discard) | `10 ms` `dec=14`<br>(`20 ms` discard) | `12 ms` `dec=52`<br>(`398 ms` discard) | `10 ms` `dec=52`<br>(`400 ms` discard) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `amitaro` | `0.4754 / 0.2088` | `0.5610 / 0.2037` | `0.5557 / 0.2129` | **`0.5735 / 0.2172`** | `0.5631 / 0.2138` | `0.6231 / 0.2725` | `0.6130 / 0.2320` |
| `tsukuyomi` | `0.3858 / 0.1740` | `0.3942 / 0.1946` | `0.4076 / 0.2064` | **`0.4533 / 0.2149`** | `0.4487 / 0.2039` | `0.5022 / 0.2322` | `0.4775 / 0.2201` |
| `iroha` (v1 256-ch) | `0.5909 / 0.2554` | `0.6230 / 0.2675` | `0.6562 / 0.2696` | **`0.6674 / 0.3136`** | `0.6464 / 0.2816` | `0.7008 / 0.3712` | `0.6840 / 0.3287` |
| `minagi_v2` (Rinna) | `0.5649 / 0.2856` | `0.6183 / 0.2702` | `0.6154 / 0.2877` | **`0.6870 / 0.3140`** | `0.6011 / 0.2820` | `0.6975 / 0.3175` | `0.6994 / 0.2889` |

**Non-F0 (`V2-AISO-SARASARA`, natural unconditioned pitch)**

| `10 ms` `dec=12`<br>(`0 ms` discard) | `10 ms` `dec=13`<br>(`10 ms` discard) | `12 ms` `dec=13`<br>(`8 ms` discard) | `12 ms` `dec=14`<br>(`18 ms` discard) | `10 ms` `dec=14`<br>(`20 ms` discard) | `12 ms` `dec=15`<br>(`28 ms` discard) | `12 ms` `dec=52`<br>(`398 ms` discard) | `10 ms` `dec=52`<br>(`400 ms` discard) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.4679 / 0.1273` | `0.4837 / 0.1419` | `0.4965 / 0.1480` | `0.4816 / 0.1322` | `0.4981 / 0.1337` | `0.5152 / 0.1360` | `0.5099 / 0.1489` | `0.4987 / 0.1391` |

*(Note: Perceptual listening differences were not evaluated in this correlation check; `dec=15` results for the four F0 models fell between `dec=14` and `dec=52` and are omitted for brevity.)*

#### Findings

1. **Low-frequency pitch-period coverage**: A `10 ms` search window covers one full fundamental period only down to `100 Hz`, whereas `12 ms` covers down to `83.3 Hz`. Even without decoder truncation (`dec = 52`), `12 ms` yielded higher low-register correlation on three of the four F0 models (`amitaro` `0.6231` vs. `0.6130`, `tsukuyomi` `0.5022` vs. `0.4775`, `iroha` `0.7008` vs. `0.6840`; `minagi_v2` was essentially tied in median `0.6975` vs. `0.6994` with higher `p10` `0.3175` vs. `0.2889`).
2. **Decoder left-edge margin and boundary correlation**: With `SOLA = 12 ms` fixed, increasing `dec_frames` from `13` to `14` (increasing the discarded leading audio from `8 ms` to `18 ms`) raised both median and `p10` boundary correlation across all 8 F0 model × register conditions, and also exceeded `SOLA = 10 ms, dec = 13` (`10 ms` discard) and `SOLA = 10 ms, dec = 14` (`20 ms` discard; e.g., low-register medians: `tsukuyomi` `0.3942 → 0.4533`, `iroha` `0.6230 → 0.6674`, `minagi_v2` `0.6183 → 0.6870`; high-register `iroha` `p10`: `0.3713 → 0.4834`). Because `dec.conv_pre` uses `kernel_size=7, padding=3`, left-edge zero-padding is one plausible contributing factor; however, varying `dec_frames` in this experiment also changed `flow_frames` (`min(52, dec_frames + 24)`) and, for F0 models, sliced `pitchf` entering NSF `SineGen` (shifting the cumulative sine-phase integration start). Thus, under these conditions, discarding `18 ms` improved boundary correlation, while the isolated effect of `dec.conv_pre` and exact transient duration remain unidentified. On the non-F0 model (`V2-AISO-SARASARA`), overall phase coherence remained lower (`~0.48–0.51` even at `dec = 52`) without an explicit harmonic sine source; `0 ms` discard (`10 ms, dec = 12`: `0.4679`) was lowest, while `dec = 13..15` stayed within `~0.48–0.52` near `dec = 52` (`0.5099` at `12 ms` vs. `0.4987` at `10 ms`).
3. **Continuous-margin rounding method (for planned progressive decoder trimming)**: Let $x = (\text{chunk\_ms} + 30 + 12) / 10$ denote the required output length in `10 ms` frames (`CROSSFADE_SEC = 0.03`, `SOLA_SEARCH_FRAME_SEC = 0.012`). Adding `+1` integer frame *after* `ceil(x)` versus adding `+1.8` continuous frames *before* `ceil` behaves as follows:

   | Chunk length | Required frames $x$ | `ceil(x) + 1` | `ceil(x + 1.8)` |
   | ---: | ---: | ---: | ---: |
   | `50 ms` | `9.2` | `11` | `11` |
   | `58 ms` | `10.0` | `11` | `12` |
   | `80 ms` | `12.2` | `14` | `14` |
   | `100 ms` | `14.2` | `16` | `16` |
   | `108 ms` | `15.0` | `16` | `17` |

   Whenever the chunk length is a multiple of `10 ms` (including the `80 ms` experiment above), both formulas return the same integer frame count. Because Forge's UI permits `1 ms` chunk steps, the two formulas diverge at chunk lengths such as `58 ms` and `108 ms`, where the discarded leading audio splits between `10 ms` and `20 ms`. Using `math.ceil(x + 1.8)` ensures at least `18 ms` of pre-discard at generation time across `1 ms`-granularity chunk settings; direct audio evaluation at chunk lengths where the two formulas diverge has not yet been conducted.
   - **Nominal output (noF0 or fixed `formant_shift = 0`)**: `math.ceil(x + 1.8)`, ensuring at least `18 ms` of generated left discard (`14` frames for `80 ms`).
   - **With live positive formant-shift headroom (`+3` semitones)**: Let $\alpha = 2^{\text{max\_formant\_shift} / 12}$ ($\approx 1.1892$ at `+3` semitones) and `formant_output_frames` $= x \cdot \alpha$. Sizing `dec_frames = max(math.ceil(x + 1.8), math.ceil(formant_output_frames + 1.0))` defines the `+1.0` (`10 ms`) minimum margin in **generated (pre-resampling) vocoder audio time**—ensuring at least `10 ms` of generated leading margin before resampling even at `+3` semitones (and `38 ms` at `formant_shift = 0` for `80 ms`). Resampling by $1 / \alpha$ (`sinc_fastest`) scales the post-resampling margin by $\approx 1 / 1.189$ (verified at `40 kHz`):

     | Chunk length | Generated frames | Pre-resample margin (`+3` st) | Post-resample margin (`+3` st) |
     | ---: | ---: | ---: | ---: |
     | `50 ms` | `12` | `10.59 ms` | `8.90 ms` |
     | `80 ms` | `16` | `14.92 ms` | `12.53 ms` |
     | `100 ms` | `18` | `11.13 ms` | `9.35 ms` |

---

## 3. Architectural Decision: Fixed Crossfade (30 ms) and SOLA Search Window (12 ms)

Forge removes `crossfade_sec` and `sola_search_frame_sec` from user-facing configuration, fixing the crossfade target to 30 ms (`CROSSFADE_SEC = 0.03`)—automatically clamping to the actual chunk duration when a shorter buffer is processed—and fixing the SOLA phase search window to 12 ms (`SOLA_SEARCH_FRAME_SEC = 0.012`).

### 3.1 Pipeline Changes

1. **Removal from `VoiceChangerConfiguration`**:
   `crossfade_sec` and `sola_search_frame_sec` are removed from the Pydantic model `VoiceChangerConfiguration` in `backend/vcclient/voice_changer/data_types/data_types.py`.
   - Incoming legacy HTTP PUT payloads containing `crossfade_sec` or `sola_search_frame_sec` are ignored by Pydantic without validation errors.
   - Legacy configuration files (`vc_conf.json`) are parsed safely, dropping the removed fields upon deserialization.

2. **Canonical Pipeline Constants**:
   Defined in `backend/vcclient/voice_changer/voice_changer_const.py`:
   ```python
   CROSSFADE_SEC: float = 0.03
   SOLA_SEARCH_FRAME_SEC: float = 0.012
   ```

3. **Pipeline Warmup and Target Feature Length in `RVCPipeline`**:
   `RVCPipeline.warmup` and `RVCPipeline._calculate_target_feats_length` in `backend/vcclient/voice_changer/voice_change_manager/vc_pipelines/rvc_pipeline.py` reference `CROSSFADE_SEC` directly (`min(chunk_sec, CROSSFADE_SEC)`), removing runtime configuration coupling during ONNX session initialization and static/bounded shape calculation.

4. **Dynamic Clamping in `VoiceChanger._convert_chunk`**:
   In `backend/vcclient/voice_changer/voice_change_manager/voice_changer.py`, the runtime calculates the effective chunk duration from the actual output sample count (`output_size`), deriving the duration from `output_size` (or falling back to `vc_chunk_sec`):
   ```python
   if hasattr(self, "vc_info") and self.vc_info.vc_output_sample_rate > 0 and output_size > 0:
       actual_chunk_sec = output_size / self.vc_info.vc_output_sample_rate
   else:
       actual_chunk_sec = vc_chunk_sec

   real_crossfade_sec = min(CROSSFADE_SEC, actual_chunk_sec)
   ```
   For all standard chunk sizes ($\ge 0.05\text{ s}$), `real_crossfade_sec` remains 30 ms. When processing buffers shorter than 30 ms, the crossfade window scales down proportionally so it does not exceed the output chunk duration.

5. **Defensive Clamping in `CrossfadeProcessor.apply`**:
   In `backend/vcclient/voice_changer/voice_change_manager/crossfade_processor.py`, to prevent NumPy broadcast exceptions even if rounding or direct callers pass `crossfade_size > output_audio_size`:
   ```python
   crossfade_size = min(crossfade_size, output_audio_size)
   ```

### 3.2 Why 1:1 Clamping (`min(CROSSFADE_SEC, actual_chunk_sec)`) Instead of Fractional Scaling

When `actual_chunk_sec <= 0.03` s (such as short trailing buffers below 30 ms), `min(CROSSFADE_SEC, actual_chunk_sec)` sets `real_crossfade_sec = actual_chunk_sec` rather than scaling the crossfade down by a fractional factor (e.g., `actual_chunk_sec * 0.75`):

1. **50% Overlap-Add Synthesis Geometry ($L = N$ within $2N$)**:
   In `RVCPipeline._generate_inputs`, the synthesized waveform length per step is:
   $$\text{real\_convert\_size} = \underbrace{\text{output\_audio\_size}}_{N} + \underbrace{\text{crossfade\_size}}_{L} + \underbrace{\text{sola\_search\_frame}}_{S}$$
   When $L = N$ (e.g., $N = 30\text{ ms}$ hop size and $L = 30\text{ ms}$ crossfade), each inference step synthesizes $2N = 60\text{ ms}$ of audio (plus the 12 ms SOLA search margin) and advances by $N = 30\text{ ms}$. In `CrossfadeProcessor.apply`, the emitted slice $[\Delta_{\text{opt}} : \Delta_{\text{opt}} + N]$ and the next chunk's overlap tail `prev_rest_buffer` ($[\Delta_{\text{opt}} + N : \Delta_{\text{opt}} + N + L]$) remain disjoint segments of the synthesized buffer. Consequently, $L = N$ corresponds to the standard **50% overlap-add (OLA)** condition with complementary $\cos^2$ + $\sin^2 = 1$ windows.

2. **Preserving Maximum Available Pitch Cycles on Short Buffers**:
   Applying a fractional multiplier such as `0.75` would unnecessarily shorten sub-30 ms buffers (for example, reducing a 30 ms buffer to 22.5 ms or a 20 ms buffer to 15 ms, dropping below 1 ContentVec frame and reducing 80 Hz pitch coverage). Keeping 1:1 clamping preserves the full available overlap up to `CROSSFADE_SEC`.

3. **Exact Sample-Level Guard and Pipeline Consistency**:
   Because `CrossfadeProcessor.apply` enforces `crossfade_size = min(crossfade_size, output_audio_size)` directly on sample counts, a fractional margin is unnecessary to guard against rounding mismatches. Keeping `min(CROSSFADE_SEC, actual_chunk_sec)` also maintains consistent dimension derivation with `calculate_target_feats_length` in `backend/vcclient/device/coreml_patch.py`.
