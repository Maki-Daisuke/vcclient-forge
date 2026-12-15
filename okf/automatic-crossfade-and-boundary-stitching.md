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

When chunk $k$ arrives (`audio_with_overlap_buffer`, denoted $x_k$), `CrossfadeProcessor.apply` evaluates the cross-correlation score against the unwindowed `prev_rest_buffer` across the search window using 1D valid convolution (`np.convolve`):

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
- **50 ms vs. 30 ms (`chunk_sec = 0.10` s)**: Reducing `CROSSFADE_SEC` from 50 ms to 30 ms cut measured alignment delay by ~18–24 ms (`mahiro` `50.5 → 35.1 ms`, `tsukuyomi` `52.6 → 33.7 ms`, `sarasara` `53.5 → 30.9 ms`) while maintaining positive fade energy retention across all models and chunk sizes (`+0.75` to `+1.23` dB, including `+0.78` to `+0.83` dB on ~80 Hz `mahiro` at `-3` semitones), minimal difference in offline log-mel distance (`mahiro` `5.80 → 5.82` dB; `sarasara` `8.65 → 8.76` dB; `tsukuyomi` `7.27 → 7.03` dB), and no audible degradation in A/B listening.
- **Why 20 ms Is Too Aggressive**: Dropping further from 30 ms to 20 ms (`chunk_sec = 0.10` s) yielded a much smaller practical delay reduction (`mahiro` `35.1 → 28.0 ms` [-7.1 ms], `tsukuyomi` `33.7 → 28.8 ms` [-4.9 ms], `sarasara` `30.9 → 29.4 ms` [-1.5 ms]), and reallocating those few milliseconds to a slightly longer chunk has negligible effect (even a +100 ms increase from `chunk_sec = 0.10` s to `0.20` s improved `tsukuyomi` log-mel distance by ~0.35 dB). In exchange, tail boundary stability degraded at 20 ms: `mahiro` (`chunk_sec = 0.10` s) p10 `CosSim` dropped `0.389 → 0.304`, `FluxRatio` rose `1.038 → 1.058`, and 90th-percentile inter-chunk volume steps (`VolStep` p90) widened (`mahiro` `8.16 → 9.32` dB; `tsukuyomi` `10.43 → 11.67` dB; `mahiro` `-3` semitones at `chunk_sec = 0.20` s: `6.70 → 11.11` dB).
- **Tradeoffs and Partial-Fade Variants**: At 30 ms, boundary spectral flux ratio (`FluxRatio`) rose slightly over 50 ms (`~0.97–1.02` at 50 ms vs. `~1.02–1.05` at 30 ms, most noticeable at `chunk_sec = 0.05` s), and `mahiro` at `chunk_sec = 0.05` s showed a small offline log-mel increase (`5.86 → 6.13` dB). Partial-fade subsets (`crossfade_offset` / `crossfade_end` within a 50 ms overlap) showed no audible improvement over full-window crossfading while retaining the 50 ms hold latency.

Because **30 ms is the sweet spot**—delivering ~20 ms lower hold latency than 50 ms without audible loss across standard, minimum, and low-pitch workloads, whereas **20 ms is too aggressive** with diminishing latency returns and reduced tail-boundary margin—Forge fixes `CROSSFADE_SEC = 0.03` rather than exposing `crossfade_sec` as a user setting.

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
