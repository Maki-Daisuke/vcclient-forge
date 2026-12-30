# Tips: Quality, Low Latency, and Noise Reduction

This guide covers practical adjustments for natural-sounding voice conversion, responsive latency, and clean microphone input.

## Natural Voice Tuning

### Match Pitch and Input Pitch Shift

- Start with **Pitch Adjustment** (`-24` to `24`, step `1`) to bring your speaking pitch into the model's comfortable range. It shifts only the extracted pitch inside the RVC pipeline, leaving the input audio fed to the feature embedder unchanged. When **Input Pitch Shift** is `0`, a common starting point is `+12` when converting a lower voice to a higher voice, `-12` for the reverse, and `0` for similar ranges.

<img width="760" alt="Pitch Adjustment slider and Advanced Settings button" src="https://github.com/user-attachments/assets/19a4a649-1509-49b9-97eb-5a059202ae11" />

- When converting between male and female voices, open **Model Advanced Settings** (click **Advanced Settings** next to the selected model heading) and use **Input Pitch Shift** (`-12` to `12`, step `1`) to shift your input audio closer to the target voice range before it enters the RVC pipeline—around `+4` to `+6` for male-to-female, or `-6` to `-4` for female-to-male. Shifting the input audio beforehand reduces voice instability after conversion. This is especially effective on models trained with **Japanese HuBERT (rinna)**, which retains more of the input speaker's pitch and vocal traits in its extracted features than **ContentVec** (which separates speech content from speaker traits). On **ContentVec** models, leaving **Input Pitch Shift** at `0` and adjusting **Pitch Adjustment** alone is usually enough.
- **Tuning with Passthrough**: Start conversion and turn **Passthrough** on first, then open **Model Advanced Settings**, adjust **Input Pitch Shift**, and listen to confirm that the shifted input voice does not clip or sound distorted (live changes revert if you click **Cancel**). Click **Save**, turn **Passthrough** off, and adjust **Pitch Adjustment** for the remaining pitch difference—since the two settings add together, `+5` on **Input Pitch Shift** plus `+7` on **Pitch Adjustment** gives `+12` semitones in total.

<img width="560" alt="Input Pitch Shift in Model Advanced Settings dialog" src="https://github.com/user-attachments/assets/faa53169-d05e-4dc2-8528-2dfe1031245b" />

### Fine-Tune Formant Shift

**Formant Shift** (`-3` to `3`, step `0.1`, default `0.0`) adjusts vocal resonance without changing note pitch. If a converted voice sounds too bright/thin or too hollow/dark even when **Pitch Adjustment** matches well, try small steps (`±0.2` to `±1.0`) until it sounds natural.

<img width="760" alt="Formant Shift slider" src="https://github.com/user-attachments/assets/eab152cf-e131-4670-b750-45ca4bdfe70f" />

### Keep Embedder Matched to the Model

In **Model Advanced Settings**, **Embedder** defaults to **Auto** and can be overridden to **ContentVec** or **Japanese HuBERT (rinna)** while conversion is stopped. Usually no change is needed; mismatching the embedder against the one used to train the model can cause garbled speech, unstable pitch, or degraded timbre.

<img width="560" alt="Embedder selector in Model Advanced Settings dialog" src="https://github.com/user-attachments/assets/cc7a4b56-3af2-48f0-b605-b7047fe30a9a" />

### Choose Index Rate by Use Case

**Index Rate** (`0%` to `100%`, default `0%`, available when the model includes an index file) blends voice features retrieved from the model's index:

- **Voice chat / low latency**: Keep it at `0%` for lower processing overhead and faster chunk conversion.
- **Singing or closer vocal likeness**: Gradually raise it (for example, `20%`–`60%`) while listening for artifacts or extra delay.

<img width="760" alt="Index Rate slider" src="https://github.com/user-attachments/assets/b2dea837-9c04-4af5-b1b2-7a53cca9f7f9" />

## Low Latency & Stability

Expand **Inference Settings** to tune the compute device and buffer sizes while conversion is stopped.

### Watch Conversion Time vs. Chunk Frames

In the left-hand monitor panel, compare **Conversion time** against **Chunk frames (seconds)** (also shown as the horizontal reference line on the buffer chart):

- For steady audio without dropouts, **Conversion time** should stay comfortably below **Chunk frames (seconds)** during continuous speech.
- If **Conversion time** stays close to or exceeds **Chunk frames (seconds)**, the output buffer runs dry and audio crackles or cuts out. Increase **Chunk frames (seconds)**, switch to a faster **Preferred Device**, or try a lighter pitch estimator such as **AstraF0** (default) or **FCPE** if you are using **RMVPE**.

<img width="360" alt="Buffer chart and Conversion time readout" src="https://github.com/user-attachments/assets/40c410b9-8d5a-4ba4-8ed2-49c1d46a37c9" />

### Pause Briefly to Clear Built-Up Delay

If a brief GPU load spike or hiccup causes noticeable voice delay (visible as a rising **Output Buffer** in the left-hand monitor panel), stop speaking for a moment until **Output Buffer** flushes back down to `0.000 s`. Once input falls silent, Forge stops queuing new silent chunks so the backlog drains and latency recovers without restarting conversion. Keeping **Noise Gate** enabled helps silence register cleanly between phrases.

<img width="360" alt="Output Buffer draining back to zero after a brief pause" src="https://github.com/user-attachments/assets/e1f97287-f1a2-4904-9e5c-a484fdc4ab8f" />

### Balance Chunk Frames and Extra Frames

- **Chunk frames (seconds)** (slider `0.05`–`1` s; auto-adjusted during initial device selection): Controls how much new audio is processed per step. Making this value smaller reduces latency, but it increases GPU/CPU processing load because inference runs more frequently. Setting it too small also lowers audio quality.
- **Extra frames (seconds)** (slider `0.01`–`2` s; default `0.5` s): Provides additional past audio context for pitch and timbre continuity without adding buffering delay. Higher values increase GPU/CPU processing load per chunk, so lower this value on slower hardware—but when your device has enough headroom (**Conversion time** stays well below **Chunk frames (seconds)**), setting it as high as possible is recommended. Especially when using **RMVPE**, setting **Extra frames (seconds)** to the maximum `2` s gives the most stable pitch estimation.
- **Boost Mode** (per-model toggle next to the selected model heading, default OFF): Uses fused inference graphs to lower **Conversion time** while keeping **Pitch Adjustment** and **Input Pitch Shift** live-adjustable. **Recommended workflow**: leave **Boost Mode** **OFF** first while adjusting **Pitch Adjustment**, **Formant Shift**, **Index Rate**, and **Pitch Estimator** freely in real time (avoiding fused-graph rebuild waits while experimenting); once you find settings you like for a model, stop conversion and turn **Boost Mode** **ON**. In Boost Mode, **Formant Shift** is fixed at start (locked during conversion), and **Index Rate** is included when started above `0%` on a supported index within the device memory limit—starting at `0%` skips index loading and locks the slider until stopped, while oversized or unsupported indexes start without the index and show a notice to turn Boost Mode off when needed.

<img width="760" alt="Boost Mode toggle alongside Chunk frames and Extra frames sliders" src="https://github.com/user-attachments/assets/fd5855b0-3563-4bdc-822d-5e9fbe726d2c" />

### Pitch Estimator (AstraF0, FCPE, RMVPE)

In the selected model's controls (changeable while stopped):

- **AstraF0** (default — everyday speech & low latency): Compact, bundled pitch estimator with low **Conversion time** across GPUs, integrated graphics, and CPUs. Start here for voice chat, streaming, or lower-power hardware.
- **FCPE** (lightweight fallback): An established lightweight alternative with similar **Conversion time** to AstraF0. Because AstraF0 is relatively new, try **FCPE** if AstraF0 does not track a particular voice or model well while you still want to keep inference lightweight.
- **RMVPE** (RVC ecosystem standard): Widely used to train community RVC models and originally designed for vocal pitch extraction in music. Heavier per chunk than AstraF0 or FCPE, so it works best when your device has enough **Conversion time** headroom (especially with **Boost Mode** and a larger **Extra frames (seconds)** setting, up to `2` s). Switch to **RMVPE** when you want the closest match to RMVPE-trained models or prefer its tracking for singing or specific voices.

<img width="760" alt="Pitch Estimator selector (RMVPE and FCPE)" src="https://github.com/user-attachments/assets/b8e09495-0a1b-4fe8-b2fb-527d259149f8" />

### Let Accelerator Caches Warm Up

The first time you run a model on `[TensorRT-RTX]`, `[OpenVINO]` (including `[OpenVINO] CPU (QDQ)`), or `[MLX]`, startup takes longer while the runtime prepares optimized graphs for the selected device and chunk size. Those results are cached locally, so later launches with the same settings warm up faster.

Use **Auto-select** in **Inference Settings** after changing hardware or drivers to test available devices and pick a recommended chunk size. On Windows x64 or Linux x64 PCs with an Intel CPU and no faster discrete GPU, try selecting **`[OpenVINO] CPU (QDQ)`** manually in **Preferred Device** (while stopped) to lower CPU **Conversion time** using pre-calibrated quantized models for ContentVec, RMVPE, and FCPE.

<img width="680" alt="Preferred Device selector and Auto-select button in Inference Settings" src="https://github.com/user-attachments/assets/565e2d73-4556-4401-ace9-57986677b892" />

### Prevent NVIDIA GPU and VRAM Downclocking

Real-time voice conversion runs in short periodic bursts (a few milliseconds of GPU work every `50`–`100 ms`), leaving the GPU idle between chunks. On fast NVIDIA GPUs, low average utilization can cause the driver to enter power-saving states (such as `P5` or `P8`), lowering both the GPU core clock and the **VRAM clock** and increasing **Conversion time**. Per-application 3D power settings in NVIDIA Control Panel often do not prevent downclocking for compute-only backend processes, and locking only the GPU core clock (`nvidia-smi -lgc`) still allows VRAM clocks to drop between chunks.

To inspect current clocks and lock both core and VRAM clocks during low-latency sessions, open an **Administrator** terminal on Windows (or prefix commands with `sudo` on Linux):

1. Check the active performance state, current clocks, and supported clock values (plus runtime memory-clock lock support via `nvidia-smi -lmci`):

   ```powershell
   nvidia-smi --query-gpu=name,pstate,clocks.current.graphics,clocks.max.graphics,clocks.current.memory,clocks.max.memory --format=csv
   nvidia-smi --query-supported-clocks=graphics,memory --format=csv
   nvidia-smi -lmci
   ```

2. Lock both GPU core clocks (`-lgc <min>,<max>`) and VRAM clocks (`-lmc <min>,<max>`) using supported values for your GPU (add `-i <gpu_index>` on multi-GPU systems; example values below are from an RTX 4090):

   ```powershell
   nvidia-smi -lgc 2520,3105
   nvidia-smi -lmc 10501,10501
   ```

3. Reset both clocks back to default power management when finished (locks also reset on OS reboot, and keeping them active raises idle GPU power draw):

   ```powershell
   nvidia-smi -rmc
   nvidia-smi -rgc
   ```

## Clean, Noise-Free Input

Expand **Noise Suppression** to clean up microphone audio before conversion.

<img width="680" alt="Noise Suppression panel" src="https://github.com/user-attachments/assets/e1d64e6c-6f73-4b5b-9035-30fad66f3401" />

### Combine RNNoise and Noise Gate

- **Noise Suppression (RNNoise)** (default ON): Suppresses steady background noise such as fans, keyboard clicks, or room hum.
- **Noise Gate** (default ON, **Noise gate threshold** `-60 dB`, range `-100` to `0 dB`): Mutes quiet input below the threshold so faint breath or ambient noise does not trigger unwanted conversion artifacts. Raise the threshold (closer to `-40 dB`) if room noise still slips through; lower it (closer to `-70 dB`) if quiet speech starts clipping off.

### Use High-pass and Low-pass Filters Selectively

- **High-pass Filter** (default OFF, **High-pass cutoff** `20`–`200 Hz`, default `100 Hz`): Cuts low-frequency desk thumps, AC rumble, and mic pops.
- **Low-pass Filter** (default OFF, **Low-pass cutoff** `3500`–`15000 Hz`, default `12000 Hz`): Trims high-frequency hiss or sibilance when needed.

Start with both filters off and enable them only if you hear specific low rumble or high hiss.

### Avoid Double Noise Suppression

If you route Forge into Discord, OBS, or another voice chat app, turn off duplicate noise suppression, echo cancellation, or automatic gain control in the downstream app when Forge's **Noise Suppression** is already active. Stacking two suppressors often dulls speech or drops word endings.

Similarly, in **Client Mode**, check the **Client Mode Only** toggles (**Enable Echo Cancellation** and **Enable Noise Suppression**) so browser processing does not conflict with RNNoise.

### Keep Input Levels Out of Clipping

Check the **Input Volume** meter on the left panel while speaking normally and loudly. Adjust **Input Volume** under **Volume Control** (default `2`) or your OS microphone level so loud speech stays below `0 dBFS` instead of flattening against the top of the meter.

<img width="760" alt="Input Volume meter and Volume Control Input Volume slider" src="https://github.com/user-attachments/assets/507eaf90-6711-4f09-9aaf-6789dd96b78d" />
