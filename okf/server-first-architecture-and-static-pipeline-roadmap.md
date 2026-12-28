---
type: architecture
title: "Server-First Audio Architecture & Static-Shape Pipeline Roadmap"
description: "Server-first roadmap for fixed-chunk stream processing, bounded buffering, and concurrent hybrid CPU-GPU pipelining."
tags: [architecture, audio-dsp, inference, latency, optimization, roadmap]
timestamp: 2026-10-18T05:12:00Z
---

# Server-First Audio Architecture & Static-Shape Pipeline Roadmap

## 1. Executive Summary

VCClient Forge prioritizes low-latency real-time voice conversion for local desktop use: Discord, gaming, live streaming, and stage performance.

The deployment assumption is **one user and one active audio client on a local machine or a trusted network managed by that user**. Multi-user hosting, application-level authentication, and per-client inference sessions are outside this roadmap. Server Mode and Client Mode are alternative audio sources, not simultaneous inputs to a shared pipeline.

The roadmap has three priorities:

- Evaluate making **Server Mode** (native OS audio devices) the default for new configurations while retaining Client Mode as a fallback.
- Reorganize the existing inference worker into a one-way, event-driven stream pipeline with fixed-size inference windows, bounded buffer age, and direct delivery of completed audio to output.
- Evaluate **concurrent hybrid pipelining** (overlapping host CPU/NPU preparation with GPU vocoder synthesis) alongside fixed runtime shapes and per-device graph optimization (building on `NvTensorRTRTXExecutionProvider`'s internal CUDA Graph capture already shipped in `nvidia` editions).

The local end-to-end latency target is **100 ms or less on documented hardware/model configurations**, subject to measurement and audio-quality checks.

---

## 2. Historical Context & The "Dynamic Shape Tax"

### 2.1 The Legacy Heritage of Google Colab

Upstream `voice-changer` was initially conceived in an era where deep learning models ran remotely on Google Colab or external GPU compute instances while the user interacted through a web browser:

- **Browser and Network Boundaries**: Web Audio render blocks, transport messages, and inference chunks have different boundaries. Network arrival timing can fluctuate even when message sizes are fixed.
- **Defensive Variable-Length Design**: The backend's `RVCPipeline` was designed defensively to accept any arbitrary chunk size (`audio.shape[0]`).
- **Client-First Defaults**: `UserSettings.input_mode` (legacy `voice_changer_input_mode`) currently defaults to `"client"`. Server Mode already uses audio callbacks and a conversion worker; its lifecycle polling is not the audio delivery clock.

### 2.2 Why Fixed-Length Inference Chunks Are the Design Choice

**Decision: accept input flexibly, but execute real-time inference with fixed-length chunks for the selected execution profile.** The current [`rvc_pipeline.py`](../backend/vcclient/voice_changer/voice_change_manager/vc_pipelines/rvc_pipeline.py) derives its conversion window from `audio.shape[0]` plus overlap, search, and context lengths. It therefore lets incoming chunk length determine the downstream inference workload instead of enforcing a stable window at the worker boundary. Passing variable-length windows into inference carries that variability into feature extraction, pitch estimation, and RVC synthesis.

Fixed-length inference is the basis for the following improvements:

1. **Predictable Work and Output Cadence**: Processing the same number of new samples with the same context on each iteration gives the worker a consistent workload and a defined output interval. This makes deadline budgeting and queue sizing straightforward and removes chunk-length changes as a source of timing variation.
2. **Reusable Buffers instead of Repeated Reconstruction**: The current audio-history path concatenates arrays and resizes its retained window for each call. A fixed window lets us replace this with fixed-capacity history and pre-allocated staging/input/output buffers, reducing allocation and copying in the steady-state path.
3. **Stable GPU & NPU Execution Shapes**: Fixed feature, pitch, and synthesis tensor dimensions let sessions warm up for the actual recurring workload and reuse matching device buffers. This reduces shape-dependent allocation and setup work and provides a stable foundation for IO Binding and model specialization. On Apple Silicon, static-shape Boost fusion accelerates `RMVPE`, `FCPE`, and `noF0` models on `MLXExecutionProvider` (which replaced the earlier `CoreML` `MLProgram` path; see [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md)).
4. **A Foundation for GPU-Resident Integration**: Stable shapes and buffer layouts simplify connecting pitch estimation, ContentVec, retrieval, and RVC without intermediate host transfers. Combined with fixed GPU addresses and the CUDA execution requirements in Section 4.3, they enable capture/replay for supported integrated graphs.

Variable-length support belongs at the input adapters, where buffering absorbs differences in device blocks and WebSocket (`/api/ws/audio`) audio messages. The inference worker consumes a configured number of new samples plus a fixed amount of overlap/context per iteration. Users can select a different chunk size by switching execution profiles and rebuilding the associated buffers outside the audio callback. The goal is predictable real-time execution, not one immutable chunk size for every device and model.

---

## 3. The Server-First Architectural Shift

Native local execution is the primary path. The change is **not to introduce worker-based inference from scratch**, but to complete the separation already present in VCClient: input callbacks submit audio, the worker processes it, and output callbacks consume completed audio independently.

### 3.1 Current Implementation: Worker Inference, Input-Driven Result Collection

[`local_voice_changer_interface.py`](../backend/vcclient/voice_changer/voice_change_manager/local_voice_changer_interface.py) calls `VoiceChanger.convert_chunk_bulk()` from `audio_input_callback`. In [`voice_changer.py`](../backend/vcclient/voice_changer/voice_change_manager/voice_changer.py), `start_convert_chunk_bulk()` starts a thread running `convert_chunk_bulk_internal()`, which dequeues input and calls `convert_chunk()` for actual inference.

`convert_chunk_bulk()` accumulates/splits input and enqueues complete chunks. It also drains already completed results if any are available; it **does not wait for inference of the newly submitted audio**. A returned result can belong to an earlier input. The native bulk path already assembles configured-size chunks; the pipeline entry itself remains variable-length, so enforcing fixed windows for every input adapter is still part of the target design.

```text
Input callback --> accumulate/split --> input Queue --> inference worker
   |                                                     |
   +--> collect completed results <-- result Queue <-----+
   |
   +--> split for playback --> output Queue --> output callback
```

The existing design has pipeline concurrency, and active sessions now read immutable runtime snapshots (`_active_snapshot`) without polling `ConfigurationManager` inside callbacks, but completed audio still waits for another input callback to collect and forward it. That callback still performs input channel extraction, gain scaling, meter buffer appends, `convert_chunk_bulk()` accumulation/draining, and playback block splitting into `out_queue` / `monitor_queue`. Continuous input normally makes collection recur, but output delivery should follow inference completion rather than depend on the next input arrival.

### 3.2 Target: One-Way Stream Processing

Both input modes use the same processing worker through source-specific adapters. Server Mode and Client Mode operate as alternative modes in the Svelte 5 UI (which now replaces the retired `web_front/` UI):

```text
Native input callback / WebSocket (`/api/ws/audio`) audio receiver
           |
           v
   Pre-allocated input slots
   + bounded input Queue
           |
           v
   Preparation worker (chunk N+1)
   Accumulate + fixed window
   Independent pre-inference preparation
           |
      v
   Prepared slots + bounded Queue
           |
      v
   Serial inference worker (chunk N)
   F0 --> ContentVec --> RVC
   SOLA / crossfade --> output slot
      |
      +--> Server Mode: bounded playback buffer --> output callback
      +--> Client Mode: send when ready --> client playback buffer
```

- **Completion-Driven Output**: The worker publishes postprocessed audio directly to the selected output path, including a separate monitor buffer when enabled. Do not route completed results back through `audio_input_callback` or require another input message to retrieve them.
- **Pre-Inference Overlap**: Use a lightweight preparation worker to assemble the next fixed-duration input window and perform independent pre-inference work while the inference worker is running the current chunk. The goal is to have the next prepared slot ready when the inference worker finishes, rather than making it wait for input copying, framing, or other preparation.
- **GIL and ONNX Runtime**: The ONNX Runtime Python binding releases the GIL during `InferenceSession.run()`, allowing Python code in another thread to progress during the native run. This enables CPU-side preparation to overlap; it does not guarantee more CPU/GPU capacity or lower end-to-end latency by itself.
- **Inference Ownership and Order**: Keep pitch estimation, feature extraction, and RVC calls serial in one inference worker initially. Their histories and accelerator resources are stateful/shared; parallelize these calls only after defining state ownership and measuring actual device contention.
- **Post-Inference Path**: Initially run SOLA/crossfade in the inference worker after RVC and publish the result directly to the output slot. This avoids another inter-stage handoff. Measure whether postprocessing delays the following inference before introducing a separate output-processing stage.
- **Event-Driven Scheduling**: Wake stages when a slot is ready and pass slot identifiers/metadata through bounded queues. This requires a preparation worker and a serial inference worker, not a separate thread for every individual operation.
- **Defaulting to `"server"` Mode**: Evaluate defaulting new configurations to `input_mode = "server"`, while preserving an existing user's explicit mode and requiring device selection before starting audio.
- **Callback Boundary**: Input callbacks copy samples into an available owned, pre-allocated slot and signal readiness before returning; output callbacks fill the supplied `outdata` from completed audio. Move accumulation/splitting, result collection, allocation-heavy processing, logging, and notifications out of callbacks.
- **Preparation Boundary**: A preparation worker owns input accumulation and fixed-window assembly, independently of device block size or WebSocket audio frame boundaries. It may prepare chunk N+1 while inference handles chunk N, while preserving order for stateful filters/resamplers.
- **Inference Boundary**: The serial inference worker owns pitch/feature/RVC histories and model calls, then applies initial SOLA/crossfade postprocessing and publishes to output. Keep profile changes at safe processing boundaries.

### 3.3 Output Buffers: Bridge Production and Playback, Not Extra Batch Waiting

**Current implementation:** The existing bulk worker retains digital silence chunks (`0.0`) for at least 200 ms of consecutive silence, then skips them until nonzero output resumes. Main and monitor audio are tracked independently. The threshold is applied at chunk boundaries, so the retained silence can exceed 200 ms by up to one chunk. Playback callbacks fill shortages with silence; this allows queued audio to drain during silent periods, and does not drain backlog during sustained speech. To absorb inference-time jitter when playback resumes from an empty or drained buffer without retaining stale speech tails, both Server Mode (`LocalVoiceChangerInterface`) and Client Mode (`ClientAudio`) insert a chunk-relative silence preroll (`max(0.02, chunk_sec * 0.1)` s) when nonzero audio resumes after silence. Performance-only entries are retained for notifications. In Client Mode, a request with no converted audio ready receives no audio response; compatibility during extended silence still needs verification. This can shorten recorded silence and does not preserve timing between the two output streams. Latency and audio effects still need end-to-end measurement with real devices. Input DSP runs uncushioned frame-streaming RNNoise (`enable_noise_suppression`) incrementally during chunk accumulation on a dedicated real-time input-preparation thread (`prep_process`, fed via a 16-slot sub-chunk ring pool from `convert_chunk_bulk`), ahead of `bulk_process` which runs high-pass/low-pass filters, optional `input_pitch_shift`, and the shared hysteresis noise gate (`noise_gate.py`, applied to both `RVCPipeline` conversion and passthrough output), which holds open for at least 200 ms below its close threshold and checks 10 ms RMS windows across the current input chunk so an onset in the crossfade region reopens the gate immediately. Short noise bursts above the opening threshold can also reopen the gate.

#### 3.3.1 Silence-Skip Underrun Mechanism and Relative Preroll Cushion

When silence skipping drains `out_queue` (or Client Mode's `nextPlayback` timeline) to an initial buffered depth of $B_0 = 0$, playback of the first nonzero chunk in a new utterance starts with `0` margin ahead of the audio clock:

1. **Arrival Deadline Coupling and Boundary Quantization**:
   Let $D = \text{chunk\_sec}$ be the chunk playback duration, $t_k = t_0 + kD$ ($k = 0, 1, 2, \dots$) be the input chunk boundaries, $T_n$ be the end-to-end conversion and handoff latency of chunk $C_n$ ($n \ge 0$), and $B_0 \ge 0$ be the silence buffer depth present when $C_0$ begins playing.
   - **Throughput bound**: Sustained operation requires average conversion time not to exceed chunk duration ($\bar{T} \le D$) so input does not accumulate ahead of the worker.
   - **Non-underrun jitter budget**: Chunk $C_0$ accumulates during $[t_0, t_1]$ and finishes conversion at $t_1 + T_0$; chunk $C_n$ accumulates during $[t_n, t_{n+1}]$ and reaches playback at $t_{\text{out}, n} = t_{n+1} + T_n$ (when no worker backlog precedes it). With initial margin $B_0$, playback of $C_0$ starts at $t_1 + T_0 + B_0$ and plays for duration $D$ until $t_2 + T_0 + B_0$; chunks $C_0 \dots C_{n-1}$ sustain playback until $t_{n+1} + T_0 + B_0$. Avoiding an underrun before $C_n$ arrives therefore requires $t_{n+1} + T_n \le t_{n+1} + T_0 + B_0$, which simplifies to $T_n - T_0 \le B_0$. When silence skipping drains the buffer to $B_0 = 0$, even when $T_0 < D$ and $T_1 < D$, any chunk $C_1$ slower than $C_0$ ($T_1 > T_0$) leaves an underrun gap on $[t_2 + T_0,\ t_2 + T_1]$ of duration $T_1 - T_0$:

```mermaid
sequenceDiagram
    participant Input
    participant Buffer
    participant Pipeline
    participant Output

    activate Input
    Input->>Buffer: t0 - Capture C0 (chunk size D)
    activate Buffer
    Input-->>Buffer: Stream C0 samples (1/2)
    Note over Buffer: Accumulate C0 [t0, t1] (fixed chunk D)
    Input-->>Buffer: Stream C0 samples (2/2)
    Buffer->>Pipeline: t1 - Enqueue C0 (chunk size D)
    deactivate Buffer
    activate Pipeline

    Input->>Buffer: t1 - Capture C1 (chunk size D)
    activate Buffer
    Pipeline->>Output: t1 + T0 - Emit converted C0 (T0 < D)
    deactivate Pipeline
    activate Output
    Note over Output: Play C0 [t1 + T0, t2 + T0] (duration D, B0 = 0)
    Input-->>Buffer: Stream C1 samples
    Buffer->>Pipeline: t2 - Enqueue C1 (chunk size D)
    deactivate Buffer
    activate Pipeline

    Input->>Buffer: t2 - Capture C2 (chunk size D)
    activate Buffer
    Input-->>Buffer: t2 + T0 - Stream C2 (C0 playback ends)
    deactivate Output
    Note over Output: Underrun gap [t2 + T0, t2 + T1] (T1 - T0)
    Pipeline->>Output: t2 + T1 - Emit converted C1 (T0 < T1 < D)
    deactivate Pipeline
    activate Output
    Buffer->>Pipeline: t3 - Enqueue C2 (chunk size D)
    deactivate Buffer

    Note over Output: Play C1 [t2 + T1, t3 + T1] (duration D)
    deactivate Output
    deactivate Input
```

   - **Callback quantization**: In Server Mode, `audio_input_callback` drains `convert_chunk_bulk_queue_out` only at 10 ms callback ticks, so sub-millisecond inference jitter that misses one 10 ms tick adds a full 10 ms step to $T_n$.
2. **Waveform Discontinuities (Click Artifacts)**:
   When `out_queue` is empty during continuous speech, `audio_output_callback` fills one 10 ms block with `0.0` (`outdata.fill(0)`). Because `CrossfadeProcessor.apply` has stitched $C_{n-1}$ and $C_n$ into continuous nonzero waveforms, inserting a 10 ms digital-silence notch produces two abrupt vertical step transitions ($y \neq 0 \to 0.0$ and $0.0 \to y \neq 0$) heard as clicks. Before commit [`2283fa2ff44733e3eabdbb0eb551de8968ba1013`](https://github.com/Maki-Daisuke/vcclient-forge/commit/2283fa2ff44733e3eabdbb0eb551de8968ba1013), continuously enqueueing silent chunks preserved whatever queue cushion had built up from prior underflows or spikes, trading latency accumulation for jitter immunity.
3. **Why Consumer-Side Queue Floors Are Avoided**:
   Halting consumption in `audio_output_callback` when `out_queue.qsize()` drops to a fixed floor $K$ (e.g., 2–3 blocks) would trap the final $K$ blocks in `out_queue` whenever silence skipping stops chunk production. Depending on noise-gate release timing, trailing speech samples remain trapped in the queue at the end of an utterance and are emitted at the start of the next utterance. Letting `out_queue` drain completely to `0` plays out the full tail of every utterance and discards accumulated latency, while prepending silence only on resumption after silence rebuilds a cushion without trapping prior speech.
4. **Relative Preroll Formula (`max(0.02, chunk_sec * 0.1)`)**:
   - The term `chunk_sec * 0.1` sets the initial jitter budget $B_0$ to 10% of the configured chunk duration $D = \text{chunk\_sec}$. Longer inference runs encounter more OS scheduler preemptions, GIL contention, and clock-frequency shifts, so expected conversion-time jitter ($T_n - T_0$) scales with compute duration; because practical settings match `chunk_sec` to the hardware's inference budget ($\bar{T} \le D$), `0.1 * chunk_sec` scales $B_0$ proportionally to that jitter budget.
   - Separately, in terms of user-visible latency, each chunk already requires one full chunk interval $D$ for input framing before conversion begins; reserving $B_0 = 0.1 D$ adds 10% of that inherent single-chunk buffering interval at utterance onset.
   - The `0.02` s (20 ms = two 10 ms blocks) floor covers one 10 ms `audio_input_callback` collection-boundary quantization step plus one 10 ms block of inference-jitter margin on short chunks ($\le 200\text{ ms}$). For longer chunks (e.g., `0.5` s), the target scales to 50 ms (`5` blocks).
5. **Replenishment Rules, Constraints, and Trade-Offs**:
   - **Resumption-only trigger**: Preroll is inserted only on initial stream start and when nonzero audio resumes after trailing digital silence (`0.0`), not during mid-utterance underruns (where prepending zeros would extend an active dropout).
   - **Shortfall-only top-up**: Server Mode enqueues only `max(0, target_blocks - queue.qsize())` zero blocks and Client Mode clamps `nextPlayback` via `Math.max(nextPlayback, context.currentTime + prerollSec)` so partial queue drains across brief pauses do not accumulate extra delay.
   - **Trade-offs**: Each utterance following silence incurs `max(20 ms, 0.1 * chunk_sec)` of additional initial playback latency. Preroll does not prevent underruns when an intra-utterance conversion spike exceeds the available jitter budget ($T_n - T_0 > B_0$), and backlog during uninterrupted speech without silent pauses still requires the one-way pipeline changes in Section 3.2.

In the current `sounddevice.OutputStream(callback=...)` design, PortAudio supplies `outdata` and determines when samples are needed. The application keeps completed samples between worker completion and these callbacks; the driver/PortAudio buffers do not replace that worker-to-callback handoff.

Server Mode therefore uses a bounded playback buffer to supply the requested number of samples at each callback. Make completed audio available to the next output callback without deliberately waiting for additional converted chunks. The callback must fill all of `outdata`, including silence for any missing samples.

Client Mode can send converted audio as soon as it is ready, without an additional server-side batch-accumulation stage. Bound any pending transport data so a slow receiver cannot create an unlimited backlog. Playback buffering belongs at the client AudioWorklet, which consumes samples on the audio clock.

An alternative blocking `OutputStream.write()` design can delegate more buffering to PortAudio, but the call can wait for output capacity; it must not stall the inference worker. The selected callback design keeps production and playback independent.

### 3.4 Bounded Latency and Discontinuity Recovery

- **Input Backlog / Overflow**: Bound pending input by audio duration and oldest-sample age, not only the number of Queue objects. Discard old, unprocessed audio in whole inference-chunk units when the latency budget is exceeded, preserving a recent aligned window instead of trying to play every stale sample.
- **Output Backlog / Overflow**: Bound playback and transport age separately. Discard obsolete output under a defined recovery policy so dropping input does not leave an old output backlog playing first.
- **Output Underflow**: This means playback needs samples that are not ready. Never wait for inference inside the output callback; fill the missing portion with silence and count the event. Input backlog and output underflow are different conditions.
- **Discontinuities**: Carry sample positions/timestamps and a continuity generation through processing. When input is skipped or a stream restarts, reset or rebuild resampler/filter state, F0/feature history, and SOLA/crossfade history as appropriate. Reject obsolete in-flight results from an earlier generation at safe worker/output boundaries.
- **Ownership**: Define who reads/writes each buffer and performs drops/resets. Do not concurrently clear or overwrite data that a worker or callback is consuming. Reporting and recovery coordination stay outside the real-time callbacks.

The purpose is to bound user-visible delay and recover toward current audio, not to increase inference throughput by dropping samples. Persistent overload remains observable through dropped-duration and underflow counters.

[Upstream issue #1682](https://github.com/w-okada/voice-changer/issues/1682) reports a response delay after roughly 30 minutes idle, cleared by restarting v2.2.2's Beatrice-only build. It motivates long-duration tests, but does not establish the cause in this RVC fork. Input-driven collection alone normally adds a wait until the next callback; progressive delay instead calls for checking accumulated queue age, processing deficits, and input/output clock drift. Even a 100 ppm clock difference corresponds to 180 ms over 30 minutes.

### 3.5 Select Buffer Data Structures After Defining Stream Contracts

The one-way stream architecture requires bounded sample handoffs; it does **not** prescribe a ring buffer. Choose the storage for each producer/consumer boundary after specifying its access pattern, timing requirements, overflow policy, and ownership.

| Boundary                                   | Required behavior                                                                                                                                            | Candidates to evaluate                                                                                                                                                           |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Input callback/receiver → inference worker | Append incoming samples, assemble fixed inference windows, bound backlog by duration, discard stale input at window boundaries, preserve continuity metadata | **Phase 1: Python standard-library `queue.Queue` carrying fixed-duration blocks**; later, a sample ring with a staging window if measurements justify it                         |
| Inference worker → native output callback  | Publish completed samples immediately, allow callback-sized reads across inference-block boundaries, bound playback age, fill a shortage with silence        | **Phase 1: Python standard-library `queue.Queue` carrying fixed-duration output blocks**; later, a sample FIFO/ring or callback-side remainder buffer if measurements justify it |
| Inference worker → Client Mode sender      | Publish a completed frame without waiting for more inference output, bound pending send age, discard obsolete output if the receiver falls behind            | **Phase 1: Python standard-library bounded frame queue** with timestamps/generations                                                                                             |

**Initial implementation decision: use Python's standard `queue.Queue` for the stream handoffs.** Queue fixed-duration blocks so `maxsize` corresponds to a known audio-time budget, and configure a finite capacity. A bound expressed only as a count of arbitrarily sized objects would not provide a stable latency limit. Define non-blocking callback behavior and overflow/underflow handling explicitly: callbacks must never wait for the inference worker, stale input is discarded in aligned chunks, and missing output is filled with silence.

Evaluate the initial queues against callback worst-case execution time, lock/wakeup overhead, allocations and copies per block, variable callback frame counts, overflow/underflow semantics, and recovery after discontinuities. Optimize only if measurements show the queue implementation materially contributes to callback deadline misses, allocation pressure, or latency.

Do not add a C++ toolchain solely to use a ring-buffer wrapper such as [`elijahr/ringbuf`](https://github.com/elijahr/ringbuf) or a separately compiled CFFI binding. A Pure-Python lock-free SPSC ring may be prototyped later, but Python-level synchronization and runtime guarantees must be evaluated rather than assumed; compare its correctness and measured callback behavior against the simpler bounded queue before adopting it.

The upstream RVC [real-time GUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/realtime_gui.py) instead uses a fixed-block duplex `sd.Stream`, runs inference inside the same callback, and writes directly to `outdata`. Its shifted PyTorch history arrays and noise-reduction `output_buffer` are not a worker-to-playback handoff. That design comparison informs callback constraints, but does not determine the data structure for VCClient's separate-worker stream pipeline.

### 3.6 Latency and Quality Targets

- Measure inference duration, queue age, and actual microphone-to-output latency separately; report p50/p95/p99 and underrun counts with hardware, execution provider, model, and settings.
- Device callback size is not model chunk size. The current 10 ms device callback feeds an accumulator, while `RVCSlotInfo.chunk_sec` defaults to 500 ms.
- The pipeline's 160-sample processing unit at 16 kHz corresponds to 10 ms, but does not establish the minimum usable input window for every model. Validate feature/F0 alignment, receptive-field requirements, and quality before shrinking chunks.
- Target measured local round-trip latency of **100 ms or less** on specified configurations. Include accumulation, algorithmic delay, resampling, scheduling, transfers, inference, and playback buffering in that measurement.

### 3.7 Future Roadmap: Audio Adapter Contracts, Output Routing, and Control Separation

Control-plane architecture—decoupling the snapshot-driven session lifecycle (`GET` / `PUT` / `DELETE .../session`, backed by engine `run(snapshot)` / `stop()` with `409 Conflict` active guards and snapshot-controlled recording), pure configuration storage, and explicit compute-device auto-selection—is defined in **[Snapshot-Driven Conversion Engine & Decoupled Storage/Device APIs](./snapshot-driven-pipeline-and-stateless-control-api.md)**. That document is the single source of truth for configuration handling and session control, replacing the earlier `ConfigurationManager` acceptance/notification/application draft.

From the **audio-pipeline perspective**, this separation relies on explicit audio-format, routing, and state-ownership contracts between interchangeable input/output adapters and inference components (`RVCPipeline` and candidate pipelined/single-graph variants):

- **Input/Output Adapter Independence**: The Svelte 5 UI now supports both Server Mode (native audio) and Client Mode (browser audio over `/api/ws/audio`) and has replaced the legacy `web_front/` bundles. As future work, browser audio may use independently selectable WebSocket-backed input/output adapters rather than a coupled "Client Mode" switch: first reproducing the native/native and browser/browser combinations (already working), and later evaluating native input with browser output or browser input with native output. The earlier Server/Client Mode descriptions specify the initial paired configurations, not a permanent coupling between input and output; mode names could remain as presets. Mixed routing requires explicit format conversion, clock-drift and network-jitter handling, and disconnect/recovery policies before it is supported; it does not introduce multiple simultaneous inputs or multi-user sessions.
- **Routing and Monitor Output Contract**: Preserve the existing monitor capability: the minimum routing contract is **one selected input, one main output, and one optional monitor output**, not a single output only. Keep the monitor's signal source distinct from its destination adapter. Each enabled output needs independently owned bounded buffering/read positions, rate conversion and gain as required, and its own overflow/underflow and failure policy. Outputs must not compete to consume one queue, and a slow or disconnected output must not block inference or the other output. Account for independent playback clocks and define safe buffer lifetime if audio storage is shared. Arbitrary output counts are not required for the initial modularization.
- **Audio State Ownership on Session Changes**: Keep input context (`extra_chunk`), resampler/filter state, and inference/crossfade histories under explicit pipeline ownership; preserve compatible state across live-safe snapshot updates, reset invalidated histories, and reject obsolete in-flight results when a session stops or changes structural profile. Uninterrupted in-flight replacement and cross-component state transfer are later improvements, not prerequisites for modularization.
- **Reactive Control Libraries**: Evaluate RxPY (`reactivex`) or lightweight signals only if control-plane needs later justify them; library adoption is not decided, and reactive notifications belong strictly on control boundaries—never on real-time audio-sample handoffs.

---

## 4. Architectural Pivot: From Monolithic Graph Fusion to Concurrent Hybrid Pipelining

### 4.1 Empirical Findings on Modern Hardware

The theoretical "Boost Mode" concept originally assumed that eliminating host-to-device transfers between sub-models (ContentVec, RMVPE, FAISS, and RVC) would produce substantial latency reductions, justifying full end-to-end graph fusion into a single ONNX model.

Empirical micro-benchmarks on AMD Ryzen 9 7950X (AVX-512) and NVIDIA GeForce RTX 4090 (24 GB VRAM) evaluated this hypothesis:

1. **Host-to-Device Transfer Latency Is Negligible**:
   - Audio input chunk (16.0 KB, 512 samples @ 16 kHz): 18.3 μs roundtrip.
   - ContentVec embeddings (147.0 KB): 37.2 μs roundtrip.
   - CUDA kernel dispatch overhead: 6.8 μs; stream synchronization: 0.6 μs.
   - Cumulative PCIe DMA latency accounts for less than 0.05 ms across the entire pipeline. Graph fusion to avoid PCIe transfers solves an insignificant bottleneck.

2. **Sequential Small-Kernel Workloads Penalize GPU Execution**:
   - RMVPE pitch estimation (256 ms audio): **CPU took 7.35 ms vs RTX 4090 taking 16.91 ms (CPU was 2.3× faster)**.
   - For batch size 1 and small dynamic tensor dimensions, GPU execution suffers from kernel launch overhead, memory dispatch latency, and thread under-utilization compared to Zen 4 large L3 cache and AVX-512 vector units.

3. **Sub-Model Latency Breakdown**:
   - ContentVec feature extraction: CPU 12.07 ms vs RTX 4090 4.89 ms.
   - FAISS top-1 retrieval (10,000 vectors): CPU 3.94 ms.
   - Total Preparation Stage (ContentVec + RMVPE + FAISS): **CPU 23.37 ms vs RTX 4090 25.74 ms**.
   - HiFi-GAN Vocoder Synthesis: CPU 145.43 ms vs **RTX 4090 11.71 ms (12.4× speedup)**.

### 4.2 The Concurrent Hybrid Architecture

Because CPU preparation ($T_{\text{prep}} \approx 23.4\text{ ms}$) is faster than GPU preparation, and GPU vocoder synthesis ($T_{\text{synth}} \approx 11.7\text{ ms}$) is 12.4× faster than CPU vocoder synthesis, the optimal architecture is a 2-stage concurrent hybrid pipeline decoupled by a bounded double-buffered queue:

```text
Chunk N+1 (CPU): [Audio Accumulator] -> [ContentVec] -> [RMVPE] -> [CPU FAISS] -> Intermediate Features
                                                                                          |
                                                             (Bounded Queue Transfer: 37.2 μs)
                                                                                          v
Chunk N (GPU):                                               [IO Binding] -> [HiFi-GAN Vocoder] -> Output Audio
```

Effective per-chunk latency is:
$$T_{\text{effective}} = \max(T_{\text{prep\_CPU}}, T_{\text{synth\_GPU}}) = \max(23.4\text{ ms}, 11.7\text{ ms}) = 23.4\text{ ms}$$

This eliminates vocoder latency from the perceived pipeline time without requiring monolithic graph fusion, custom ONNX FAISS operators, or complex dynamic-shape CUDA Graph workarounds.

### 4.3 GPU IO Binding and Scoped CUDA Graphs

In `nvidia` editions, `NvTensorRTRTXExecutionProvider` (Ampere / RTX 30 series and newer) already executes all three pipeline sessions (`pitch_estimator`, `embedder`, and `rvc`) with internal CUDA Graph capture enabled through standard `session.run()` calls (see [TensorRT-RTX & CUDA Graph Evaluation](./tensorrt-rtx-and-cuda-graph-evaluation.md)). For `CUDAExecutionProvider` (used on Turing GPUs or when comparing a dedicated GPU vocoder stage in the concurrent hybrid pipeline), Standard Mode leaves `RMVPE` and `FCPE` un-graphed (plain `session.run()` returns empty outputs on run 2+ when CUDA Graph is enabled), whereas Boost Mode (`rvc_boost_fused`) already performs whole-pipeline `CUDAExecutionProvider` CUDA Graph replay via baked `rvc_p_len`, `STFT -> Conv1D` DFT rewriting, and `fold_fcpe_squeeze_if()` (see [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md)). In Standard Mode, `CUDAExecutionProvider`-level graph optimization remains scoped exclusively to the standalone vocoder stage via `IOBinding`:
- Pre-allocate device memory for feature/F0 input tensors and audio output waveforms using ONNX Runtime `IOBinding`.
- Tensor shapes for the vocoder remain static for a given chunk size (`[1, T, D]`).
- Scoped `CUDAExecutionProvider` graph capture may be evaluated conditionally for the isolated vocoder session if measurements show a benefit beyond standard execution.

---

## 5. Optimization Roadmap

```mermaid
flowchart LR
   A["Phase 0: Baseline"] --> B["Phase 1: Server-First Defaults & Fixed-Chunk Worker"]
   B --> C["Phase 2: Stable Runtime Shapes & GPU IO Binding"]
   C --> D["Phase 3: Concurrent Hybrid Pipeline (CPU Prep + GPU Vocoder)"]
   D --> E["Phase 4: Lightweight Vocoder Exploration (DDSP / Streamable)"]
```

### Phase 0: Measurement Baseline

- Record stage timings, transfers, queue age, allocation hot spots, underruns, and measured round-trip latency before optimization.
- Track pending input duration, oldest-input age, completed-result waiting time, playback/transport backlog, dropped audio duration, and output underflows separately. Run continuous and silent-input tests for at least 30 minutes to expose long-term delay growth and clock drift.
- Keep representative recordings for speech, silence, consonants, pitch transitions, and chunk boundaries. Record model/provider/settings alongside results.
- **Acceptance**: A reproducible baseline and quality comparison procedure; performance improvements are measured rather than inferred from framework choices.

### Phase 1: Server-First Defaults & Fixed-Chunk Worker

- Default new configurations to Server Mode and preserve existing selections.
- Reorganize `convert_chunk_bulk_internal()` as the serial inference owner rather than adding another model-inference thread. Replace input-callback-driven result collection with direct worker-to-output publication; separate input submission from output delivery.
- Keep native input callbacks limited to copying samples into an available pre-allocated slot and signaling the preparation stage. The preparation worker assembles fixed-length windows and performs independent pre-inference work for chunk N+1 while the inference worker processes chunk N.
- Define per-boundary producer/consumer contracts and start with standard-library `queue.Queue` instances carrying fixed-duration blocks and bounded audio-time capacity. Use an explicitly owned pre-allocated slot pool for callback/preparation handoff; replace repeated audio-history concatenation with fixed-capacity storage and contiguous staging where necessary. Benchmark alternative ring implementations only if the queue baseline shows a measurable bottleneck.
- Keep RMVPE/FCPE, ContentVec, and RVC calls serial in the inference worker initially; their model histories and accelerator resources require ordered ownership. Run SOLA/crossfade after RVC in the same worker and publish completed audio directly to output buffers. Split postprocessing into another stage only if profiling shows it delays the next inference enough to justify the extra handoff.
- Output callbacks only consume available audio and fill shortages with silence.
- Define the shared input/output adapter contract for both modes, implementing native audio first and connecting the WebSocket-backed adapter for browser Client Mode. Keep overlap, search region, and history/context fixed for each profile, separately from device callback sizes.
- Publish native/monitor audio directly to their bounded playback buffers; publish Client Mode output to the sender as soon as ready, with bounded transport backlog and client-side playback buffering.
- Move settings changes and notifications out of audio callbacks. Implement time-based backlog limits, aligned stale-input/output drops, discontinuity generations, history recovery, and safe handling of obsolete in-flight results.
- **Acceptance**: Prepared chunk N+1 can be ready while the inference worker runs chunk N; callbacks never wait for inference or queue capacity; and completed output reaches its destination without another input callback/message. Verify slot ownership/reuse, bounded queue age, sample counts across block/slot boundaries and rate conversion, overload drops, underflow silence, restart/profile changes, and discontinuity recovery. Long-duration tests must keep buffer age within budget without progressive delay growth. Compare stage timings, allocations, and audio quality with the Phase 0 baseline; retain the simpler path if overlap does not improve measured latency or throughput.

### Phase 2: Stable Runtime Shapes & GPU IO Binding

- **Implemented baseline**: `OrtSingleOutputRunner` (`backend/vcclient/device/ort_runner.py`) reuses shape-keyed, double-buffered host `OrtValue` output arrays via ONNX Runtime `IOBinding` (`clear_binding_inputs()` + `bind_cpu_input()` + `run_with_iobinding()` + `synchronize_outputs()`) across `ContentvecOnnx` (requesting only the active layer output), `RMVPEOnnxPitchEstimator`, `FCPEOnnxPitchEstimator`, `RVCInferencerOnnxF0`, and `RVCInferencerOnnxNoF0`, paired with pre-allocated NumPy buffers in `RVCPipeline`, `CrossfadeProcessor`, `RnnoiseProcessor`, `InputPitchShifter`, and `LocalVoiceChangerInterface`, and DirectML `SessionOptions` (`enable_mem_pattern = False`, `execution_mode = ORT_SEQUENTIAL`) in `configure_directml_session_options()`.
- Next, evaluate fixed runtime input shapes (including static dimension derivation for NPU front-ends) and device-resident `OrtValue` handoffs across stages. Fixed-shape export or named-dimension overrides remain follow-up options, not prerequisites for every improvement.
- Define shapes per stage: waveform `[1, N]`, ContentVec/RVC features `[1, T, D]`, pitch `[1, T]`, and model-specific outputs. Preserve RMVPE/FCPE padding and feature/F0 alignment requirements.
- For GPU stages where stage-to-stage data stays on device, evaluate pre-allocated device `OrtValue` inputs/outputs alongside the existing host-output `IOBinding`. `SessionOptions.enable_mem_pattern` is already `True` by default; enabling it alone is not a new optimization.
- Keep CPU/DirectML tuning separate from CUDA-specific capture.
- If static export proves beneficial, extend [`export2onnx.py`](../backend/vcclient/voice_changer/slot_manager/onnx_exporter/export2onnx.py) while retaining existing model compatibility.
- **Acceptance**: Measured transfer/timing improvements with stable memory use and equivalent audio quality; normal inference remains available.

### Phase 3: Concurrent Hybrid Pipeline (CPU Prep + GPU Vocoder)

- Formally decouple CPU preparation (ContentVec, RMVPE/FCPE, FAISS retrieval) from GPU vocoder synthesis via a bounded double-buffered queue.
- Compare with the single-graph experiment. RMVPE and transfer microbenchmarks motivate the split but only cover the measured hardware and workload.
- Intermediate features (ContentVec embeddings + quantized F0) are transferred to GPU memory via pinned buffers and IO Binding.
- **Acceptance**: $T_{\text{effective}} = \max(T_{\text{prep\_CPU}}, T_{\text{synth\_GPU}})$ verified under live audio streaming with underrun rates at or below baseline.

### Phase 4: Lightweight Vocoder Exploration (DDSP / Streamable)

- Evaluate lightweight vocoder architectures (such as DDSP, streamable ConvNeXt vocoders) to compress GPU synthesis time below 5 ms.
- If vocoder synthesis time is reduced below 5 ms, evaluate offloading ContentVec to GPU (where it runs in 4.89 ms) while maintaining RMVPE on CPU, balancing both stages at ~7.5 ms.
- **Acceptance**: Lower overall roundtrip latency while maintaining objective audio quality metrics (PESQ/STOI) within acceptable variance.

---

## 6. Summary

The operational foundation is a **one-way stream pipeline around the inference worker**: lightweight input submission, worker-owned fixed-length processing, and direct output publication with bounded buffer age and discontinuity recovery.

The component benchmarks motivate a **proposed concurrent hybrid pipeline**:
1. **CPU Preparation**: ContentVec, RMVPE, and FAISS run concurrently on host CPU where small-kernel execution is faster (RMVPE 7.35 ms CPU vs 16.91 ms GPU) and retrieval requires no custom ONNX operators.
2. **GPU Synthesis**: HiFi-GAN vocoder executes on GPU with IO Binding where parallel compute provides substantial acceleration (11.71 ms GPU vs 145.43 ms CPU).
3. **Double Buffering**: Host and device stages overlap across consecutive chunks, with the slower stage setting the ideal steady-state throughput. Measure coordination and transfer overhead and the end-to-end latency of each chunk.

Monolithic graph fusion is implemented as per-model Boost Mode (`index_ratio = 0`; see [Boost Mode Architecture & Per-EP Dispatch Rationale](./boost-mode-architecture-and-ep-dispatch-rationale.md)), while ONNX-native feature retrieval and concurrent hybrid pipelining remain conditional experiments to compare against it. See the [implementation roadmap](./implementation-roadmap.md#4-evaluate-inference-optimizations).

Reference constraints: [CUDA EP / CUDA Graphs](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#using-cuda-graphs-preview), [DirectML session options](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html#configuration-options), and [TensorRT dynamic-shape profiles](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#explicit-shape-range-for-dynamic-shape-input).
