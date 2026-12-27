# User Guide (UI & Settings Reference)

This reference describes every control in the VCClient Forge interface in layout order. For step-by-step setup, see [Getting Started](getting-started.md).

<img width="760" alt="VCClient Forge main window" src="https://github.com/user-attachments/assets/4d0127b1-9913-4822-9b54-4f9a56c9fdfa" />

## Header

- **VCClient Forge**: Application title.
- **Language selector**: Switches the UI language (saved locally in browser/webview storage).
- **Theme toggle**: Switches between light and dark color themes.

## Model Selection

- **Reload**: Reloads the model list and current settings from the backend.
- **Upload**: Opens the **Model Upload** dialog.
- **Reorder**: Enabled when two or more models are present. Drag and drop model cards to change their display order, then click **Apply order** (or **Cancel**).
- **Model cards**: Click a card while conversion is stopped to select that model. Cards show their position number, icon, name, and any status tag (`Downloading`, `Unreadable model`, `Unsupported model`).

### Sample Models Dialog

Automatically opens on first launch when no models are stored; also accessible from **Upload** → **Sample models**. Each entry displays the model name, credit, **Source** link, license/terms link, and a **Download and add** button with the approximate download size in MB. Downloads are SHA-256 verified before import.

<img width="560" alt="Sample models dialog" src="https://github.com/user-attachments/assets/011456d2-1099-4376-81c6-e781160b4fd1" />

### Model Upload Dialog

Supports importing RVC models from either:

- **Drop a ZIP here or select a ZIP file** (`.zip`): Inspects the archive and lets you choose which model and optional index inside the ZIP to import.
- **Select Model File** (`.pth` or `.onnx`) and **Select Index File (optional)** (`.index`).

Legacy `.pth` files are converted to ONNX during import.

<img width="560" alt="Model Upload dialog" src="https://github.com/user-attachments/assets/4a700c75-7a46-4a5a-9f69-01a5a8888c1f" />

## Selected Model & Voice Controls

Next to the selected model portrait and heading:

- **Boost Mode** checkbox (default OFF, saved per model): Reduces conversion time by fusing inference stages. Changeable while stopped (on macOS, pitch-enabled models require the **FCPE** pitch estimator); hovering shows a summary tooltip. While enabled, **Formant Shift** is locked during conversion, while **Pitch Adjustment** and **Input Pitch Shift** remain live-adjustable. Tune your voice settings with **Boost Mode** off first, then enable **Boost Mode** once you settle on settings you like (see [Tips](tips.md#balance-chunk-frames-and-extra-frames)).
- **Advanced Settings** button: Opens **Model Advanced Settings** (see below).
- **Pitch Estimator**: Selects `RMVPE` (default) or `FCPE`. Can be changed only while stopped; disabled if the model does not support pitch.
- **Index Rate**: `0%`–`100%` (step `1%`, default `0%`). Enabled when the model includes an index file. In **Boost Mode**, starting conversion above `0%` embeds a compact index into the fused graph (when the index format and size fit the device's Boost Mode memory limit) and keeps **Index Rate** adjustable while running; starting at `0%` skips index loading and locks **Index Rate** until stopped. If an index exceeds the Boost Mode memory limit or uses an unsupported format, Forge starts without the index and displays a notice recommending **Boost Mode** off when you need that index.
- **Pitch Adjustment**: `-24`–`24` (step `1`). Disabled if the model does not support pitch.
- **Formant Shift**: `-3`–`3` (step `0.1`, default `0.0`). Disabled if the model does not support pitch. In **Boost Mode**, it can be adjusted while stopped and is locked during conversion.

### Model Advanced Settings Dialog

- **Name**: Display name for the model card.
- **Select Icon**: Upload a PNG, JPEG, WebP, GIF, AVIF, or BMP image.
- **Embedder**: `Auto`, `ContentVec`, or `Japanese HuBERT (rinna)`. Match the embedder used to train the model; changeable only while stopped.
- **Input Pitch Shift**: `-12`–`12` (step `1`, default `0`). Shifts input voice pitch before conversion (and passthrough) and combines with **Pitch Adjustment**. Changes preview live while running and revert if cancelled.
- **Delete model**: Removes the model and its files after confirmation. Disabled while conversion is running.
- **Save** / **Cancel**.

<img width="560" alt="Model Advanced Settings dialog" src="https://github.com/user-attachments/assets/9b0884f5-2ec9-4b9d-b08d-5d3a4b62a5fc" />

## Transport & Monitor Column (Left)

- **Start / Stop**: Starts or stops voice conversion. Hovering over a disabled **Start** button shows why it cannot start (for example, missing model or unselected device).
- **Passthrough**: Sends unconverted microphone audio directly to the output. Optionally shows a confirmation dialog when **Confirm Before Enabling Passthrough** is enabled.
- **Record**: Records output audio and downloads it as `output.wav` when stopped.
- **Input Volume / Output Volume meters**: Real-time level meters spanning `−60`, `−40`, `−20`, and `0 dBFS`.
- **Buffer chart & metrics**: Plots recent **Input Buffer** and **Output Buffer** durations alongside a reference line for **Chunk frames (seconds)**, plus numeric readouts for **Input Buffer**, **Output Buffer**, and **Conversion time** (in seconds).
- **Clear**: Clears the buffer chart history.

## Collapsible Settings Sections (Right)

Each section can be expanded or collapsed, and its open/closed state is remembered.

### Inference Settings

| Control | Range / Options | Notes |
| :-- | :-- | :-- |
| **Preferred Device** | Detected compute devices (for example, `[TensorRT-RTX]`, `[CUDA]`, `[OpenVINO]`, `[OpenVINO] CPU (QDQ)`, `[DirectML]`, `[WebGPU]`, `[MLX]`, `CPU`) | Changeable while stopped. **Auto-select** tests GPU and default `CPU` devices; on Intel CPUs (Windows/Linux x64), select `[OpenVINO] CPU (QDQ)` manually. |
| **Auto-select** | Action button | Tests available devices against a ready model and chooses a device and recommended chunk size. |
| **Chunk frames (seconds)** | `0.05`–`1` s (log slider; default `0.5` s) | Audio duration processed per step. Changeable while stopped. |
| **Extra frames (seconds)** | `0.01`–`2` s (log slider; default `0.5` s) | Additional context passed to conversion. Changeable while stopped. |

<img width="680" alt="Inference Settings panel" src="https://github.com/user-attachments/assets/2e51f439-b5da-4ad2-99af-0eaabb351063" />

### Audio Devices

| Control | Range / Options | Notes |
| :-- | :-- | :-- |
| **Input/Output Mode** | **Server Mode** / **Client Mode** | Changeable while stopped. |
| **Input Device (Microphone)** | Available input devices or **Unselected** | Physical microphone source. |
| **Output Device (Speaker)** | Available output devices or **Unselected** | Headphones, speakers, or virtual audio cable input. |
| **Monitor Output Device (Speaker)** | Available output devices or **Unselected** | Optional secondary output (typically headphones). |
| **Advanced Settings** (switch) | On / Off | In **Server Mode**, reveals `WASAPI Exclusive` entries (Windows), input **Channel**, per-device **Sample rate (Hz)** (`Auto` or supported rates), and **Show legacy devices** (Windows). |
| **Show legacy devices** | Checkbox (Windows, inside Advanced) | Includes non-WASAPI APIs such as MME and DirectSound. |
| **Detect devices** | Action button | Refreshes the audio device list. |

<img width="680" alt="Audio Devices panel in Server Mode" src="https://github.com/user-attachments/assets/ecab848a-6851-4595-a979-01f4b7a95286" />

### Volume Control

| Control | Range / Default | Notes |
| :-- | :-- | :-- |
| **Automatic Gain Control (Client Mode Only)** | On / Off | Shown in **Client Mode** only; changeable while stopped. Disables manual **Input Volume** while active. |
| **Input Volume** | `0`–`10` (log slider; default `2`) | Scales microphone level before conversion. |
| **Output Volume** | `0`–`10` (log slider; default `1`) | Scales converted audio output level. |

### Noise Suppression

| Control | Range / Default | Notes |
| :-- | :-- | :-- |
| **Noise Suppression (RNNoise)** | On / Off (default ON) | Suppresses steady background noise before conversion. |
| **Noise Gate** | On / Off (default ON) | Mutes quiet input below the threshold. |
| **Noise gate threshold** | `-100` to `0 dB` (step `1 dB`, default `-60 dB`) | Active while **Noise Gate** is enabled. |
| **High-pass Filter** | On / Off (default OFF) | Attenuates low-frequency rumble below cutoff. |
| **High-pass cutoff** | `20`–`200 Hz` (step `1 Hz`, default `100 Hz`) | Active while **High-pass Filter** is enabled. |
| **Low-pass Filter** | On / Off (default OFF) | Attenuates high-frequency hiss above cutoff. |
| **Low-pass cutoff** | `3500`–`15000 Hz` (step `1 Hz`, default `12000 Hz`) | Active while **Low-pass Filter** is enabled. |
| **Client Mode Only** | **Enable Echo Cancellation**, **Enable Noise Suppression** | Browser/webview input processing; enabled in **Client Mode** while stopped. |

<img width="680" alt="Noise Suppression panel" src="https://github.com/user-attachments/assets/e1d64e6c-6f73-4b5b-9035-30fad66f3401" />

## Bottom Navigation Bar

- **Advanced Settings**: Opens global UI preferences:
  - **Confirm Before Enabling Passthrough** (default ON)
  - **Realtime Display** (toggles live buffer/meter updates)
- **Log**: Opens the log viewer window (updates automatically every 2 seconds; also has a **Refresh** button).
- **About**: Shows the VCClient Forge version, upstream credit, links to the GitHub project page and Issues, disclaimer, and Lucide icon license.
