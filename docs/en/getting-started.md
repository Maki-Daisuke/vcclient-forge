# Getting Started

This tutorial walks through launching VCClient Forge, adding your first voice model, selecting your microphone and headphones, and hearing converted audio for the first time.

<img width="760" alt="VCClient Forge main window" src="https://github.com/user-attachments/assets/4d0127b1-9913-4822-9b54-4f9a56c9fdfa" />

## 1. Launch VCClient Forge

Extract the release archive for your platform to any folder. Two launch options are available:

| Platform | Desktop App (Recommended) | Web Browser Mode |
| :-- | :-- | :-- |
| **Windows** | Double-click `vcclient-forge.exe` | Double-click `start.bat` (opens `http://localhost:18888/`) |
| **macOS** | First launch: run `sh MacStart.command` in Terminal. Later: double-click `MacStart.command` | Run `./start.sh` in Terminal |
| **Ubuntu Linux** | Run `./vcclient-forge` in Terminal | Run `./start.sh` in Terminal (or `./main` on a headless server) |

> [!NOTE]
> On **NVIDIA editions** (Windows / Linux), install a CUDA 13-compatible NVIDIA driver (R580 or newer) before launching. On **Ubuntu Linux**, install the required packages first (`libportaudio2`, `libwebkitgtk-6.0-4`, `7zip`; see [Troubleshooting](troubleshooting.md#linux-dependencies-and-webgpu--vulkan-issues) for details).

### First-Launch Module Download

On the first start, Forge automatically downloads the shared RVC modules it needs into the `modules/` folder (ContentVec, Japanese HuBERT, RMVPE, and FCPE) and verifies each file with SHA-256, while AstraF0 is bundled directly with Forge. Downloads run in parallel and can take several minutes depending on your connection. If a primary download URL fails, Forge automatically falls back to a mirror URL.

## 2. Add a Voice Model

When the model list is empty on startup, Forge opens the **Sample models** dialog automatically. You can also open it later from **Upload** → **Sample models**.

### Option A: Add a Built-in Sample Model

1. In the **Sample models** dialog, review the credit and terms of use for the model you want.
2. Click **Download and add**.
3. Forge downloads the model, verifies its integrity, and adds it to **Model Selection**.

<img width="560" alt="Sample models dialog" src="https://github.com/user-attachments/assets/011456d2-1099-4376-81c6-e781160b4fd1" />

### Option B: Upload Your Own Model

1. In **Model Selection**, click **Upload** to open **Model Upload**.
2. Drop a `.zip` archive onto **Drop a ZIP here or select a ZIP file**, or pick individual files using **Select Model File** (`.pth` or `.onnx`) and **Select Index File (optional)** (`.index`).
3. Click **Upload**. Legacy `.pth` models are converted to ONNX during import.

<img width="560" alt="Model Upload dialog" src="https://github.com/user-attachments/assets/4a700c75-7a46-4a5a-9f69-01a5a8888c1f" />

Once added, click the model card in **Model Selection** to select it (conversion must be stopped to switch models). If this is the first time a model is present, Forge also runs automatic compute-device selection to pick an available accelerator.

## 3. Select Your Microphone and Headphones

Expand **Audio Devices** in the right-hand controls column:

1. Leave the mode toggle on **Server Mode** for local use on the same PC.
2. Choose your microphone in **Input Device (Microphone)**.
3. Choose your headphones (or a virtual audio cable if routing to Discord or OBS) in **Output Device (Speaker)**.
4. Leave **Monitor Output Device (Speaker)** set to **Unselected** unless you are sending **Output Device (Speaker)** to a virtual cable and want to hear yourself in headphones.

<img width="680" alt="Audio Devices panel in Server Mode" src="https://github.com/user-attachments/assets/ecab848a-6851-4595-a979-01f4b7a95286" />

> [!WARNING]
> If you listen through speakers instead of headphones while monitoring, the converted audio can feed back into your microphone and cause howling or echo.

## 4. Start Conversion and Wait for Warmup

Click **Start** on the left side of the conversion panel and speak into your microphone.

- During the first start with a model (especially on `[TensorRT-RTX]`, `[OpenVINO]`, or `[MLX]`), Forge warms up the pipeline and status displays **Warming up…**. This can take longer the first time.
- Compiled results are cached locally, so subsequent starts with the same model and settings warm up faster.
- Watch the **Input Volume** and **Output Volume** meters to confirm audio is flowing.

## 5. First Adjustments to Try

Once you hear converted audio, adjust these controls while running:

- **Pitch Adjustment** (`-24` to `24`, step `1`): Shifts the output pitch in semitones to match the target voice range.
- **Formant Shift** (`-3` to `3`, step `0.1`): Adjusts vocal timbre/resonance without changing pitch. Small changes (around `±0.5` to `±1.5`) often sound more natural than large shifts.
- **Input Volume** (expand **Volume Control**, `0` to `10`, default `2`): Raise if your microphone level is too quiet on the input meter, or lower if it hits `0 dBFS`.
- **Output Volume** (expand **Volume Control**, `0` to `10`, default `1`): Adjust the converted output level sent to your headphones or virtual cable.

## Next Steps

- [Audio Routing (Discord / OBS / VRChat)](audio-routing.md) — Route your converted voice into voice chat or streaming apps using a virtual audio cable.
- [Tips: Quality, Low Latency, and Noise Reduction](tips.md) — Tune voice naturalness, reduce delay, and clean up microphone noise.
- [Remote Setup (`--remote`)](remote-setup.md) — Run conversion on a separate GPU PC or server over your LAN or Tailscale.
- [User Guide (UI & Settings Reference)](user-guide.md) — Look up every screen section, control, and range in layout order.
- [Troubleshooting](troubleshooting.md) — Diagnose missing audio, crackling, driver errors, and reset settings.
