# Troubleshooting

## No Audio Output (3-Step Check)

Follow this order to isolate where audio stops flowing:

```mermaid
flowchart TD
    Start["No converted audio heard"] --> Step1{"1. Does Input Volume meter move when you speak?"}
    Step1 -->|"No"| Fix1["Check Input Device, OS mic permissions, mute switch, and Input Volume"]
    Step1 -->|"Yes"| Step2{"2. Enable Passthrough: do you hear your unconverted voice?"}
    Step2 -->|"No"| Fix2["Check Output Device / Monitor Output Device, OS volume, and virtual cable routing"]
    Step2 -->|"Yes"| Step3{"3. Disable Passthrough and check Output Volume meter"}
    Step3 -->|"No movement"| Fix3["Check Log window for model/inference errors, try Auto-select, or switch to CPU"]
    Step3 -->|"Moves"| Fix3b["Check Output Volume slider and downstream app input (e.g. Discord / OBS)"]
```

## Crackling, Dropouts, or High Delay

- Check **Conversion time** vs. **Chunk frames (seconds)** in the left monitor panel. If **Conversion time** is close to or higher than **Chunk frames (seconds)**, increase **Chunk frames (seconds)** in **Inference Settings**.
- If you switched **Pitch Estimator** to **RMVPE**, try switching back to **AstraF0** (default) or **FCPE** (while stopped) to reduce inference time.
- Run **Auto-select** in **Inference Settings** to pick a faster compute device and recommended chunk size.
- On laptops, confirm the PC is plugged into power and not throttled by battery-saver settings.

## Distorted Voice or Wrong Pitch

- **Clipping**: If the **Input Volume** or **Output Volume** meter regularly hits `0 dBFS`, lower the corresponding slider in **Volume Control** or reduce your OS microphone gain.
- **Wrong pitch range**: Adjust **Pitch Adjustment** (`-24` to `24`) or **Input Pitch Shift** (`-12` to `12` in **Model Advanced Settings**).
- **Garbled or robotic sound after changing embedder**: Open **Model Advanced Settings** and set **Embedder** back to **Auto** (or match the embedder the model was trained with).
- **Noise gate cutting off words**: Lower **Noise gate threshold** (for example, from `-60 dB` toward `-70 dB`) or disable **Noise Gate** temporarily to test.

## Noise, Echo, or Howling

- **Howling / feedback loop**: Do not monitor through open speakers. Use headphones for **Monitor Output Device (Speaker)**, or leave it **Unselected**.
- **Muffled speech or clipped word endings**: Turn off duplicate noise suppression / echo cancellation in Discord, OBS, or browser **Client Mode Only** options when **Noise Suppression (RNNoise)** is already enabled.
- **Background hum or hiss**: Enable **Noise Suppression (RNNoise)**, raise **Noise gate threshold** slightly, or enable **High-pass Filter** / **Low-pass Filter**.

<img width="680" alt="Noise Suppression panel" src="https://github.com/user-attachments/assets/e1d64e6c-6f73-4b5b-9035-30fad66f3401" />

## WASAPI Exclusive Errors (Windows)

`WASAPI Exclusive` requests exclusive access to an audio device and can fail if another app is using the device or if the selected sample rate is unsupported.

1. Stop conversion.
2. In **Audio Devices**, switch the affected device back to **`WASAPI Shared`** (or turn off **Advanced Settings** to hide exclusive entries).
3. If the device still fails to open, enable **Show legacy devices** inside **Advanced Settings** and try the MME or DirectSound entry.

## NVIDIA Driver Requirements (R580+)

The NVIDIA editions (`win-x64-nvidia`, `linux-x64-nvidia`, `linux-arm64-nvidia`) bundle CUDA 13 libraries and cuDNN 9 and require a Turing-generation or newer GPU with a **CUDA 13-compatible driver (R580 or newer)**.

- If `[TensorRT-RTX]` or `[CUDA]` does not appear or fails to warm up, update your NVIDIA driver to R580 or newer and restart VCClient Forge.
- On older NVIDIA GPUs on Windows, use the `win-x64-standard` package with `[DirectML]` instead.

## Linux Dependencies and WebGPU / Vulkan Issues

On Ubuntu 24.04 LTS or newer (`glibc >= 2.39`), install the dependencies for the desktop app and local (`Server Mode`) audio:

```bash
sudo apt-get update && sudo apt-get install -y libportaudio2 libwebkitgtk-6.0-4 7zip
```

## WebGPU device missing on Linux

WebGPU requires a Vulkan GPU driver and the system loader (`libvulkan.so.1`).
On Ubuntu the loader is provided by [`libvulkan1`](https://packages.ubuntu.com/noble/libvulkan1). Restart Forge after fixing the
Vulkan setup, then look for a `[WebGPU]` entry in Settings while conversion is
stopped. Auto-selection checks whether a candidate can warm up a model pipeline.
If the GPU is still unavailable, use another provider or CPU and check
`vcclient.log` for provider registration or device probe errors.

## Remote Connection Errors (`--remote`)

- **Stuck connecting to the remote server**: Confirm `./main` is running on the server and listening on the expected address/port (default `0.0.0.0:18888`). Check that the server firewall allows inbound TCP `18888`.
- **Tailscale / hostname fails**: Test the address with `ping` or verify the exact port if you changed `--port` on the server.
- **No microphone in browser mode over LAN**: Opening `http://<server-ip>:18888` directly in a browser does not provide a secure context for microphone capture. Launch the desktop app with `--remote=<server-ip>:18888` instead so it proxies locally via `http://127.0.0.1:18888` (see [Remote Setup](remote-setup.md)).
- **Local proxy port already in use**: Close any other VCClient Forge instance using port `18888` on the client PC.

## Checking Logs

- Click **Log** in the bottom navigation bar to view live backend logs in a dedicated window.
- On disk, logs are written to `vcclient.log` in the VCClient Forge folder. Include relevant error lines when reporting an issue on [GitHub Issues](https://github.com/Maki-Daisuke/vcclient-forge/issues).

## Resetting application settings

If a settings problem prevents VCClient Forge from working, you can restore the
application settings to their defaults. Keep a backup so that you can recover your
previous settings if needed.

1. Quit VCClient Forge. If you started it using `start.bat` or `start.sh`,
   press Ctrl+C in the terminal window as well.
2. In the VCClient Forge folder, rename `settings` to `settings.bak`.
3. Start VCClient Forge again. A new `settings` folder will be created.

Models and their individual settings in `model_dir` are not changed.

To restore the backup, quit VCClient Forge as described above, rename the new
`settings` folder to an unused name, and rename the backup to `settings`.
