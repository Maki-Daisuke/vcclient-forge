# Audio Routing (Discord / OBS / VRChat)

This guide explains how to choose between **Server Mode** and **Client Mode**, send your converted voice to Discord, OBS, or VRChat through a virtual audio cable, and configure advanced audio device options.

## How Signal Flow Works

To use VCClient Forge as a microphone in another app, send **Output Device (Speaker)** to a virtual audio cable and optionally monitor the voice through headphones on **Monitor Output Device (Speaker)**.

```mermaid
flowchart LR
    Mic["Microphone"] --> Forge["VCClient Forge"]
    Forge -->|"Output Device (Speaker)"| Cable["Virtual Audio Cable"]
    Cable --> Apps["Discord / OBS / VRChat"]
    Forge -->|"Monitor Output Device (Speaker)"| HP["Headphones"]
```

## Server Mode vs. Client Mode

Switch modes at the top of **Audio Devices** while conversion is stopped.

| Aspect | Server Mode (Recommended Locally) | Client Mode |
| :-- | :-- | :-- |
| Where audio devices are opened | Directly on the backend PC via PortAudio/WASAPI | Inside the browser or desktop webview |
| Best for | Local desktop use on the same PC | Remote setups (`--remote`) or headless servers |
| Output device selection | Full per-device selection, plus **Monitor Output Device (Speaker)** | Depends on browser support (some browsers use **System default** only) |
| Windows exclusive mode & sample rate | Available via **Advanced Settings** | Managed by the OS and browser |
| Echo Cancellation / AGC / browser noise suppression | Not used (use Forge's **Noise Suppression** section) | Available under **Client Mode Only** and **Volume Control** |

<img width="680" alt="Audio Devices panel in Server Mode" src="https://github.com/user-attachments/assets/ecab848a-6851-4595-a979-01f4b7a95286" />

## Send Converted Voice to Discord, OBS, or VRChat

### 1. Install a Virtual Audio Cable

- **Windows**: Install a virtual audio driver such as [VB-Cable](https://vb-audio.com/Cable/) (exposes `CABLE Input` for playback and `CABLE Output` for recording).
- **macOS**: Install a virtual audio driver such as [BlackHole](https://existential.audio/blackhole/) (`BlackHole 2ch`).
- **Linux**: Create a virtual sink/source pair in PipeWire or PulseAudio (for example, a null sink whose monitor acts as the virtual microphone).

### 2. Configure VCClient Forge

1. Stop conversion if it is running.
2. Expand **Audio Devices** and select **Server Mode** (or **Client Mode** if running Forge with `--remote`).
3. Set **Input Device (Microphone)** to your physical microphone.
4. Set **Output Device (Speaker)** to the virtual cable's playback side (for example, `CABLE Input (VB-Audio Virtual Cable)` on Windows or `BlackHole 2ch` on macOS).
5. Optionally set **Monitor Output Device (Speaker)** to your **headphones** so you can hear the converted voice yourself. Leave it **Unselected** if you do not need self-monitoring.
6. Click **Start**.

> [!WARNING]
> Always use **headphones** for **Monitor Output Device (Speaker)**. Using open speakers can feed your converted voice back into the microphone and produce echo or howling.

### 3. Select the Virtual Microphone in Your Target App

- **Discord**: **User Settings** → **Voice & Video** → set **Input Device** to the virtual cable's recording side (for example, `CABLE Output`). Consider disabling Discord's built-in noise suppression and echo cancellation if you already use Forge's **Noise Suppression** section (see [Tips](tips.md#clean-noise-free-input)).
- **OBS Studio**: In **Settings** → **Audio** (or an **Audio Input Capture** source), select `CABLE Output` (or your virtual microphone) as the mic input.
- **VRChat**: Open **Settings** → **Audio** and choose `CABLE Output` (or your virtual microphone) as the microphone.

## Client Mode Device Selection

When using **Client Mode**, audio devices are provided by the browser or webview. Use **Detect devices** after connecting a headset or granting microphone permission. On browsers that do not support selecting an audio output device, Forge displays a note indicating that the browser's default output device is used and disables the output and monitor dropdowns.

<img width="680" alt="Audio Devices panel in Client Mode" src="https://github.com/user-attachments/assets/ee91ecd9-c86f-4d61-92c1-b8f2c76a9345" />

## Advanced Audio Device Settings (Server Mode)

Toggle **Advanced Settings** at the bottom of **Audio Devices** to reveal extra controls:

### WASAPI Shared vs. WASAPI Exclusive (Windows)

On Windows, Forge shows WASAPI devices by default. With **Advanced Settings** enabled, each WASAPI device offers two entries:

- **`WASAPI Shared`**: Shares the device with other apps through the Windows audio mixer. Use this as the default choice for compatibility and virtual cables.
- **`WASAPI Exclusive`**: Requests direct access to the device for lower buffering overhead. Other apps cannot play to or record from that device while Forge is running, and unsupported formats or rates can fail to open.

### Show legacy devices (Windows)

Enable **Show legacy devices** (visible when **Advanced Settings** is on and Windows audio devices are present) to list older host APIs such as MME and DirectSound alongside WASAPI. Use this if a device does not work reliably under WASAPI.

### Channel

Select which input channel to read from a multi-channel audio interface (default: `1`). Only channels supported by the selected device and sample rate are listed.

### Sample rate (Hz)

Each device row lets you keep **Auto** or pick a specific sample rate reported by the device. Leaving it on **Auto** is suitable for most setups; pick an explicit rate if a device requires matching a fixed mixer or interface rate (for example, `48000` Hz).

### Detect devices

Click **Detect devices** after plugging in or unplugging a microphone, headset, or virtual cable while conversion is stopped. This refreshes the available device list without restarting Forge.
