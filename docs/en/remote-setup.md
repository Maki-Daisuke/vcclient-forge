# Remote Setup (`--remote`)

You can run voice conversion on a stronger GPU PC or Linux server and use VCClient Forge on a separate lightweight PC (for example, a Windows gaming or streaming laptop) over your LAN or a VPN such as Tailscale.

## Architecture Overview

When started with `--remote`, the desktop app skips starting a local Python backend and opens a local TCP proxy on `127.0.0.1:18888` that forwards traffic to the remote conversion server.

```mermaid
flowchart LR
    subgraph ClientPC ["Client PC (e.g. Windows)"]
        App["vcclient-forge.exe --remote=192.168.x.y:18888"]
        Proxy["Local proxy (127.0.0.1:18888)"]
        Mic["Local Mic / Virtual Cable"]
        App --> Proxy
        Mic <--> App
    end

    subgraph Network ["Trusted Network"]
        Net["LAN / Tailscale"]
    end

    subgraph ServerPC ["Conversion Server (e.g. Linux GPU)"]
        Backend["./main (0.0.0.0:18888)"]
    end

    Proxy <-->|"HTTP / WebSocket"| Net
    Net <-->|"TCP 18888"| Backend
```

## Step 1: Start the Conversion Server

On the GPU PC or server (for example, Ubuntu Linux):

```bash
./main
```

By default, `./main` listens on `0.0.0.0:18888`. You can customize the binding address and port:

```bash
./main --host 0.0.0.0 --port 18888
```

- Headless servers do not need a local audio server when clients use **Client Mode**.
- Allow inbound TCP traffic on port `18888` (or your custom `--port`) in the server's firewall so your client PC can reach it.
- On the first run, the server downloads the required RVC modules into `modules/`.

## Step 2: Launch the Desktop Client with `--remote`

On your client PC, pass the server's IP address or hostname:

### Windows

```powershell
.\vcclient-forge.exe --remote=192.168.x.y:18888
```

### Linux / macOS

```bash
./vcclient-forge --remote=192.168.x.y:18888
```

### Supported Address Forms

- Short flag: `-r 192.168.x.y:18888`
- Default port omitted: `--remote=192.168.x.y` (defaults to port `18888`)
- Tailscale or LAN hostname: `--remote=gpu-box.tailnet.ts.net` (or full URL such as `http://gpu-box.tailnet.ts.net:18888/`)

> [!TIP]
> On Windows, you can create a shortcut to `vcclient-forge.exe`, open **Properties**, and append `--remote=192.168.x.y:18888` to the **Target** field for one-click remote startup.

## Step 3: Select Local Audio Devices in Client Mode

1. Expand **Audio Devices** and switch the mode toggle to **Client Mode**.
2. Select your local microphone in **Input Device (Microphone)**.
3. Select your local headphones or virtual audio cable (for Discord/OBS) in **Output Device (Speaker)**, and optionally set **Monitor Output Device (Speaker)** to your headphones.
4. Select a model on the server and click **Start**.

<img width="680" alt="Audio Devices panel in Client Mode" src="https://github.com/user-attachments/assets/ee91ecd9-c86f-4d61-92c1-b8f2c76a9345" />

## Why There Are No Certificate Warnings

Browsers require a secure context (`https://`, `localhost`, or `127.0.0.1`) to grant microphone access. Because the desktop client's built-in proxy exposes the remote server at `http://127.0.0.1:18888`, the embedded webview satisfies that requirement without self-signed TLS certificates or "connection is not private" prompts. You may still see the normal microphone permission prompt.

## Security Notice

> [!CAUTION]
> Traffic between the client PC and the conversion server is **plain HTTP and WebSocket without encryption or authentication**. Only use `--remote` over a trusted LAN or an encrypted private network such as **Tailscale** or another VPN. Do **not** expose TCP port `18888` directly to the public internet.
