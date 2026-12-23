======================================================================
  VCClient Forge - Quick Start Guide
======================================================================
* For Japanese instructions, please see README_ja.txt.

Thank you for downloading VCClient Forge!

----------------------------------------------------------------------
1. How to Launch
----------------------------------------------------------------------

* Note for NVIDIA edition (Windows / Linux):
  Please update your NVIDIA GPU driver to the latest version before use
  (CUDA 13-compatible, R580 or newer). CUDA Toolkit and cuDNN are bundled,
  so separate installation is not required.

Windows
-------

[Desktop App (Recommended)]

Double-click "vcclient-forge.exe".

[Web Browser Mode]

Double-click "start.bat".
Your default browser will automatically open at:
http://localhost:18888/

macOS
-----

* Requirements: Apple Silicon (M-series), macOS 14 (Sonoma) or newer.

[Desktop App (Recommended)]

First Launch: Open Terminal in this folder and run:

  sh MacStart.command

* For subsequent launches, simply double-click "MacStart.command" in Finder!

[Web Browser Mode]

Open Terminal in this folder and run:

  ./start.sh

Your default browser will automatically open at:
http://localhost:18888/

Ubuntu Linux
------------

[Requirements & Dependencies]

- OS: Ubuntu 24.04 LTS or newer (glibc >= 2.39)
- For the desktop app and local (Server Mode) audio:

  sudo apt-get update && sudo apt-get install -y libportaudio2 libwebkitgtk-6.0-4 7zip

[Desktop App (Recommended)]

Execute "./vcclient-forge" in Terminal.

[Web Browser Mode]

Execute "./start.sh" in Terminal. On a desktop, your default browser
opens at http://localhost:18888/. On a headless server, start "./main"
and connect from a browser using your remote access setup. Browser
(Client Mode) audio does not require an audio server on the backend host.

[Experimental WebGPU acceleration on Linux]

Requires a working Vulkan GPU driver and the Vulkan loader (libvulkan.so.1).
On Ubuntu the loader is provided by "libvulkan1". While stopped, select
a [WebGPU] device in Settings or run automatic device selection.

----------------------------------------------------------------------
2. Upgrading from an Older Forge Release or w-okada VC v2.0.78
----------------------------------------------------------------------

Quit the old app and back up its "settings" and "model_dir" folders.
Copy them into the freshly extracted Forge folder before first launch.
Forge migrates numeric model folders to a NanoID layout with catalog.json.
Older versions cannot read the migrated layout. To roll back, use the
original installation or restore both backups.

----------------------------------------------------------------------
3. Initial Setup Note
----------------------------------------------------------------------

On startup, Forge downloads missing RVC modules (ContentVec, pitch
estimators, etc.). This may take several minutes on the first launch.
If your model list is empty when the app opens, Forge shows the Sample
models dialog. To open it later, choose Sample models in the Model Upload header.
You can also upload a model you already have.

----------------------------------------------------------------------
4. Documentation & Troubleshooting
----------------------------------------------------------------------

- Getting Started:
  https://github.com/Maki-Daisuke/vcclient-forge/blob/forge/docs/en/getting-started.md
- Audio Routing (Discord / OBS / VRChat):
  https://github.com/Maki-Daisuke/vcclient-forge/blob/forge/docs/en/audio-routing.md
- Tips (Quality, Low Latency, Noise Reduction):
  https://github.com/Maki-Daisuke/vcclient-forge/blob/forge/docs/en/tips.md
- Remote Setup (--remote):
  https://github.com/Maki-Daisuke/vcclient-forge/blob/forge/docs/en/remote-setup.md
- User Guide (UI & Settings Reference):
  https://github.com/Maki-Daisuke/vcclient-forge/blob/forge/docs/en/user-guide.md
- Troubleshooting:
  https://github.com/Maki-Daisuke/vcclient-forge/blob/forge/docs/en/troubleshooting.md

----------------------------------------------------------------------
5. Support & Links
----------------------------------------------------------------------
- Project Site: https://github.com/Maki-Daisuke/vcclient-forge
- Issues:       https://github.com/Maki-Daisuke/vcclient-forge/issues
======================================================================
