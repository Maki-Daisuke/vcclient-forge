---
type: design
title: "Optional Sample Model Import"
description: "Why Forge offers optional sample downloads in the UI and what that requires of download sources."
tags: [onboarding, rvc, models]
timestamp: 2026-12-15T00:00:00Z
---

# Optional Sample Model Import

## Rationales

- **Let users choose a voice.** Users can try a single sample, add another later, or start with a model they already have.
- **Reduce startup time and avoid unused downloads.** Waiting until the user chooses a sample keeps those downloads off the startup path and saves bandwidth and disk space for samples they skip.
- **Make the choice informed.** The picker shows the download size, credits, source, and terms of use so users can decide whether the sample suits their needs.

## Download and add from the UI

Forge opens **Sample models** when it starts with an empty model list. Users can dismiss the picker and reopen it later from **Model Upload**.

When the user selects **Download and add**, the browser fetches the model and its matching index, when available, directly from the distribution source. Each asset's `downloadUrl` accepts an ordered list of URLs so Forge tries mirror URLs sequentially when an earlier URL fails, verifying the downloaded bytes against the expected size and SHA-256 digest regardless of which URL served them. Forge adds them through the same upload flow used for a model the user supplies. The entire operation stays in the UI, so users can choose a sample, follow its progress, and start using it without handling the files themselves.

## Limitations

- **Download sources must allow CORS.** The browser fetches the files directly, so an external source must allow requests from the address where Forge is open. This applies to the download destination after redirects as well. A distribution page can offer a manual download even if its file server does not allow Forge to fetch it. Users can download the files from the linked source and add them through **Model Upload** in that case.
- **Forge must be open in a secure browser context.** Use HTTPS or a local address such as `localhost` so the browser can verify the files before import.
- **Startup can still require downloads.** Forge may need to download voice conversion components before it is ready.
- **In-memory download and upload size.** The picker buffers downloaded files in memory for SHA-256 verification and uploads them in one multipart request. On Windows, the desktop WebView2 runtime caps in-memory `Blob` storage at 500 MiB (`524,288,000` bytes), failing larger multipart uploads with `net::ERR_BLOB_OUT_OF_MEMORY`. The built-in samples therefore include only the `.onnx` model files (about 110 MB each) and omit their large `.index` files (337–967 MB), while the catalog format retains optional `index` support for smaller index files that fit within embedded WebView memory limits. Users add one sample at a time, and when using Forge on a remote machine, the browser downloads the files and then uploads them to that machine.
