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

When the user selects **Download and add**, the browser fetches the model and its matching index, when available, directly from the distribution source. Forge adds them through the same upload flow used for a model the user supplies. The entire operation stays in the UI, so users can choose a sample, follow its progress, and start using it without handling the files themselves.

## Limitations

- **Download sources must allow CORS.** The browser fetches the files directly, so an external source must allow requests from the address where Forge is open. This applies to the download destination after redirects as well. A distribution page can offer a manual download even if its file server does not allow Forge to fetch it. Users can download the files from the linked source and add them through **Model Upload** in that case.
- **Forge must be open in a secure browser context.** Use HTTPS or a local address such as `localhost` so the browser can verify the files before import.
- **Startup can still require downloads.** Forge may need to download voice conversion components before it is ready.
- **Samples can be large.** The current downloads range from about 448 MB to 1.08 GB, including the matching index. Users add one sample at a time. When using Forge on a remote machine, the browser downloads the files and then uploads them to that machine.
