---
type: design
title: "Optional MIGraphX Acceleration on Linux x64"
description: "Proposed on-demand MIGraphX runtime for both Linux x64 editions and the decision to defer Windows ML and the AMDGPU EP."
tags: [linux, windows-ml, amd, amdgpu, migraphx, rocm, onnxruntime, packaging, frontend]
timestamp: 2026-12-28T00:00:00Z
---

# Optional MIGraphX Acceleration on Linux x64

**Planned.** Offer the MIGraphX plugin in both `linux-x64-standard` and `linux-x64-nvidia`. Keep the [current distribution matrix](./npu-cpu-hardware-acceleration-and-universal-distribution.md#54-consolidated-production-edition-matrix) and avoid a separate AMD edition. Downloading only the required GPU kernels keeps unused ROCm files out of both packages.

On a mixed system, **Preferred Device** could list both `[CUDA] NVIDIA …` and `[MIGraphX] AMD …`. Each [RVC pipeline](../backend/vcclient/voice_changer/voice_change_manager/vc_pipelines/rvc_pipeline.py) would still use one compute target. Splitting pitch estimation, feature extraction, and synthesis across GPUs is a separate [pipelining experiment](./hybrid-cpu-gpu-pipeline-architecture.md).

## User experience

1. Preserve the existing [device selection](./device-config-and-unified-hardware-descriptor.md) and startup flow. No first-run prompt, notification, or automatic runtime download. Users can start conversion with the available providers.
2. For an eligible GPU missing its pinned runtime, show an inline offer and download button under **Inference Settings → Preferred Device**—**AMD GPU acceleration available** on first-time setup, or **AMD GPU acceleration update required** when only an older `runtimes/rocm/<old>/` version is present on disk (letting existing device reconciliation fall back to an available provider such as WebGPU or CPU until updated). Label the button with the size of the missing packages, e.g. **Download (1.27 GB)**. Keep the section collapsed if the user left it closed.
3. On click, confirm the GPU name, download size, installed size, and temporary space requirement on the inference host. Show progress and cancellation inline. Users need no ROCm version or GPU architecture selection.
4. While conversion is stopped, register the plugin, refresh the catalog, and test the target with a real model using the [existing warmup and chunk benchmark](../backend/vcclient/device/device_selector.py). If no model is ready, defer the test until one is available.
5. On success, replace the download offer with the normal device entry and offer **Use now** or **Later**. Preserve the current device and chunk settings unless the user chooses to change them. On failure, keep the previous configuration usable and show the cause and a retry action.

## Discovery and installation

The backend detects hardware and installs files on the machine running inference, even when the UI runs elsewhere. Remote installation permissions remain an open decision.

- On native Linux x64, inspect [KFD topology](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_topology.c) at `/sys/class/kfd/kfd/topology/nodes/*/properties`. Read each AMD GPU's `gfx_target_version` (e.g. `120000` → `gfx1200`, `120001` → `gfx1201`) before installing ROCm userspace. Match the adapter to a tested target and skip the offer if identification is uncertain. Sysfs topology is world-readable, whereas ROCm execution requires read/write access to `/dev/kfd` and the adapter's DRM render node (`/dev/dri/renderD*`); verify device-node access before offering the download, and if a matched GPU lacks permission (e.g. missing `render` group or seat ACL), withhold the download and log or surface the permission requirement rather than failing silently. The host supplies the GPU driver.
- Pin AMD wheel URLs, versions, sizes, and SHA-256 hashes in Forge. Verify downloads before extracting into a staging directory. Preserve the [wheel layout](https://github.com/ROCm/TheRock/blob/main/docs/packaging/python_packaging.md) under a writable, versioned directory such as `runtimes/rocm/10.2.0/`. Activate only a complete installation matching the release's pinned manifest (ignoring unpinned older directories rather than loading unverified runtime combinations), and remove obsolete `runtimes/rocm/<old>/` directories once a new version has been extracted and validated. This avoids invoking pip inside PyInstaller, changing system packages, or accumulating ~5 GB per upgrade on disk.
- Share the EP, MIGraphX libraries, and ROCm core and math libraries across targets of the same release. Add one `rocm-sdk-device-gfx*` wheel per required architecture under the shared `_rocm_sdk_libraries/` tree.
- Load shared libraries on demand from the versioned directory via sibling-wheel `$ORIGIN` `RUNPATH` entries and explicit absolute-path preloading (`RTLD_GLOBAL`, matching TheRock's Python initialization model and Forge's Linux `preload_dlls` path), then register `onnxruntime_ep_migraphx/libmigraphx-ep.so` by absolute path with the bundled ONNX Runtime (ORT). Avoid setting a global `LD_LIBRARY_PATH` at startup: glibc caches missing `LD_LIBRARY_PATH` directories as `nonexisting` on first lookup (ignoring directories unpacked later in the same process), `LD_LIBRARY_PATH` overrides `RUNPATH` across unrelated providers, and launchers stay decoupled from ROCm directory versions. Follow the [plugin registration API](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/usage.html) and Forge's [WebGPU integration](../backend/vcclient/device/providers/webgpu.py) for device enumeration and explicit session binding.

## Download budget

Measured from AMD's Linux x86-64 wheel sizes and ZIP entry lengths for ROCm 10.2.0 and CPython 3.14. The shared files are [onnxruntime-ep-migraphx](https://stable.repo.amd.com/rocm/onnxruntime/whl-next/onnxruntime-ep-migraphx/) `1.0.0+rocm10.2.0`, [migraphx-libs](https://stable.repo.amd.com/rocm/migraphx/whl-next/migraphx-libs/) `2.19.0+rocm10.2.0`, [rocm-sdk-core](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-core/) and [rocm-sdk-libraries](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-libraries/).

| Components | Download | Unpacked |
| --- | ---: | ---: |
| Shared files | 853 MB | 4.04 GB |
| [gfx1200](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-device-gfx1200/) only (RX 9060 XT) | 416 MB | 746 MB |
| [gfx1201](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-device-gfx1201/) only | 349 MB | 717 MB |
| Shared files + gfx1200 | **1.27 GB** | **4.78 GB** |
| Shared files + both targets | **1.62 GB** | **5.50 GB** |

Decimal units, rounded independently. These archive totals exclude staging space and compilation caches. Runtime dependency coverage still needs testing.

## Validation before release

- The inspected EP wheel declares `onnxruntime~=1.29.0`. [Forge locks](../backend/uv.lock) `onnxruntime` and `onnxruntime-gpu` at 1.32.0 in their respective editions. [ORT's plugin design](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/packaging.html#dependency-on-onnx-runtime) accommodates both distributions. Verify native compatibility and in-process activation without restart in both packaged builds, and test on a clean Linux host without `/opt/rocm` installed to confirm that library resolution and runtime kernel compilation (`hiprtc` / Comgr) work solely from the extracted wheels.
- Start with the RX 9060 XT. Verify GPU execution and inspect CPU fallback separately for Standard and Boost Mode. Compare output, cold startup, and sustained conversion latency against the [Linux WebGPU baseline](./cross-platform-ep-benchmarks.md) before changing automatic selection priorities.
- On mixed hardware, verify CUDA and ROCm library coexistence, adapter identity, and switching in both directions. Test interrupted downloads and failed activation with the previous device still available.

## Windows ML and the AMDGPU EP

**Decision (2026-12-28).** Evaluate the standalone MIGraphX plugin on Linux x64 first. Keep DirectML in the Windows `standard` edition and defer Windows ML integration. The [current benchmarks](./cross-platform-ep-benchmarks.md#3-benchmark-matrix-p50--p95-ms) show DirectML meeting the 80 ms chunk budget on several Windows systems with Boost enabled. They do not compare DirectML, WebGPU, and MIGraphX on the same Radeon GPU.

### Linux distribution and backend selection

The upstream [AMDGPU build script](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/b2782b98472dc1c01a68eefd4b61832146239eeb/tools/ci_build/build.py#L773-L778) enables MIGraphX for `--use_amdgpu` and adds DirectML only on Windows. In the inspected [routing implementation](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/b2782b98472dc1c01a68eefd4b61832146239eeb/src/amdgpu/gpu_ep.cc#L56-L72), ordinary automatic selection on Linux routes to MIGraphX. An explicit HIP profile has a separate path. Forge has not tested a source build.

[AMD's stable ORT index](https://stable.repo.amd.com/rocm/onnxruntime/whl-next/) listed only `onnxruntime-ep-migraphx`. The [PyPI AMDGPU package](https://pypi.org/project/onnxruntime-ep-amdgpu/0.0.0/) was a placeholder. Revisit a shared AMDGPU integration when AMD publishes usable Linux binaries and the wrapper offers a measurable benefit or simplifies maintenance.

### Windows deployment and adoption criteria

[Windows ML 2.x](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers) deprecates `MIGraphXExecutionProvider` in favor of `AMDGPUExecutionProvider`. Both ship in the [same Windows ML package](https://github.com/microsoft/WindowsML/wiki/Windows-ML-Execution-Provider-Releases#amd-gpu-and-migraphx-amd). This deprecation applies to the Windows ML interface. The upstream [automatic selection policy](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/b2782b98472dc1c01a68eefd4b61832146239eeb/src/amdgpu/gpu_routing_policy.h#L57-L92) generally selects MIGraphX for `gfx11` and `gfx12` and DirectML for older GPUs, subject to workload overrides. The released Windows binary's routing remains unverified.

Downloading hardware-specific EPs through the catalog requires **Windows 11 24H2 (build 26100) or later** and compatible drivers. Older systems would still need the existing inference path. Supporting both paths adds deployment and testing costs while limiting who can use the new provider.

Revisit using Windows ML solely for EP discovery and installation if DirectML maintenance becomes a constraint or same-GPU testing shows a meaningful reduction in sustained conversion latency or missed deadlines.
