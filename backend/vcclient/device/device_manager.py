from __future__ import annotations

import math
import platform
from typing import Any

from vcclient.logger import logger

from . import providers
from .data_types import DeviceConfig, DeviceType

# --- Hardware Detection & GPU Device Management ---

_device_catalog: list[DeviceConfig] = []


def reload_device_catalog() -> list[DeviceConfig]:
    """Discover available execution providers and construct sequential DeviceConfig catalog."""
    global _device_catalog
    catalog: list[DeviceConfig] = []

    # 1. Index 0 is strictly CPU
    catalog.append(
        DeviceConfig(
            id=0,
            canonical_id="cpu",
            provider="cpu",
            device_index=0,
            device_type="CPU",
            name="CPU",
            adapter_ram=0,
        )
    )

    # 2. NVIDIA GPUs (TensorRT-RTX: RTX 30 series+ / Ampere and newer)
    if is_tensorrt_rtx_available():
        for dev in providers.tensorrt_rtx.detect_tensorrt_rtx_devices():
            dev.id = len(catalog)
            catalog.append(dev)

    # 3. NVIDIA GPUs (CUDA)
    if is_cuda_available():
        nvidia_gpus = providers.cuda.detect_nvidia_gpus()
        for g in nvidia_gpus:
            catalog.append(
                DeviceConfig(
                    id=len(catalog),
                    canonical_id=f"cuda:{g.device_id_int}",
                    provider="cuda",
                    device_index=g.device_id_int,
                    device_type="GPU",
                    name=g.name,
                    adapter_ram=g.adapter_ram,
                )
            )

    # 3. DirectML (Windows) / CoreML (macOS)
    system = platform.system()
    if system == "Windows" and is_directml_available():
        sys_gpus = providers.directml.detect_windows_gpus()
        for g in sys_gpus:
            catalog.append(
                DeviceConfig(
                    id=len(catalog),
                    canonical_id=f"dml:{g.device_id_int}",
                    provider="directml",
                    device_index=g.device_id_int,
                    device_type="GPU",
                    name=g.name,
                    adapter_ram=g.adapter_ram,
                    metadata={"discrete": g.discrete},
                )
            )
    elif system == "Darwin":
        sys_gpus = providers.coreml.detect_macos_gpus()
        for g in sys_gpus:
            is_ane = g.device_id_int % 2 == 0
            compute_units = "ALL" if is_ane else "CPUAndGPU"
            dtype: DeviceType = "NPU" if is_ane else "GPU"
            canonical_id = f"coreml:ane:{g.device_id_int // 2}" if is_ane else f"coreml:gpu:{g.device_id_int // 2}"
            catalog.append(
                DeviceConfig(
                    id=len(catalog),
                    canonical_id=canonical_id,
                    provider="coreml",
                    device_index=g.device_id_int,
                    device_type=dtype,
                    name=g.name,
                    adapter_ram=g.adapter_ram,
                    metadata={"compute_units": compute_units},
                )
            )

    # 4. OpenVINO (Windows / Linux)
    if is_openvino_available():
        try:
            ov_devices = providers.openvino.detect_openvino_devices()
            for dev in ov_devices:
                catalog.append(
                    DeviceConfig(
                        id=len(catalog),
                        canonical_id=dev.canonical_id,
                        provider="openvino",
                        device_index=dev.device_index,
                        device_type=dev.device_type,
                        name=dev.name,
                        adapter_ram=dev.adapter_ram,
                        metadata=dev.metadata,
                    )
                )
        except Exception as e:
            logger.warning("OpenVINO detection failed: %s", e)

    # 5. WebGPU (Linux Vulkan: AMD / Intel / NVIDIA)
    if system == "Linux":
        try:
            for dev in providers.webgpu.detect_webgpu_devices():
                catalog.append(dev.model_copy(update={"id": len(catalog)}))
        except Exception as e:
            logger.warning("WebGPU detection failed: %s", e)

    _device_catalog = catalog
    logger.info(
        "Device catalog initialized with %s targets: %s",
        len(_device_catalog),
        [d.canonical_id for d in _device_catalog],
    )
    return _device_catalog


def get_device_catalog() -> list[DeviceConfig]:
    """Return active device catalog, reloading if empty."""
    if not _device_catalog:
        reload_device_catalog()
    return _device_catalog


def get_device(device_id: int) -> DeviceConfig:
    """Retrieve DeviceConfig by catalog index in O(1) time."""
    catalog = get_device_catalog()
    if 0 <= device_id < len(catalog):
        return catalog[device_id]
    # Negative values (e.g. legacy default -1) or out-of-bounds indices fall back to CPU (Index 0)
    return catalog[0]


def format_compute_device_key(device: DeviceConfig) -> str:
    """Return a portable hardware identity key combining canonical ID and adapter display name."""
    return f"{device.canonical_id}|{device.name}"


def resolve_device_by_key(
    compute_device_id: int,
    compute_device_key: str | None,
    catalog: list[DeviceConfig] | None = None,
) -> tuple[DeviceConfig, bool]:
    """Resolve a persisted compute device ID and portable hardware key against the active catalog."""
    devices = catalog if catalog is not None else get_device_catalog()
    assert devices, "Device catalog must contain at least CPU at index 0"
    if compute_device_key is None:
        if 0 <= compute_device_id < len(devices):
            return (devices[compute_device_id], True)
        return (devices[0], False)

    if (
        0 <= compute_device_id < len(devices)
        and format_compute_device_key(devices[compute_device_id]) == compute_device_key
    ):
        return (devices[compute_device_id], True)

    for dev in devices:
        if format_compute_device_key(dev) == compute_device_key:
            return (dev, True)

    return (devices[0], False)


def reconcile_persisted_compute_device(
    raw: object,
    saved_id: int,
    saved_key: str | None,
    saved_default_chunk: float | None,
    catalog: list[DeviceConfig] | None = None,
) -> tuple[int, str | None, float | None]:
    """Reconcile persisted `(compute_device_id, compute_device_key, default_chunk_sec)` across 4 lifecycle states."""
    devices = catalog if catalog is not None else get_device_catalog()
    assert devices, "Device catalog must contain at least CPU at index 0"
    valid_chunk = (
        saved_default_chunk
        if saved_default_chunk is not None and math.isfinite(saved_default_chunk) and 0.05 <= saved_default_chunk <= 5.0
        else None
    )
    had_device_key = isinstance(raw, dict) and "compute_device_key" in raw
    if not had_device_key:
        dev = devices[saved_id] if 0 <= saved_id < len(devices) else devices[0]
        return (dev.id, format_compute_device_key(dev), None)

    if saved_key is not None:
        dev, matched = resolve_device_by_key(saved_id, saved_key, catalog=devices)
        if matched:
            return (dev.id, saved_key, valid_chunk)
        return (0, None, None)

    dev = devices[saved_id] if 0 <= saved_id < len(devices) else devices[0]
    return (dev.id, None, valid_chunk)


def is_cuda_available() -> bool:
    """Check if CUDAExecutionProvider is available in the current runtime environment."""
    return providers.cuda.is_cuda_available()


def is_directml_available() -> bool:
    """Check if DmlExecutionProvider is available in the current runtime environment."""
    return providers.directml.is_directml_available()


def is_tensorrt_rtx_available() -> bool:
    """Check if NvTensorRTRTXExecutionProvider is available in the current runtime environment."""
    return providers.tensorrt_rtx.is_tensorrt_rtx_available()


def find_tensorrt_rtx_ep_device(device_index: int = 0) -> Any | None:
    """Return the registered NvTensorRTRTXExecutionProvider EP device if available."""
    return providers.tensorrt_rtx.find_tensorrt_rtx_ep_device(device_index=device_index)


# --- ONNX Runtime Execution Provider & Session Management ---


def is_openvino_available() -> bool:
    """Check if OpenVINOExecutionProvider is available in the current runtime environment."""
    return providers.openvino.is_openvino_available()


def find_openvino_ep_device(
    preferred_type: str = "GPU",
    preferred_ov_device: str | None = None,
) -> Any | None:
    """Find the OpenVINO EP device matching an exact ov_device or preferred device type."""
    return providers.openvino.find_openvino_ep_device(
        preferred_type=preferred_type,
        preferred_ov_device=preferred_ov_device,
    )


def is_webgpu_available() -> bool:
    """Check if WebGpuExecutionProvider is available in the current runtime environment."""
    return providers.webgpu.is_webgpu_available()


def find_webgpu_ep_device() -> Any | None:
    """Return the registered WebGpuExecutionProvider EP device if available."""
    return providers.webgpu.find_webgpu_ep_device()
