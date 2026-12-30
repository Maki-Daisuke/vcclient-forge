from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnxruntime

from vcclient.logger import logger

from .cuda import setup_cuda_runtime
from .util import configure_single_thread_boost_session_options, parse_vram_string

if TYPE_CHECKING:
    from ..data_types import DeviceConfig

TENSORRT_RTX_EP_NAME = "NvTensorRTRTXExecutionProvider"
TensorrtRtxCacheDir = Path(tempfile.gettempdir()) / "vcclient" / "tensorrt_rtx_cache"

_tensorrt_rtx_runtime_initialized = False


def _get_tensorrt_rtx_ep_module() -> Any | None:
    try:
        import onnxruntime_ep_nv_tensorrt_rtx as ep

        return ep
    except ImportError:
        return None
    except Exception as e:
        logger.debug("Failed to import onnxruntime_ep_nv_tensorrt_rtx: %s", e)
        return None


def setup_tensorrt_rtx_runtime() -> None:
    """Register NvTensorRTRTXExecutionProvider plugin and runtime library directories."""
    global _tensorrt_rtx_runtime_initialized
    if _tensorrt_rtx_runtime_initialized:
        return
    _tensorrt_rtx_runtime_initialized = True

    setup_cuda_runtime()

    ep = _get_tensorrt_rtx_ep_module()
    if ep is None:
        return

    try:
        lib_path = Path(ep.get_library_path())
        if sys.platform == "win32" and lib_path.parent.is_dir():
            os.add_dll_directory(str(lib_path.parent))
            os.environ["PATH"] = str(lib_path.parent) + os.pathsep + os.environ.get("PATH", "")

        ep_name = ep.get_ep_name()
        if hasattr(onnxruntime, "register_execution_provider_library") and lib_path.is_file():
            onnxruntime.register_execution_provider_library(ep_name, str(lib_path))
    except Exception as e:
        logger.debug("Failed to register TensorRT-RTX EP library: %s", e)


def find_tensorrt_rtx_ep_devices() -> list[Any]:
    """Return all registered NvTensorRTRTXExecutionProvider OrtEpDevice entries."""
    setup_tensorrt_rtx_runtime()
    if not hasattr(onnxruntime, "get_ep_devices"):
        return []
    try:
        return [d for d in onnxruntime.get_ep_devices() if getattr(d, "ep_name", "") == TENSORRT_RTX_EP_NAME]
    except Exception as e:
        logger.debug("Failed to inspect TensorRT-RTX ep_devices: %s", e)
        return []


def find_tensorrt_rtx_ep_device(device_index: int = 0) -> Any | None:
    """Locate the NvTensorRTRTXExecutionProvider OrtEpDevice for the given index."""
    devices = find_tensorrt_rtx_ep_devices()
    if not devices:
        return None
    if 0 <= device_index < len(devices):
        return devices[device_index]
    return devices[0]


def is_tensorrt_rtx_available() -> bool:
    """Check if NvTensorRTRTXExecutionProvider is available with at least one supported GPU."""
    return len(find_tensorrt_rtx_ep_devices()) > 0


def detect_tensorrt_rtx_devices() -> list[DeviceConfig]:
    """Detect GPUs supported by NvTensorRTRTXExecutionProvider."""
    from ..data_types import DeviceConfig

    ep_devices = find_tensorrt_rtx_ep_devices()
    devices: list[DeviceConfig] = []
    for idx, ep_dev in enumerate(ep_devices):
        dev = getattr(ep_dev, "device", None)
        meta = getattr(dev, "metadata", {}) if dev is not None else {}
        ep_meta = getattr(ep_dev, "ep_metadata", {}) or {}
        raw_name = meta.get("Description") or "NVIDIA RTX GPU"
        name = raw_name if raw_name.startswith("[TensorRT-RTX]") else f"[TensorRT-RTX] {raw_name}"
        vram = parse_vram_string(meta.get("DxgiVideoMemory"))
        device_metadata: dict[str, Any] = {}
        if meta.get("Discrete") is not None:
            device_metadata["discrete"] = meta.get("Discrete") == "1"
        if ep_meta.get("target_architecture"):
            device_metadata["target_architecture"] = ep_meta["target_architecture"]
        devices.append(
            DeviceConfig(
                id=0,
                canonical_id=f"tensorrt_rtx:{idx}",
                provider="tensorrt_rtx",
                device_index=idx,
                device_type="GPU",
                name=name,
                adapter_ram=vram,
                metadata=device_metadata,
            )
        )
    return devices


def _get_tensorrt_rtx_cache_dir() -> str | None:
    """Ensure TensorRT-RTX runtime cache directory exists and return its resolved path."""
    try:
        TensorrtRtxCacheDir.mkdir(parents=True, exist_ok=True)
        return str(TensorrtRtxCacheDir.resolve())
    except Exception as e:
        logger.debug("Failed to prepare TensorRT-RTX cache_dir: %s", e)
        return None


def prepare_tensorrt_rtx_model(
    model_payload: str | bytes | Path,
    patch_type: str | None = None,
) -> tuple[str | bytes | Path, str | None]:
    """Prepare standard RMVPE and embedder graphs for TensorRT-RTX (selective FP16)."""
    if not is_tensorrt_rtx_available():
        return model_payload, patch_type

    cache_dir_str = _get_tensorrt_rtx_cache_dir()
    cache_dir = Path(cache_dir_str) if cache_dir_str is not None else TensorrtRtxCacheDir

    if patch_type == "embedder":
        from ..fp16_patch import resolve_or_build_trt_rtx_embedder_payload

        patched_payload = resolve_or_build_trt_rtx_embedder_payload(model_payload, cache_dir=cache_dir)
        return patched_payload, "embedder"

    if patch_type != "rmvpe":
        return model_payload, patch_type

    from ..tensorrt_rtx_patch import resolve_or_build_trt_rtx_rmvpe_payload

    patched_payload = resolve_or_build_trt_rtx_rmvpe_payload(model_payload, cache_dir=cache_dir)
    return patched_payload, "rmvpe"


def _build_tensorrt_rtx_provider_options(
    patch_type: str | None = None,
) -> dict[str, str]:
    """Build NvTensorRTRTXExecutionProvider options for the given model role."""
    opts: dict[str, str] = {
        "enable_cuda_graph": "1",
    }
    cache_dir_str = _get_tensorrt_rtx_cache_dir()
    if cache_dir_str:
        opts["nv_runtime_cache_path"] = cache_dir_str

    if patch_type == "embedder":
        # ContentVec spatial conv layers and long chunks (>2s / 32767 samples) require explicit shape bounds.
        opts["nv_profile_min_shapes"] = "audio:1x1600"
        opts["nv_profile_opt_shapes"] = "audio:1x32000"
        opts["nv_profile_max_shapes"] = "audio:1x160000"
    elif patch_type == "rmvpe":
        # Sample-rate inputs can exceed TensorRT-RTX's default 32767 auto-profile cap on larger chunks/extra buffers.
        opts["nv_profile_min_shapes"] = "waveform:1x1600,threshold:1"
        opts["nv_profile_opt_shapes"] = "waveform:1x15200,threshold:1"
        opts["nv_profile_max_shapes"] = "waveform:1x163680,threshold:1"
    elif patch_type == "fcpe":
        opts["nv_profile_min_shapes"] = "audio:1x3200x1"
        opts["nv_profile_opt_shapes"] = "audio:1x16000x1"
        opts["nv_profile_max_shapes"] = "audio:1x160000x1"
    elif patch_type == "astraf0":
        opts["nv_profile_min_shapes"] = "waveform:1x1600"
        opts["nv_profile_opt_shapes"] = "waveform:1x16000"
        opts["nv_profile_max_shapes"] = "waveform:1x160000"

    return opts


def configure_tensorrt_rtx_session_options(
    so: onnxruntime.SessionOptions,
    device: DeviceConfig,
    *,
    patch_type: str | None = None,
) -> None:
    """Configure SessionOptions with NvTensorRTRTXExecutionProvider and dynamic shape profiles."""
    if not (hasattr(onnxruntime, "get_ep_devices") and hasattr(so, "add_provider_for_devices")):
        return

    ep_dev = find_tensorrt_rtx_ep_device(device.device_index)
    if ep_dev is None:
        return

    if patch_type == "rvc_boost_fused":
        configure_single_thread_boost_session_options(so)

    opts = _build_tensorrt_rtx_provider_options(patch_type=patch_type)
    so.add_provider_for_devices([ep_dev], opts)
    logger.info(
        "Bound TensorRT-RTX EP device: %s (index=%d, patch_type=%s)",
        device.name,
        device.device_index,
        patch_type,
    )


__all__ = [
    "TENSORRT_RTX_EP_NAME",
    "TensorrtRtxCacheDir",
    "configure_tensorrt_rtx_session_options",
    "detect_tensorrt_rtx_devices",
    "find_tensorrt_rtx_ep_device",
    "find_tensorrt_rtx_ep_devices",
    "is_tensorrt_rtx_available",
    "prepare_tensorrt_rtx_model",
    "setup_tensorrt_rtx_runtime",
]
