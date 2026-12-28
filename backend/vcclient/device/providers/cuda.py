from __future__ import annotations

import ctypes
import ctypes.util
import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnxruntime

from vcclient.logger import logger
from vcclient.voice_changer.data_types.data_types import GPUInfo

from .util import configure_single_thread_boost_session_options, parse_vram_string

if TYPE_CHECKING:
    from ..data_types import DeviceConfig

_cuda_runtime_initialized = False
_CUDA_MEMCPY_DEVICE_TO_HOST = 2
_CUDA_MEMCPY_DEVICE_TO_DEVICE = 3
_cudart_memcpy_d2h_resolved = False
_cudart_memcpy_d2h_fn: Callable[[int, int, int], None] | None = None
_cudart_memcpy_d2d_resolved = False
_cudart_memcpy_d2d_fn: Callable[[int, int, int], None] | None = None


def _collect_cudart_candidates(subdir: str, pattern: str, fallback_names: tuple[str, ...]) -> list[str]:
    candidates: list[str] = []
    for pkg in ("nvidia.cu13", "nvidia.cuda_runtime"):
        try:
            spec = importlib.util.find_spec(pkg)
        except Exception:
            spec = None
        if not spec or not spec.submodule_search_locations:
            continue
        for search_loc in spec.submodule_search_locations:
            root = Path(search_loc) / subdir
            if not root.is_dir():
                continue
            for match in sorted(root.rglob(pattern)):
                if match.is_file():
                    candidates.append(str(match))

    candidates.extend(fallback_names)
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    return candidates


def _iter_cudart_candidates() -> list[str]:
    """Return candidate paths/names for the CUDA runtime shared library."""
    if sys.platform == "win32":
        return _collect_cudart_candidates("bin", "cudart64_*.dll", ("cudart64_13.dll", "cudart64_12.dll"))
    if sys.platform == "linux":
        return _collect_cudart_candidates(
            "lib", "libcudart.so*", ("libcudart.so.13", "libcudart.so.12", "libcudart.so")
        )
    return []


def get_cudart_memcpy_d2h() -> Callable[[int, int, int], None] | None:
    """Return a cached `cudaMemcpy(dst, src, nbytes, D2H)` callable, or `None` if unavailable."""
    global _cudart_memcpy_d2h_resolved, _cudart_memcpy_d2h_fn
    if _cudart_memcpy_d2h_resolved:
        return _cudart_memcpy_d2h_fn

    setup_cuda_runtime()
    _cudart_memcpy_d2h_resolved = True
    for candidate in _iter_cudart_candidates():
        try:
            lib = ctypes.CDLL(candidate)
            func = lib.cudaMemcpy
            func.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            func.restype = ctypes.c_int

            def _memcpy_d2h(dst_ptr: int, src_ptr: int, nbytes: int, _func: Any = func) -> None:
                rc = int(_func(dst_ptr, src_ptr, nbytes, _CUDA_MEMCPY_DEVICE_TO_HOST))
                if rc != 0:
                    raise RuntimeError(f"cudaMemcpy(DeviceToHost) failed with cudaError_t={rc}")

            _cudart_memcpy_d2h_fn = _memcpy_d2h
            logger.debug("Loaded cudart cudaMemcpy D2H helper from %s", candidate)
            return _cudart_memcpy_d2h_fn
        except OSError, AttributeError:
            continue

    logger.debug("cudart shared library not found; Boost CUDA Graph runner will use OrtValue.numpy() for D2H copy.")
    return None


def get_cudart_memcpy_d2d() -> Callable[[int, int, int], None] | None:
    """Return a cached `cudaMemcpy(dst, src, nbytes, D2D)` callable, or `None` if unavailable."""
    global _cudart_memcpy_d2d_resolved, _cudart_memcpy_d2d_fn
    if _cudart_memcpy_d2d_resolved:
        return _cudart_memcpy_d2d_fn

    setup_cuda_runtime()
    _cudart_memcpy_d2d_resolved = True
    for candidate in _iter_cudart_candidates():
        try:
            lib = ctypes.CDLL(candidate)
            func = lib.cudaMemcpy
            func.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            func.restype = ctypes.c_int

            def _memcpy_d2d(dst_ptr: int, src_ptr: int, nbytes: int, _func: Any = func) -> None:
                rc = int(_func(dst_ptr, src_ptr, nbytes, _CUDA_MEMCPY_DEVICE_TO_DEVICE))
                if rc != 0:
                    raise RuntimeError(f"cudaMemcpy(DeviceToDevice) failed with cudaError_t={rc}")

            _cudart_memcpy_d2d_fn = _memcpy_d2d
            logger.debug("Loaded cudart cudaMemcpy D2D helper from %s", candidate)
            return _cudart_memcpy_d2d_fn
        except OSError, AttributeError:
            continue

    logger.debug("cudart shared library not found; Boost TRT-RTX runner will copy pitchf history via host.")
    return None


def setup_cuda_runtime() -> None:
    """Setup platform-specific CUDA / cuDNN runtime environment and register plugins."""
    global _cuda_runtime_initialized
    if _cuda_runtime_initialized:
        return
    _cuda_runtime_initialized = True

    if sys.platform == "win32":
        # 1. PyTorch's bundled lib (without importing torch in the pure-ONNX server process)
        try:
            spec = importlib.util.find_spec("torch")
            if spec and spec.submodule_search_locations:
                torch_lib = Path(list(spec.submodule_search_locations)[0]) / "lib"
                if torch_lib.exists():
                    os.add_dll_directory(str(torch_lib))
                    os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

        # 2. nvidia-* pip packages (for pure-ONNX mode with CPU PyTorch)
        nvidia_pkgs = [
            "nvidia.cublas",
            "nvidia.cudnn",
            "nvidia.cuda_runtime",
            "nvidia.cufft",
            "nvidia.curand",
            "nvidia.cu13",
        ]
        for pkg in nvidia_pkgs:
            try:
                spec = importlib.util.find_spec(pkg)
                if spec and spec.submodule_search_locations:
                    loc = Path(list(spec.submodule_search_locations)[0])
                    bin_dir = loc / "bin"
                    if bin_dir.exists():
                        os.add_dll_directory(str(bin_dir))
                        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
                        for arch_dir in bin_dir.iterdir():
                            if arch_dir.is_dir():
                                os.add_dll_directory(str(arch_dir))
                                os.environ["PATH"] = str(arch_dir) + os.pathsep + os.environ.get("PATH", "")
            except Exception:
                pass

        try:
            if hasattr(onnxruntime, "preload_dlls") and getattr(onnxruntime, "cuda_version", None):
                onnxruntime.preload_dlls(directory="")
        except Exception:
            pass
    elif sys.platform == "linux":
        nvidia_pkgs = [
            "nvidia.cublas",
            "nvidia.cudnn",
            "nvidia.cuda_runtime",
            "nvidia.cufft",
            "nvidia.curand",
            "nvidia.cu13",
        ]
        lib_dirs: list[str] = []
        for pkg in nvidia_pkgs:
            try:
                spec = importlib.util.find_spec(pkg)
                if spec and spec.submodule_search_locations:
                    for search_loc in spec.submodule_search_locations:
                        lib_dir = Path(search_loc) / "lib"
                        if lib_dir.is_dir():
                            lib_dirs.append(str(lib_dir))
            except Exception:
                pass
        if lib_dirs:
            existing = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + ([existing] if existing else []))

        try:
            if hasattr(onnxruntime, "preload_dlls") and getattr(onnxruntime, "cuda_version", None):
                onnxruntime.preload_dlls(directory="")
        except Exception:
            pass

    # 3. CUDA Execution Provider Plugin registration (Windows & Linux)
    try:
        if hasattr(onnxruntime, "register_execution_provider_library"):
            capi_dir = Path(onnxruntime.__file__).parent / "capi"
            cuda_lib_name = (
                "onnxruntime_providers_cuda.dll" if sys.platform == "win32" else "libonnxruntime_providers_cuda.so"
            )
            cuda_lib_path = capi_dir / cuda_lib_name
            if cuda_lib_path.exists():
                onnxruntime.register_execution_provider_library("CUDAExecutionProvider", str(cuda_lib_path))
    except Exception as e:
        logger.debug("Failed to register CUDA EP library: %s", e)


def is_cuda_available() -> bool:
    """Check if CUDAExecutionProvider is available in the current runtime environment."""
    setup_cuda_runtime()
    available = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return True
    if hasattr(onnxruntime, "get_ep_devices"):
        try:
            for d in onnxruntime.get_ep_devices():
                if getattr(d, "ep_name", "") == "CUDAExecutionProvider":
                    return True
        except Exception:
            pass
    return False


def detect_nvidia_gpus() -> list[GPUInfo]:
    """Detect available NVIDIA GPUs via ONNX Runtime CUDA EP (falling back to nvidia-smi)."""
    if not is_cuda_available():
        return []

    gpu_list: list[GPUInfo] = []

    # 1. Native ONNX Runtime EP discovery
    if hasattr(onnxruntime, "get_ep_devices"):
        try:
            for d in onnxruntime.get_ep_devices():
                if getattr(d, "ep_name", "") == "CUDAExecutionProvider":
                    dev = getattr(d, "device", None)
                    meta = getattr(dev, "metadata", {}) if dev is not None else {}
                    raw_name = meta.get("Description") or "NVIDIA GPU"
                    name = raw_name if raw_name.startswith("[CUDA]") else f"[CUDA] {raw_name}"
                    # CUDA EP expects a 0-based CUDA device ordinal, not the Windows DXGI adapter number.
                    cuda_idx = len(gpu_list)
                    vram = parse_vram_string(meta.get("DxgiVideoMemory"))
                    gpu_list.append(
                        GPUInfo(
                            name=name,
                            device_id=str(cuda_idx),
                            adapter_ram=vram,
                            device_id_int=cuda_idx,
                        )
                    )
            if gpu_list:
                return gpu_list
        except Exception as e:
            logger.debug("Native CUDA EP device detection failed: %s", e)

    # 2. Fallback via nvidia-smi
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=5,
        )
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    idx = int(parts[0])
                except ValueError, TypeError:
                    continue
                raw_name = parts[1]
                name = raw_name if raw_name.startswith("[CUDA]") else f"[CUDA] {raw_name}"
                try:
                    vram_mb = int(parts[2])
                    vram_bytes = vram_mb * 1024 * 1024
                except ValueError, TypeError:
                    vram_bytes = 0
                gpu_list.append(
                    GPUInfo(
                        name=name,
                        device_id=str(idx),
                        adapter_ram=vram_bytes,
                        device_id_int=idx,
                    )
                )
    except Exception as e:
        logger.debug("NVIDIA GPU detection skipped: %s", e)
    return gpu_list


def configure_cuda_session_options(
    so: onnxruntime.SessionOptions,
    *,
    patch_type: str | None = None,
) -> None:
    """Configure SessionOptions for CUDAExecutionProvider."""
    if patch_type == "rvc_boost_fused":
        configure_single_thread_boost_session_options(so)


def resolve_cuda_device_provider(
    device: DeviceConfig,
    *,
    enable_cuda_graph: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Resolve CUDAExecutionProvider options for a typed DeviceConfig."""
    import onnxruntime as ort

    if "CUDAExecutionProvider" in ort.get_available_providers():
        # Pad 3D Conv1D tensors as [N, C, 1, L] (matching PyTorch's cuDNN Conv1d layout) rather than
        # ORT's default [N, C, L, 1], avoiding severe TF32 + InstanceNorm accuracy drift on ContentVec.
        options: dict[str, Any] = {"device_id": device.device_index, "cudnn_conv1d_pad_to_nc1d": 1}
        if enable_cuda_graph:
            options["enable_cuda_graph"] = 1
        return (
            ["CUDAExecutionProvider"],
            [options],
        )
    return device._fallback_to_cpu("CUDAExecutionProvider")
