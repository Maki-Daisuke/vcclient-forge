from __future__ import annotations

from .providers.cuda import setup_cuda_runtime
from .providers.directml import setup_directml_runtime
from .providers.mlx import setup_mlx_runtime
from .providers.openvino import setup_openvino_runtime
from .providers.tensorrt_rtx import setup_tensorrt_rtx_runtime
from .providers.webgpu import setup_webgpu_runtime

_initialized = False


def setup_runtime_env() -> None:
    """Setup platform-specific CUDA / TensorRT-RTX / DirectML / OpenVINO / MLX / WebGPU runtime environment transparently.

    Delegates hardware-specific initialization to dedicated provider modules:
    - providers.cuda: setup_cuda_runtime()
    - providers.tensorrt_rtx: setup_tensorrt_rtx_runtime()
    - providers.directml: setup_directml_runtime()
    - providers.openvino: setup_openvino_runtime()
    - providers.mlx: setup_mlx_runtime()
    - providers.webgpu: setup_webgpu_runtime()
    """
    global _initialized
    if _initialized:
        return
    _initialized = True

    setup_cuda_runtime()
    setup_tensorrt_rtx_runtime()
    setup_directml_runtime()
    setup_openvino_runtime()
    setup_mlx_runtime()
    setup_webgpu_runtime()
