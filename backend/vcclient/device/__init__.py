from __future__ import annotations

from . import providers
from .boost_index import (
    BOOST_INDEX_CACHE_MAX_ENTRIES,
    BoostIndexArtifact,
    BoostIndexSkipReason,
    compute_boost_index_budget_bytes,
    resolve_boost_index_for_device,
)
from .data_types import DeviceConfig
from .device_manager import (
    find_mlx_ep_device,
    find_openvino_ep_device,
    find_tensorrt_rtx_ep_device,
    find_webgpu_ep_device,
    format_compute_device_key,
    get_device,
    get_device_catalog,
    is_cuda_available,
    is_directml_available,
    is_mlx_available,
    is_openvino_available,
    is_tensorrt_rtx_available,
    is_webgpu_available,
    reconcile_persisted_compute_device,
    reload_device_catalog,
    resolve_device_by_key,
)
from .device_selector import (
    BENCHMARK_ITERATIONS,
    FALLBACK_CHUNK_SEC,
    PROBE_CHUNK_SEC,
    measure_recommended_chunk_sec_for_device,
    recommend_compute_device,
    recommend_compute_device_and_chunk,
    select_recommended_chunk_sec,
)
from .fp16_patch import (
    convert_astraf0_to_selective_fp16,
    convert_embedder_to_selective_fp16,
    convert_fcpe_to_selective_fp16,
    convert_rvc_to_selective_fp16,
    resolve_or_build_trt_rtx_embedder_payload,
)
from .openvino_patch import (
    patch_astraf0_model_for_openvino,
    patch_rmvpe_model_for_openvino,
    patch_rvc_model_for_openvino,
)
from .ort_runner import OrtSingleOutputRunner
from .providers.cpu import (
    CPU_EMBEDDER_QUANT_VERSION,
    CpuOnnxCacheDir,
    resolve_or_build_cpu_embedder_payload,
)
from .runtime_env import setup_runtime_env
from .rvc_boost import (
    BOOST_CACHE_MAX_ENTRIES,
    BoostFusedRunner,
    BoostOnnxCacheDir,
    compute_rmvpe_window_spec,
    rewrite_stft_nodes_to_conv1d,
    try_build_boost_fused_runner,
)
from .rvc_trim_patch import (
    FLOW_LEFT_RECEPTIVE_FIELD_FRAMES,
    RvcTrimPlan,
    calculate_rvc_trim_plan,
    patch_rvc_model_for_progressive_trim,
)
from .tensorrt_rtx_patch import patch_rmvpe_model_for_tensorrt_rtx

__all__ = [
    "BENCHMARK_ITERATIONS",
    "BOOST_CACHE_MAX_ENTRIES",
    "BOOST_INDEX_CACHE_MAX_ENTRIES",
    "CPU_EMBEDDER_QUANT_VERSION",
    "BoostFusedRunner",
    "BoostIndexArtifact",
    "BoostIndexSkipReason",
    "BoostOnnxCacheDir",
    "CpuOnnxCacheDir",
    "DeviceConfig",
    "FALLBACK_CHUNK_SEC",
    "FLOW_LEFT_RECEPTIVE_FIELD_FRAMES",
    "OrtSingleOutputRunner",
    "PROBE_CHUNK_SEC",
    "RvcTrimPlan",
    "calculate_rvc_trim_plan",
    "compute_boost_index_budget_bytes",
    "compute_rmvpe_window_spec",
    "convert_astraf0_to_selective_fp16",
    "convert_embedder_to_selective_fp16",
    "convert_fcpe_to_selective_fp16",
    "convert_rvc_to_selective_fp16",
    "find_mlx_ep_device",
    "find_openvino_ep_device",
    "find_tensorrt_rtx_ep_device",
    "find_webgpu_ep_device",
    "format_compute_device_key",
    "get_device",
    "get_device_catalog",
    "is_cuda_available",
    "is_directml_available",
    "is_mlx_available",
    "is_openvino_available",
    "is_tensorrt_rtx_available",
    "is_webgpu_available",
    "measure_recommended_chunk_sec_for_device",
    "patch_astraf0_model_for_openvino",
    "patch_rmvpe_model_for_openvino",
    "patch_rmvpe_model_for_tensorrt_rtx",
    "patch_rvc_model_for_openvino",
    "patch_rvc_model_for_progressive_trim",
    "providers",
    "recommend_compute_device",
    "recommend_compute_device_and_chunk",
    "reconcile_persisted_compute_device",
    "reload_device_catalog",
    "resolve_boost_index_for_device",
    "resolve_device_by_key",
    "resolve_or_build_cpu_embedder_payload",
    "resolve_or_build_trt_rtx_embedder_payload",
    "rewrite_stft_nodes_to_conv1d",
    "select_recommended_chunk_sec",
    "setup_runtime_env",
    "try_build_boost_fused_runner",
]
