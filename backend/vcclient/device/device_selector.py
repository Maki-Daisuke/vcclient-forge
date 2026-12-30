from __future__ import annotations

import gc
import math
import re
import time
from statistics import median
from typing import TYPE_CHECKING

import numpy as np

from vcclient.logger import logger

from .data_types import DeviceConfig
from .device_manager import get_device, get_device_catalog

if TYPE_CHECKING:
    from vcclient.voice_changer.data_types.data_types import VoiceChangerConfiguration
    from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
    from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline

PROBE_CHUNK_SEC: float = 0.20
FALLBACK_CHUNK_SEC: float = 0.50
BENCHMARK_ITERATIONS: int = 3


def select_recommended_chunk_sec(probe_elapsed_sec: float) -> float:
    """Map median 0.20s-chunk inference time (seconds) to a safe default chunk duration preset."""
    if probe_elapsed_sec <= 0.060:
        return 0.15
    if probe_elapsed_sec <= 0.080:
        return 0.20
    if probe_elapsed_sec <= 0.115:
        return 0.35
    return 0.50


def _get_configuration() -> VoiceChangerConfiguration:
    from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager

    return ConfigurationManager.get_instance().get_voice_changer_configuration()


def _get_probe_slot(preferred_model_id: str | None) -> RVCSlotInfo | None:
    from vcclient.voice_changer.model_catalog import get_probe_slot_info

    return get_probe_slot_info(preferred_model_id)


def _initial_device_candidates(devices: list[DeviceConfig]) -> list[DeviceConfig]:
    # Discrete GPUs outrank integrated ones; within a tier, OpenVINO's tuned kernels beat DirectML and generic Vulkan.
    gpu_rank = {"openvino": 0, "directml": 1, "webgpu": 2}

    def priority(device: DeviceConfig) -> tuple[int, int, int]:
        if device.provider == "tensorrt_rtx" and device.device_type == "GPU":
            return (0, 0, -device.device_index)
        if device.provider == "cuda" and device.device_type == "GPU":
            return (1, 0, -device.device_index)
        if device.provider == "mlx" and device.device_type == "GPU":
            return (2, 0, -device.device_index)
        if device.provider in gpu_rank and device.device_type == "GPU":
            index = -device.device_index
            if device.provider == "openvino":
                match = re.fullmatch(r"GPU\.(\d+)", str(device.metadata.get("ov_device", "")), re.IGNORECASE)
                index = -int(match.group(1)) if match else index
            elif device.provider == "webgpu":
                index = device.device_index
            return (3 if device.metadata.get("discrete") else 4, gpu_rank[device.provider], index)
        if device.provider == "cpu":
            return (5, 0, 0)
        return (6, 0, 0)

    return sorted((device for device in devices if priority(device)[0] < 6), key=priority)


def _verify_device_sessions(pipeline: RVCPipeline, device: DeviceConfig) -> None:
    expected_provider = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "tensorrt_rtx": "NvTensorRTRTXExecutionProvider",
        "mlx": "MLXExecutionProvider",
        "openvino": "OpenVINOExecutionProvider",
        "directml": "DmlExecutionProvider",
        "webgpu": "WebGpuExecutionProvider",
    }[device.provider]
    cpu_pitch_fallback = False
    if getattr(pipeline, "_boost_fused_runner", None) is None:
        pitch_type = getattr(pipeline, "pitch_estimator_type", None)
        if device.provider == "mlx" and pitch_type == "astraf0":
            cpu_pitch_fallback = True
        elif device.provider == "openvino" and device.device_type == "GPU" and pitch_type == "rmvpe":
            ov_dev = device.metadata.get("ov_device")
            if ov_dev:
                from .providers.openvino import supports_openvino_gpu_gru

                cpu_pitch_fallback = not supports_openvino_gpu_gru(str(ov_dev).upper())
    pitch_session = (
        getattr(getattr(pipeline, "pitch_estimator", None), "onnx_session", None) if cpu_pitch_fallback else None
    )
    sessions = pipeline.get_onnx_sessions()
    for session in sessions:
        providers = session.get_providers()
        if session is pitch_session:
            if providers != ["CPUExecutionProvider"]:
                raise RuntimeError(f"Expected CPUExecutionProvider, got {providers}")
        elif expected_provider not in providers:
            raise RuntimeError(f"Expected {expected_provider}, got {providers}")
        session.disable_fallback()


def _benchmark_pipeline_chunk_sec(
    pipeline: RVCPipeline,
    *,
    chunk_sec: float = PROBE_CHUNK_SEC,
    input_sample_rate: int = 16000,
) -> float:
    from vcclient.voice_changer.voice_changer_const import CROSSFADE_SEC

    sample_count = max(1, int(round(chunk_sec * input_sample_rate)))
    real_crossfade_sec = min(chunk_sec, CROSSFADE_SEC)
    t = np.arange(sample_count, dtype=np.float32) / float(input_sample_rate)
    dummy_audio = (0.1 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    durations: list[float] = []
    try:
        for _ in range(BENCHMARK_ITERATIONS):
            start = time.perf_counter()
            pipeline.run(dummy_audio, real_crossfade_sec=real_crossfade_sec)
            durations.append(time.perf_counter() - start)
    finally:
        pipeline.reset_buffers()

    median_sec = float(median(durations))
    recommended = select_recommended_chunk_sec(median_sec)
    logger.info(
        "Chunk benchmark completed (probe_chunk_sec=%.2f, median_ms=%.1f, recommended_chunk_sec=%.2f)",
        chunk_sec,
        median_sec * 1000.0,
        recommended,
    )
    return recommended


def _probe_first_working_device(conf: VoiceChangerConfiguration, slot: RVCSlotInfo) -> tuple[DeviceConfig, float]:
    """Test ranked compute devices against `slot` and return `(device, recommended_chunk_sec)`."""
    from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
    from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline

    probe_slot = slot.model_copy(update={"chunk_sec": PROBE_CHUNK_SEC}) if isinstance(slot, RVCSlotInfo) else slot
    for device in _initial_device_candidates(get_device_catalog()):
        conf.gpu_device_id_int = device.id
        print(f"Testing inference device: {device.name}", flush=True)
        pipeline: RVCPipeline | None = None
        try:
            pipeline = RVCPipeline(probe_slot, boost_mode=False)
            _verify_device_sessions(pipeline, device)
            pipeline.warmup()
            _verify_device_sessions(pipeline, device)
            recommended_chunk_sec = _benchmark_pipeline_chunk_sec(pipeline)
            return (device, recommended_chunk_sec)
        except Exception as e:
            logger.warning("Initial device test failed for %s: %s", device.canonical_id, e, exc_info=True)
            print(f"Inference device test failed: {device.name}", flush=True)
        # Collect only after leaving `except`: the live traceback keeps the failed pipeline's sessions alive,
        # and WebGPU cannot switch adapters while any session from the previous one remains.
        pipeline = None
        gc.collect()

    conf.gpu_device_id_int = 0
    raise RuntimeError("No inference device passed the initial pipeline test; see vcclient.log for details.")


def recommend_compute_device_and_chunk(slot: RVCSlotInfo | None = None) -> tuple[DeviceConfig, float]:
    """Probe available compute devices against a valid model and return `(device, recommended_chunk_sec)`."""
    conf = _get_configuration()
    target_slot = slot if slot is not None else _get_probe_slot(conf.model_id)
    if target_slot is None:
        raise LookupError("No valid RVC model is available for compute device auto-selection.")

    original_device_id = conf.gpu_device_id_int
    try:
        device, recommended_chunk_sec = _probe_first_working_device(conf, target_slot)
    finally:
        conf.gpu_device_id_int = original_device_id

    logger.info(
        "Recommended compute device selected: %s (recommended_chunk_sec=%.2f)",
        device.canonical_id,
        recommended_chunk_sec,
    )
    print(f"Inference device selected: {device.name} (recommended chunk: {recommended_chunk_sec:.2f}s)", flush=True)
    return (device, recommended_chunk_sec)


def recommend_compute_device() -> DeviceConfig:
    """Probe available compute devices against a valid model and return the recommended device without persisting."""
    return recommend_compute_device_and_chunk()[0]


def measure_recommended_chunk_sec_for_device(
    device: DeviceConfig | int,
    slot: RVCSlotInfo | None = None,
) -> float:
    """Measure and return the recommended chunk duration on a specific compute device."""
    from vcclient.voice_changer.data_types.slot_manager_data_types import RVCSlotInfo
    from vcclient.voice_changer.voice_change_manager.vc_pipelines.rvc_pipeline import RVCPipeline

    target_device = get_device(device) if isinstance(device, int) else device
    conf = _get_configuration()
    target_slot = slot if slot is not None else _get_probe_slot(conf.model_id)
    if target_slot is None:
        raise LookupError("No valid RVC model is available for chunk duration measurement.")

    probe_slot = (
        target_slot.model_copy(update={"chunk_sec": PROBE_CHUNK_SEC})
        if isinstance(target_slot, RVCSlotInfo)
        else target_slot
    )
    pipeline: RVCPipeline | None = None
    try:
        pipeline = RVCPipeline(probe_slot, device=target_device, boost_mode=False)
        _verify_device_sessions(pipeline, target_device)
        pipeline.warmup()
        _verify_device_sessions(pipeline, target_device)
        return _benchmark_pipeline_chunk_sec(pipeline)
    finally:
        pipeline = None
        gc.collect()
