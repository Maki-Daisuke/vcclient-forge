"""In-memory ONNX graph patch utilities for CoreML accelerator compatibility on Apple Silicon."""

from __future__ import annotations

from pathlib import Path

import onnx

from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan
from vcclient.logger import logger

COREML_CONV_MEMORY_LIMIT = 16384


def calculate_target_feats_length(
    chunk_sec: float,
    extra_frame_sec: float = 0.34,
    *,
    max_formant_shift: float = 0.0,
) -> int:
    """Calculate the encoder feature frame length (`enc_frames`) produced by RVCPipeline._generate_inputs."""
    return calculate_rvc_trim_plan(
        chunk_sec=chunk_sec,
        extra_frame_sec=extra_frame_sec,
        max_formant_shift=max_formant_shift,
    ).enc_frames


def patch_rvc_model_for_coreml(
    model_source: Path | str | bytes,
    target_frames: int,
) -> bytes:
    """In-memory ONNX patch: set static input shapes for RVC model inputs to enable CoreML MLProgram execution."""
    if isinstance(model_source, bytes):
        m = onnx.load_model_from_string(model_source)
        model_name = "in-memory-model"
    else:
        path = Path(model_source)
        model_name = path.name
        m = onnx.load(str(path), load_external_data=False)

    for inp in m.graph.input:
        if inp.name in ("feats", "pitch", "pitchf"):
            for dim_idx, dim in enumerate(inp.type.tensor_type.shape.dim):
                if dim_idx == 0:
                    dim.dim_value = 1
                    dim.ClearField("dim_param")
                elif dim_idx == 1:
                    dim.dim_value = target_frames
                    dim.ClearField("dim_param")
        elif inp.name in ("p_len", "sid"):
            dim = inp.type.tensor_type.shape.dim[0]
            dim.dim_value = 1
            dim.ClearField("dim_param")

    logger.info(
        "Patched RVC model %s with static shape target_frames=%s for CoreML MLProgram", model_name, target_frames
    )
    return m.SerializeToString()
