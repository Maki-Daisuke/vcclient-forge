import json
from pathlib import Path
from typing import Any, cast

import onnxruntime

from vcclient.logger import logger

from .....exception import (
    ERROR_CODE_ESTIMATE_RVC_MODEL_FAILED,
    ERROR_CODE_RVC_INVALID_ONNX_MODEL,
    ERROR_CODE_RVC_INVALID_ONNX_MODEL_VERSION_VALUE,
    VCClientError,
)
from ....data_types.slot_manager_data_types import RVCSlotInfo
from ....voice_changer_const import EmbedderType, InferencerType
from ...embedder_metadata import VALID_EMBEDDERS, resolve_rvc_embedder


def estimate_rvc_model(model_path: Path) -> RVCSlotInfo:
    if not model_path.exists():
        raise VCClientError(ERROR_CODE_ESTIMATE_RVC_MODEL_FAILED, f"Model file not found: {model_path}")
    if model_path.suffix == ".onnx":
        return estimate_rvc_model_onnx(model_path)
    # .pth は推論対象外。PyTorch 推論は廃止済みで、.pth は import / 移行時に export_pth_to_onnx で ONNX 化してから渡す。
    logger.error("input file: %s", model_path)
    raise VCClientError(ERROR_CODE_ESTIMATE_RVC_MODEL_FAILED, f"input file: {model_path}")


def estimate_rvc_model_onnx(model_path: Path) -> RVCSlotInfo:
    tmp_onnx_session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    modelmeta = tmp_onnx_session.get_modelmeta()
    input_shapes = []
    for input_node in tmp_onnx_session.get_inputs():
        input_shapes.append(input_node.shape)
    output_shapes = []
    for output_node in tmp_onnx_session.get_outputs():
        output_shapes.append(output_node.shape)
    try:
        metadata = json.loads(modelmeta.custom_metadata_map["metadata"])
        logger.info("Trying to import onnx model: %s", metadata)
        logger.info("Input shapes: %s", input_shapes)
        logger.info("Output shapes: %s", output_shapes)
        if metadata["version"] == "3.0":
            return onnx_v3_x(metadata, model_path, input_shapes=input_shapes)
        else:
            return onnx_v2_x(metadata, model_path)
    except Exception as e:
        logger.error("Failed to load metadata: %s", e)
        raise VCClientError(ERROR_CODE_RVC_INVALID_ONNX_MODEL, f"Failed to load metadata: {e}")


def onnx_v3_x(
    metadata: dict[str, Any],
    model_path: Path,
    input_shapes: list[list[Any]] | None = None,
) -> RVCSlotInfo:
    if metadata["version"] == "3.0":
        version = "v3.0"
    else:
        logger.error("Invalid onnx model version: %s", metadata["version"])
        raise VCClientError(ERROR_CODE_RVC_INVALID_ONNX_MODEL_VERSION_VALUE, f"Invalid version: {metadata['version']}")

    is_f0 = True if metadata["f0"] == 1 else False
    inferencer_type: InferencerType = "onnxRVC" if metadata["f0"] == 1 else "onnxRVCNono"
    raw_embedder = metadata.get("embedder")
    if isinstance(raw_embedder, str) and raw_embedder in VALID_EMBEDDERS:
        embedder = cast(EmbedderType, raw_embedder)
    else:
        emb_channels = 256 if (input_shapes and len(input_shapes[0]) >= 3 and input_shapes[0][-1] == 256) else 768
        try:
            resolved = resolve_rvc_embedder(raw_embedder, emb_channels)
        except ValueError as exc:
            logger.error("Invalid embedder in v3.0 onnx model: %s (%s)", raw_embedder, exc)
            raise VCClientError(ERROR_CODE_RVC_INVALID_ONNX_MODEL, f"Invalid embedder: {raw_embedder}") from exc
        if resolved.fallback:
            logger.warning(
                "Unsupported embedder %r in v3.0 ONNX metadata; falling back to %s.",
                raw_embedder,
                resolved.embedder,
            )
        embedder = resolved.embedder

    return RVCSlotInfo(
        slot_index=-1,
        name="",
        icon_file=None,
        model_file=Path(model_path.name),
        index_file=None,
        is_onnx=True,
        inferencer_type=inferencer_type,
        sample_rate=metadata["samplingRate"],
        is_f0=is_f0,
        embedder=embedder,
        pitch_estimator="rmvpe",
        version=version,
        chunk_sec=0.5,
        pitch_shift=0,
        index_ratio=0,
    )


def onnx_v2_x(metadata: dict[str, Any], model_path: Path) -> RVCSlotInfo:
    raw_embedder = metadata["embedder"]
    emb_channels = metadata["embChannels"]
    try:
        resolved = resolve_rvc_embedder(raw_embedder, emb_channels)
        if (
            metadata["embOutputLayer"] != resolved.emb_output_layer
            or metadata["useFinalProj"] is not resolved.use_final_proj
        ):
            raise ValueError(
                f"Embedder layer/proj mismatch: layer={metadata['embOutputLayer']}, useFinalProj={metadata['useFinalProj']}"
            )
    except ValueError as exc:
        embedder_label = metadata.get("embedder") or metadata.get("embedder_name")
        logger.error("Invalid embedder: %s, emb_channels: %s (%s)", embedder_label, emb_channels, exc)
        raise VCClientError(
            ERROR_CODE_RVC_INVALID_ONNX_MODEL,
            f"Invalid embedder: {embedder_label}, emb_channels: {emb_channels}",
        ) from exc

    if resolved.fallback:
        logger.warning(
            "Unsupported embedder %r in ONNX metadata; falling back to %s.",
            raw_embedder,
            resolved.embedder,
        )
    logger.info("Trying to import onnx model ---------- embedder_legacy: %s", raw_embedder)

    version = "v1"
    if metadata["embChannels"] == 256:
        if metadata["version"] == "2.1":
            version = "v1.1"
        elif metadata["version"] == "2.3":
            version = "v1.3"
        else:
            version = "v1"
    elif metadata["embChannels"] == 768:
        if metadata["version"] == "2":
            version = "v2"
        elif metadata["version"] == "2.1":
            version = "v2.1"
        elif metadata["version"] == "2.2":
            version = "v2.2"

    inferencer_type: InferencerType = "onnxRVC" if metadata["f0"] == 1 else "onnxRVCNono"
    is_f0 = True if metadata["f0"] == 1 else False

    return RVCSlotInfo(
        slot_index=-1,
        name="",
        icon_file=None,
        model_file=Path(model_path.name),
        index_file=None,
        is_onnx=True,
        inferencer_type=inferencer_type,
        sample_rate=metadata["samplingRate"],
        is_f0=is_f0,
        embedder=resolved.embedder,
        pitch_estimator="rmvpe",
        version=version,
        chunk_sec=0.5,
        pitch_shift=0,
        index_ratio=0,
    )
