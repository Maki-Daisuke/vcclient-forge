import json
from pathlib import Path
from typing import Any

import onnxruntime

from vcclient.logger import logger

from .....exception import (
    ERROR_CODE_ESTIMATE_RVC_MODEL_FAILED,
    ERROR_CODE_RVC_INVALID_ONNX_MODEL,
    ERROR_CODE_RVC_INVALID_ONNX_MODEL_VERSION_VALUE,
    VCClientError,
)
from ....data_types.slot_manager_data_types import RVCSlotInfo
from ....voice_changer_const import InferencerType
from ...embedder_metadata import infer_legacy_embedder_channels, resolve_rvc_embedder


def _extract_input_emb_channels(inputs: list[tuple[str, Any]] | None) -> int | None:
    if not inputs:
        return None
    target_node = next(((name, shape) for name, shape in inputs if name in ("feats", "phone")), None)
    if target_node is not None:
        name, shape = target_node
        if not isinstance(shape, list) or len(shape) != 3:
            logger.error("Invalid ONNX %s input shape: %s", name, shape)
            raise VCClientError(ERROR_CODE_RVC_INVALID_ONNX_MODEL, f"Invalid {name} input shape: {shape}")
        raw_channels = shape[-1]
    else:
        _, first_shape = inputs[0]
        if not isinstance(first_shape, list) or len(first_shape) < 3:
            return None
        if len(first_shape) != 3:
            logger.error("Invalid ONNX input shape: %s", first_shape)
            raise VCClientError(ERROR_CODE_RVC_INVALID_ONNX_MODEL, f"Invalid input shape: {first_shape}")
        raw_channels = first_shape[-1]

    if isinstance(raw_channels, int) and not isinstance(raw_channels, bool):
        if raw_channels not in (256, 768):
            logger.error("Unsupported ONNX feats input channels: %s", raw_channels)
            raise VCClientError(
                ERROR_CODE_RVC_INVALID_ONNX_MODEL,
                f"Unsupported feats input channels: {raw_channels}",
            )
        return raw_channels
    return None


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
    inputs = [(input_node.name, input_node.shape) for input_node in tmp_onnx_session.get_inputs()]
    input_shapes = [shape for _, shape in inputs]
    output_shapes = [output_node.shape for output_node in tmp_onnx_session.get_outputs()]
    try:
        metadata = json.loads(modelmeta.custom_metadata_map["metadata"])
        logger.info("Trying to import onnx model: %s", metadata)
        logger.info("Input shapes: %s", input_shapes)
        logger.info("Output shapes: %s", output_shapes)
        if metadata["version"] == "3.0":
            return onnx_v3_x(metadata, model_path, inputs=inputs)
        return onnx_v2_x(metadata, model_path, inputs=inputs)
    except VCClientError:
        raise
    except Exception as e:
        logger.error("Failed to load metadata: %s", e)
        raise VCClientError(ERROR_CODE_RVC_INVALID_ONNX_MODEL, f"Failed to load metadata: {e}")


def onnx_v3_x(
    metadata: dict[str, Any],
    model_path: Path,
    inputs: list[tuple[str, Any]] | None = None,
) -> RVCSlotInfo:
    if metadata["version"] == "3.0":
        version = "v3.0"
    else:
        logger.error("Invalid onnx model version: %s", metadata["version"])
        raise VCClientError(ERROR_CODE_RVC_INVALID_ONNX_MODEL_VERSION_VALUE, f"Invalid version: {metadata['version']}")

    is_f0 = True if metadata["f0"] == 1 else False
    inferencer_type: InferencerType = "onnxRVC" if metadata["f0"] == 1 else "onnxRVCNono"
    raw_embedder = metadata.get("embedder")
    input_channels = _extract_input_emb_channels(inputs)
    meta_channels: int | None = None
    if "embChannels" in metadata and metadata["embChannels"] is not None:
        raw_meta_channels = metadata["embChannels"]
        if (
            not isinstance(raw_meta_channels, int)
            or isinstance(raw_meta_channels, bool)
            or raw_meta_channels not in (256, 768)
        ):
            logger.error("Unsupported embChannels in v3.0 onnx metadata: %s", raw_meta_channels)
            raise VCClientError(
                ERROR_CODE_RVC_INVALID_ONNX_MODEL,
                f"Unsupported embChannels in metadata: {raw_meta_channels}",
            )
        meta_channels = raw_meta_channels
        if input_channels is not None and meta_channels != input_channels:
            logger.error(
                "ONNX embChannels mismatch in v3.0 metadata: meta=%s, graph input=%s",
                meta_channels,
                input_channels,
            )
            raise VCClientError(
                ERROR_CODE_RVC_INVALID_ONNX_MODEL,
                f"embChannels mismatch: metadata={meta_channels}, graph={input_channels}",
            )

    legacy_channels = infer_legacy_embedder_channels(raw_embedder)
    expected_channels = input_channels if input_channels is not None else meta_channels
    if expected_channels is not None and legacy_channels is not None and expected_channels != legacy_channels:
        logger.error(
            "Embedder channel mismatch in v3.0 onnx model: embedder=%s expects %s, model=%s",
            raw_embedder,
            legacy_channels,
            expected_channels,
        )
        raise VCClientError(ERROR_CODE_RVC_INVALID_ONNX_MODEL, f"Invalid embedder: {raw_embedder}")

    emb_channels = (
        input_channels
        if input_channels is not None
        else (meta_channels if meta_channels is not None else (legacy_channels if legacy_channels is not None else 768))
    )
    try:
        resolved = resolve_rvc_embedder(raw_embedder, emb_channels)
    except ValueError as exc:
        logger.error("Invalid embedder in v3.0 onnx model: %s (%s)", raw_embedder, exc)
        raise VCClientError(ERROR_CODE_RVC_INVALID_ONNX_MODEL, f"Invalid embedder: {raw_embedder}") from exc

    if resolved.fallback:
        logger.warning(
            "Unsupported embedder %r in v3.0 ONNX metadata; preserving identifier and falling back to %s at runtime.",
            raw_embedder,
            resolved.embedder,
        )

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
        embedder="auto",
        metadata_embedder=resolved.metadata_embedder,
        emb_channels=emb_channels,
        pitch_estimator="astraf0",
        version=version,
        chunk_sec=0.5,
        input_pitch_shift=0,
        pitch_shift=0,
        index_ratio=0,
        formant_shift=0.0,
    )


def onnx_v2_x(
    metadata: dict[str, Any],
    model_path: Path,
    inputs: list[tuple[str, Any]] | None = None,
) -> RVCSlotInfo:
    raw_embedder = metadata["embedder"]
    raw_meta_channels = metadata["embChannels"]
    if not isinstance(raw_meta_channels, int) or isinstance(raw_meta_channels, bool):
        logger.error("Invalid embChannels in v2.x onnx metadata: %s", raw_meta_channels)
        raise VCClientError(
            ERROR_CODE_RVC_INVALID_ONNX_MODEL,
            f"Invalid embChannels in metadata: {raw_meta_channels}",
        )
    meta_channels = raw_meta_channels
    input_channels = _extract_input_emb_channels(inputs)
    if input_channels is not None and meta_channels != input_channels:
        logger.error(
            "ONNX embChannels mismatch in metadata: meta=%s, graph input=%s",
            meta_channels,
            input_channels,
        )
        raise VCClientError(
            ERROR_CODE_RVC_INVALID_ONNX_MODEL,
            f"embChannels mismatch: metadata={meta_channels}, graph={input_channels}",
        )
    emb_channels = input_channels if input_channels is not None else meta_channels
    legacy_channels = infer_legacy_embedder_channels(raw_embedder)
    try:
        if legacy_channels is not None and legacy_channels != emb_channels:
            raise ValueError(f"Legacy embedder {raw_embedder!r} expects {legacy_channels} channels")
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
            "Unsupported embedder %r in ONNX metadata; preserving identifier and falling back to %s at runtime.",
            raw_embedder,
            resolved.embedder,
        )
    logger.info("Trying to import onnx model ---------- embedder_legacy: %s", raw_embedder)

    version = "v1"
    if emb_channels == 256:
        if metadata["version"] == "2.1":
            version = "v1.1"
        elif metadata["version"] == "2.3":
            version = "v1.3"
        else:
            version = "v1"
    elif emb_channels == 768:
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
        embedder="auto",
        metadata_embedder=resolved.metadata_embedder,
        emb_channels=emb_channels,
        pitch_estimator="astraf0",
        version=version,
        chunk_sec=0.5,
        input_pitch_shift=0,
        pitch_shift=0,
        index_ratio=0,
        formant_shift=0.0,
    )
