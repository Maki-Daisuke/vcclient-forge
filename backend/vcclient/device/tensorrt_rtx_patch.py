"""ONNX graph patch and caching helpers for TensorRT-RTX RMVPE acceleration."""

from __future__ import annotations

import collections
import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from vcclient.logger import logger

TRT_RTX_RMVPE_PATCH_VERSION = "v1"
_RMVPE_MEL_LOG_OUT = "/rmvpe/mel_extractor/Log_output_0"


def _convert_rmvpe_resunet_to_fp16(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Convert the float ResU-Net subgraph between Mel Log output and GRU input to FP16.

    Keeps STFT/Mel extraction, integer Shape/Pad math, and BiGRU/decode stages in FP32/INT64.
    Returns `(model, converted_node_count)`.
    """
    gru_nodes = [nd for nd in model.graph.node if nd.op_type == "GRU"]
    if len(gru_nodes) != 1 or not gru_nodes[0].input or not gru_nodes[0].input[0]:
        return model, 0
    gru_in = gru_nodes[0].input[0]

    producers: dict[str, int] = {}
    consumers: dict[str, list[int]] = collections.defaultdict(list)
    for idx, nd in enumerate(model.graph.node):
        for out_name in nd.output:
            if out_name:
                producers[out_name] = idx
        for inp_name in nd.input:
            if inp_name:
                consumers[inp_name].append(idx)

    if _RMVPE_MEL_LOG_OUT not in producers or gru_in not in producers:
        return model, 0

    fwd: set[int] = set()
    queue = list(consumers[_RMVPE_MEL_LOG_OUT])
    while queue:
        cur = queue.pop()
        if cur in fwd:
            continue
        fwd.add(cur)
        if gru_in in model.graph.node[cur].output:
            continue
        for out_name in model.graph.node[cur].output:
            queue.extend(consumers[out_name])

    bwd: set[int] = set()
    queue = [producers[gru_in]]
    while queue:
        cur = queue.pop()
        if cur in bwd:
            continue
        bwd.add(cur)
        for inp_name in model.graph.node[cur].input:
            if inp_name != _RMVPE_MEL_LOG_OUT and inp_name in producers:
                queue.append(producers[inp_name])

    float_tensors = {_RMVPE_MEL_LOG_OUT}
    float_unet_idxs: set[int] = set()
    for idx in sorted(fwd & bwd):
        nd = model.graph.node[idx]
        if nd.op_type == "Shape":
            continue
        if any(inp_name in float_tensors for inp_name in nd.input):
            float_unet_idxs.add(idx)
            float_tensors.update(out_name for out_name in nd.output if out_name)

    if (
        not float_unet_idxs
        or producers[gru_in] not in float_unet_idxs
        or not any(model.graph.node[idx].op_type == "Conv" for idx in float_unet_idxs)
    ):
        return model, 0

    init_map = {init.name: init for init in model.graph.initializer}
    fp16_init_names: set[str] = set()
    mel_fp16 = f"{_RMVPE_MEL_LOG_OUT}_fp16"
    gru_in_fp16 = f"{gru_in}_fp16"
    rebuilt_nodes: list[onnx.NodeProto] = []
    cast_in_inserted = False

    for idx, nd in enumerate(model.graph.node):
        if idx not in float_unet_idxs:
            rebuilt_nodes.append(nd)
            continue

        if not cast_in_inserted:
            rebuilt_nodes.append(
                helper.make_node(
                    "Cast",
                    [_RMVPE_MEL_LOG_OUT],
                    [mel_fp16],
                    to=TensorProto.FLOAT16,
                    name="/rmvpe/cast_unet_fp16",
                )
            )
            cast_in_inserted = True

        if nd.op_type == "Cast":
            for attr in nd.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16
        elif nd.op_type == "Constant":
            for attr in nd.attribute:
                if attr.name == "value" and attr.HasField("t") and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr, name=attr.t.name))

        for i, inp_name in enumerate(nd.input):
            if inp_name == _RMVPE_MEL_LOG_OUT:
                nd.input[i] = mel_fp16
            elif inp_name in init_map and init_map[inp_name].data_type == TensorProto.FLOAT:
                fp16_init_names.add(inp_name)

        emitted_gru_in = False
        for i, out_name in enumerate(nd.output):
            if out_name == gru_in:
                nd.output[i] = gru_in_fp16
                emitted_gru_in = True

        rebuilt_nodes.append(nd)
        if emitted_gru_in:
            rebuilt_nodes.append(
                helper.make_node(
                    "Cast",
                    [gru_in_fp16],
                    [gru_in],
                    to=TensorProto.FLOAT,
                    name="/rmvpe/cast_unet_fp32",
                )
            )

    for init in model.graph.initializer:
        if init.name in fp16_init_names:
            arr = numpy_helper.to_array(init).astype(np.float16)
            init.data_type = TensorProto.FLOAT16
            init.raw_data = arr.tobytes()
            del init.float_data[:]

    del model.graph.node[:]
    model.graph.node.extend(rebuilt_nodes)
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model)
    return model, len(float_unet_idxs)


def patch_rmvpe_model_for_tensorrt_rtx(
    model_source: Path | str | bytes,
) -> bytes:
    """Convert RMVPE's ResU-Net subgraph to FP16 for TensorRT-RTX."""
    if isinstance(model_source, bytes):
        model = onnx.load_model_from_string(model_source)
    else:
        model = onnx.load(str(model_source), load_external_data=False)

    model, converted_nodes = _convert_rmvpe_resunet_to_fp16(model)
    if converted_nodes == 0:
        if isinstance(model_source, bytes):
            return model_source
        return Path(model_source).read_bytes()

    onnx.checker.check_model(model)
    return model.SerializeToString()


def _cleanup_stale_rmvpe_cache_files(cache_dir: Path, keep_path: Path) -> None:
    if not cache_dir.is_dir():
        return
    for entry in cache_dir.glob("rmvpe_unet_fp16_*.onnx"):
        if entry == keep_path:
            continue
        try:
            entry.unlink(missing_ok=True)
            logger.debug("Removed stale TensorRT-RTX RMVPE cache graph: %s", entry.name)
        except OSError:
            continue


def resolve_or_build_trt_rtx_rmvpe_payload(
    model_source: Path | str | bytes,
    *,
    cache_dir: Path,
) -> Path | str | bytes:
    """Return a cached dynamic FP16-ResUNet ONNX path for standard RMVPE execution on TensorRT-RTX."""
    if isinstance(model_source, bytes):
        model = onnx.load_model_from_string(model_source)
        model, converted_nodes = _convert_rmvpe_resunet_to_fp16(model)
        if converted_nodes == 0:
            return model_source
        onnx.checker.check_model(model)
        return model.SerializeToString()

    src_path = Path(model_source)
    if not src_path.is_file():
        return model_source

    st = src_path.stat()
    key_payload = [str(src_path.resolve()), int(st.st_size), int(st.st_mtime_ns), TRT_RTX_RMVPE_PATCH_VERSION]
    digest = hashlib.sha256(json.dumps(key_payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    base_cache_path = cache_dir / f"rmvpe_unet_fp16_{digest}.onnx"

    if not (base_cache_path.is_file() and base_cache_path.stat().st_size > 0):
        model = onnx.load(str(src_path), load_external_data=False)
        model, converted_nodes = _convert_rmvpe_resunet_to_fp16(model)
        if converted_nodes == 0:
            return model_source

        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_dir / f".{base_cache_path.name}.{uuid.uuid4().hex}.tmp"
        try:
            onnx.save(model, str(tmp_path))
            onnx.checker.check_model(str(tmp_path))
            os.replace(tmp_path, base_cache_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        _cleanup_stale_rmvpe_cache_files(cache_dir, base_cache_path)
        logger.info(
            "Built cached TensorRT-RTX FP16-ResUNet RMVPE graph: %s (%d nodes)",
            base_cache_path.name,
            converted_nodes,
        )

    return base_cache_path


__all__ = [
    "TRT_RTX_RMVPE_PATCH_VERSION",
    "patch_rmvpe_model_for_tensorrt_rtx",
    "resolve_or_build_trt_rtx_rmvpe_payload",
]
