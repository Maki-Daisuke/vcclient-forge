"""Selective FP16 conversion and caching helpers for NVIDIA GPU execution providers."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import uuid
from collections.abc import Set as AbstractSet
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from vcclient.logger import logger

FP16_PATCH_VERSION = "v2"
_FP16_MAX = 65504.0

RVC_FP32_OPS: frozenset[str] = frozenset(
    {
        "LayerNormalization",
        "InstanceNormalization",
        "GroupNormalization",
        "BatchNormalization",
        "Softmax",
        "Exp",
        "Log",
        "Pow",
        "Sqrt",
        "ReduceMean",
        "Div",
        "Sin",
        "Cos",
        "CumSum",
        "Resize",
        "RandomNormalLike",
        "RandomUniformLike",
        "GRU",
        "LSTM",
        "STFT",
        "IsNaN",
        "Clip",
        "Where",
        "Round",
        "If",
        "Loop",
        "Scan",
    }
)

_NON_FLOAT_COMPUTE_OPS: frozenset[str] = frozenset(
    {
        "Shape",
        "Size",
        "NonZero",
        "Range",
        "ArgMax",
        "ArgMin",
        "Equal",
        "Less",
        "Greater",
        "LessOrEqual",
        "GreaterOrEqual",
        "Not",
        "And",
        "Or",
        "IsNaN",
        "Constant",
        "Cast",
        "If",
        "Loop",
        "Scan",
    }
)


def _collect_referenced_names(graph: onnx.GraphProto, needed: set[str]) -> None:
    for out in graph.output:
        if out.name:
            needed.add(out.name)
    for node in graph.node:
        for inp_name in node.input:
            if inp_name:
                needed.add(inp_name)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _collect_referenced_names(attr.g, needed)


def _prune_unused_initializers(graph: onnx.GraphProto) -> int:
    needed: set[str] = set()
    _collect_referenced_names(graph, needed)
    kept = [init for init in graph.initializer if init.name in needed]
    removed = len(graph.initializer) - len(kept)
    if removed > 0:
        del graph.initializer[:]
        graph.initializer.extend(kept)
    return removed


def _has_subgraph_attr(node: onnx.NodeProto) -> bool:
    return any(attr.type == onnx.AttributeProto.GRAPH for attr in node.attribute)


def convert_graph_selective_fp16(
    model: onnx.ModelProto,
    *,
    fp32_op_types: AbstractSet[str],
    fp32_name_substrings: tuple[str, ...] = (),
    include_prefixes: tuple[str, ...] | None = None,
) -> tuple[onnx.ModelProto, int]:
    """Convert eligible compute nodes and weights to FP16 while keeping graph I/O and blocklisted ops in FP32.

    Returns `(converted_model, converted_node_count)`. When zero nodes qualify, returns `(model, 0)`.
    """
    m = copy.deepcopy(model)
    m = shape_inference.infer_shapes(m)
    g = m.graph

    dtypes: dict[str, int] = {}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
            dtypes[vi.name] = int(vi.type.tensor_type.elem_type)

    init_map = {t.name: t for t in g.initializer}
    for t in g.initializer:
        dtypes[t.name] = int(t.data_type)

    for n in g.node:
        if n.op_type == "Constant" and n.output:
            for a in n.attribute:
                if a.name == "value" and a.HasField("t"):
                    dtypes[n.output[0]] = int(a.t.data_type)
                    break
        elif n.op_type == "Cast" and n.output:
            for a in n.attribute:
                if a.name == "to":
                    dtypes[n.output[0]] = int(a.i)
                    break
        elif n.op_type == "ConstantOfShape" and n.output:
            dt: int = int(TensorProto.FLOAT)
            for a in n.attribute:
                if a.name == "value" and a.HasField("t"):
                    dt = int(a.t.data_type)
                    break
            dtypes[n.output[0]] = dt

    skip_prop_ops = _NON_FLOAT_COMPUTE_OPS | {"ConstantOfShape", "RandomNormalLike", "RandomUniformLike"}
    changed = True
    while changed:
        changed = False
        for n in g.node:
            if n.op_type in skip_prop_ops or _has_subgraph_attr(n):
                continue
            inferred_dt: int | None
            if n.op_type == "Where" and len(n.input) == 3:
                inferred_dt = dtypes.get(n.input[1]) or dtypes.get(n.input[2])
            elif n.input:
                inferred_dt = dtypes.get(n.input[0])
            else:
                inferred_dt = None
            if inferred_dt is None:
                continue
            for out_name in n.output:
                if out_name and out_name not in dtypes:
                    dtypes[out_name] = inferred_dt
                    changed = True

    node_is_fp16: list[bool] = []
    converted_count = 0
    for n in g.node:
        nname = n.name or ""
        if (
            n.op_type in fp32_op_types
            or n.op_type in _NON_FLOAT_COMPUTE_OPS
            or _has_subgraph_attr(n)
            or (include_prefixes is not None and not any(nname.startswith(p) for p in include_prefixes))
            or any(sub in nname for sub in fp32_name_substrings)
        ):
            node_is_fp16.append(False)
            continue
        has_float = any(dtypes.get(x) == TensorProto.FLOAT for x in list(n.input) + list(n.output) if x)
        node_is_fp16.append(has_float)
        if has_float:
            converted_count += 1

    if converted_count == 0:
        return model, 0

    tensor_is_fp16: dict[str, bool] = {inp.name: False for inp in g.input if inp.name}
    for idx, n in enumerate(g.node):
        is16 = node_is_fp16[idx]
        for out_name in n.output:
            if out_name:
                tensor_is_fp16[out_name] = is16 and (dtypes.get(out_name) == TensorProto.FLOAT)

    new_nodes: list[onnx.NodeProto] = []
    fp16_inits_created: dict[str, str] = {}
    cast_to_fp16: dict[str, str] = {}
    cast_to_fp32: dict[str, str] = {}
    cast_counter = 0

    def _get_as(name: str, want_fp16: bool) -> str:
        nonlocal cast_counter
        if not name or dtypes.get(name) != TensorProto.FLOAT:
            return name
        if name in init_map:
            if not want_fp16:
                return name
            if name not in fp16_inits_created:
                arr = numpy_helper.to_array(init_map[name])
                arr16 = np.clip(arr, -_FP16_MAX, _FP16_MAX).astype(np.float16)
                t16_name = f"{name}__fp16"
                g.initializer.append(numpy_helper.from_array(arr16, name=t16_name))
                fp16_inits_created[name] = t16_name
            return fp16_inits_created[name]
        cur_fp16 = tensor_is_fp16.get(name, False)
        if cur_fp16 == want_fp16:
            return name
        if want_fp16:
            if name not in cast_to_fp16:
                cast_counter += 1
                out_c = f"__cast16_{cast_counter}"
                new_nodes.append(
                    helper.make_node("Cast", [name], [out_c], to=TensorProto.FLOAT16, name=f"__n_c16_{cast_counter}")
                )
                cast_to_fp16[name] = out_c
            return cast_to_fp16[name]
        if name not in cast_to_fp32:
            cast_counter += 1
            out_c = f"__cast32_{cast_counter}"
            new_nodes.append(
                helper.make_node("Cast", [name], [out_c], to=TensorProto.FLOAT, name=f"__n_c32_{cast_counter}")
            )
            cast_to_fp32[name] = out_c
        return cast_to_fp32[name]

    for idx, n in enumerate(g.node):
        is16 = node_is_fp16[idx]
        if n.op_type == "ConstantOfShape" and is16:
            for a in n.attribute:
                if a.name == "value" and a.HasField("t") and a.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(a.t)
                    arr16 = np.clip(arr, -_FP16_MAX, _FP16_MAX).astype(np.float16)
                    a.t.CopyFrom(numpy_helper.from_array(arr16, name=a.t.name))
        for i, inp_name in enumerate(n.input):
            if not inp_name or dtypes.get(inp_name) != TensorProto.FLOAT:
                continue
            n.input[i] = _get_as(inp_name, is16)
        new_nodes.append(n)

    for out in g.output:
        if dtypes.get(out.name) == TensorProto.FLOAT and tensor_is_fp16.get(out.name, False):
            tmp_name = f"{out.name}__fp16_out"
            for n in new_nodes:
                for i, o in enumerate(n.output):
                    if o == out.name:
                        n.output[i] = tmp_name
                for i, inp in enumerate(n.input):
                    if inp == out.name:
                        n.input[i] = tmp_name
            new_nodes.append(
                helper.make_node("Cast", [tmp_name], [out.name], to=TensorProto.FLOAT, name=f"__out_c32_{out.name}")
            )

    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    _prune_unused_initializers(g)
    onnx.checker.check_model(m)
    return m, converted_count


def convert_embedder_to_selective_fp16(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Convert HuBERT/ContentVec Transformer nodes to FP16 while keeping `feature_extractor` and `InstanceNorm` FP32."""
    has_feature_extractor = any("feature_extractor" in (n.name or "") for n in model.graph.node)
    has_matmul = any(n.op_type == "MatMul" for n in model.graph.node)
    if not (has_feature_extractor and has_matmul):
        return model, 0
    return convert_graph_selective_fp16(
        model,
        fp32_op_types={"InstanceNormalization"},
        fp32_name_substrings=("feature_extractor",),
    )


def convert_fcpe_to_selective_fp16(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Convert FCPE Conformer backbone nodes to FP16 while keeping STFT/Mel and pitch decode FP32.

    Targeting `/model/input_stack/`, `/model/net/`, and `/model/output_proj/` accelerates GPU
    execution (CUDA, TensorRT-RTX, OpenVINO, and DirectML) while preserving sub-0.1 cent median
    F0 parity against FP32.
    """
    backbone_prefixes = ("/model/input_stack/", "/model/net/", "/model/output_proj/")
    has_backbone_compute = any(
        n.op_type in ("Conv", "MatMul") and (n.name or "").startswith(backbone_prefixes) for n in model.graph.node
    )
    if not has_backbone_compute:
        return model, 0
    return convert_graph_selective_fp16(
        model,
        fp32_op_types=RVC_FP32_OPS,
        include_prefixes=backbone_prefixes,
    )


def convert_astraf0_to_selective_fp16(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Convert AstraF0 `PitchNetwork` backbone nodes to FP16 while keeping Mel STFT, RMSNorm (`/norm/`), and pitch decode FP32.

    Keeping `/norm/` in FP32 preserves the FP32 `eps` (~`1.19e-7`, an FP16 subnormal) and avoids an
    OpenVINO GPU static-shape fusion defect on `Add(FP16) -> Cast(FP32) -> Sqrt -> Div`.
    """
    backbone_prefixes = ("/network/",)
    has_backbone_compute = any(
        n.op_type in ("Conv", "ConvTranspose", "MatMul") and (n.name or "").startswith(backbone_prefixes)
        for n in model.graph.node
    )
    if not has_backbone_compute:
        return model, 0
    return convert_graph_selective_fp16(
        model,
        fp32_op_types=RVC_FP32_OPS,
        fp32_name_substrings=("/norm/",),
        include_prefixes=backbone_prefixes,
    )


def convert_rvc_to_selective_fp16(
    model: onnx.ModelProto,
    *,
    include_prefixes: tuple[str, ...] | None = None,
) -> tuple[onnx.ModelProto, int]:
    """Convert eligible RVC compute nodes to FP16 while keeping norms, softmax, `m_source`, conditioning convs, and RNG ops FP32.

    Speaker-conditioning 1x1 convolutions (`cond_layer`, `dec/cond`) stay in FP32 to avoid
    large output RMS inflation on OpenVINO GPU.
    """
    has_compute = any(n.op_type in ("Conv", "ConvTranspose", "MatMul") for n in model.graph.node)
    if not has_compute:
        return model, 0
    return convert_graph_selective_fp16(
        model,
        fp32_op_types=RVC_FP32_OPS,
        fp32_name_substrings=("m_source", "cond_layer", "dec/cond"),
        include_prefixes=include_prefixes,
    )


def _evict_embedder_fp16_cache_lru(cache_dir: Path, keep_path: Path, max_entries: int) -> None:
    if max_entries < 1 or not cache_dir.is_dir():
        return
    entries: list[tuple[int, Path]] = []
    for entry in cache_dir.glob("embedder_fp16_*.onnx"):
        if entry == keep_path:
            continue
        try:
            entries.append((int(entry.stat().st_mtime_ns), entry))
        except OSError:
            continue
    entries.sort(key=lambda item: item[0])
    while len(entries) >= max_entries:
        _, oldest = entries.pop(0)
        try:
            oldest.unlink(missing_ok=True)
            logger.debug("Evicted old TensorRT-RTX FP16 embedder cache: %s", oldest.name)
        except OSError:
            continue


def resolve_or_build_trt_rtx_embedder_payload(
    model_source: Path | str | bytes,
    *,
    cache_dir: Path,
    max_entries: int = 2,
) -> Path | str | bytes:
    """Return a cached selective-FP16 ONNX path for HuBERT/ContentVec embedders on TensorRT-RTX."""
    if isinstance(model_source, bytes):
        model = onnx.load_model_from_string(model_source)
        converted_model, converted_nodes = convert_embedder_to_selective_fp16(model)
        if converted_nodes == 0:
            return model_source
        return converted_model.SerializeToString()

    src_path = Path(model_source)
    if not src_path.is_file():
        return model_source

    st = src_path.stat()
    key_payload = [str(src_path.resolve()), int(st.st_size), int(st.st_mtime_ns), FP16_PATCH_VERSION]
    digest = hashlib.sha256(json.dumps(key_payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    cache_path = cache_dir / f"embedder_fp16_{digest}.onnx"

    if cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            os.utime(cache_path, None)
        except OSError:
            pass
        _evict_embedder_fp16_cache_lru(cache_dir, cache_path, max_entries=max_entries)
        logger.info("Reusing cached TensorRT-RTX FP16 embedder graph: %s", cache_path.name)
        return cache_path

    model = onnx.load(str(src_path), load_external_data=False)
    converted_model, converted_nodes = convert_embedder_to_selective_fp16(model)
    if converted_nodes == 0:
        return model_source

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_dir / f".{cache_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        onnx.save(converted_model, str(tmp_path))
        onnx.checker.check_model(str(tmp_path))
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    _evict_embedder_fp16_cache_lru(cache_dir, cache_path, max_entries=max_entries)
    logger.info(
        "Built and cached TensorRT-RTX FP16 embedder graph: %s (%d nodes converted)",
        cache_path.name,
        converted_nodes,
    )
    return cache_path


__all__ = [
    "FP16_PATCH_VERSION",
    "RVC_FP32_OPS",
    "convert_astraf0_to_selective_fp16",
    "convert_embedder_to_selective_fp16",
    "convert_fcpe_to_selective_fp16",
    "convert_graph_selective_fp16",
    "convert_rvc_to_selective_fp16",
    "resolve_or_build_trt_rtx_embedder_payload",
]
