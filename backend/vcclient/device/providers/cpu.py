from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper

from vcclient.logger import logger

MAX_CPU_INTRA_OP_THREADS = 8
CpuOnnxCacheDir = Path(tempfile.gettempdir()) / "vcclient" / "cpu_onnx_cache"
CPU_EMBEDDER_QUANT_VERSION = "v2"
CPU_EMBEDDER_CACHE_MAX_ENTRIES = 2


def get_default_cpu_intra_op_num_threads() -> int:
    """Return default intra-op thread count for CPUExecutionProvider sessions.

    Capped at `MAX_CPU_INTRA_OP_THREADS` (`8`), where RVC's `batch=1` fine-grained operator
    parallelism saturates and client CPU single-L3 / P-core clusters peak.
    """
    return max(1, min(MAX_CPU_INTRA_OP_THREADS, (os.cpu_count() or 2) // 2))


def configure_cpu_session_options(so: onnxruntime.SessionOptions) -> None:
    """Configure SessionOptions tuned for CPU inference."""
    so.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = get_default_cpu_intra_op_num_threads()
    so.add_session_config_entry("session.intra_op.allow_spinning", "1")
    # Release idle workers before the next stage or audio chunk runs.
    so.add_session_config_entry("session.force_spinning_stop", "1")


def resolve_cpu_provider() -> tuple[list[str], list[dict[str, Any]]]:
    """Return default CPUExecutionProvider configuration."""
    return ["CPUExecutionProvider"], [{}]


def _is_quantizable_hubert_embedder(model: onnx.ModelProto) -> bool:
    default_opset = max((op.version for op in model.opset_import if op.domain in ("", "ai.onnx")), default=0)
    if default_opset < 11:
        return False
    has_feature_extractor = any("feature_extractor" in (n.name or "") for n in model.graph.node)
    if not has_feature_extractor:
        return False
    init_map = {init.name: init for init in model.graph.initializer}
    return any(
        n.op_type == "MatMul"
        and len(n.input) == 2
        and (b_init := init_map.get(n.input[1])) is not None
        and b_init.data_type == TensorProto.FLOAT
        and len(b_init.dims) >= 2
        for n in model.graph.node
    )


def _quantize_matmul_per_channel_quint8(model: onnx.ModelProto) -> onnx.ModelProto:
    """Dynamically quantize constant-B FLOAT MatMul nodes to per-channel QUInt8 using pure ONNX/NumPy."""
    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}
    used_outside_quantized_matmul: set[str] = set()
    for node in graph.node:
        if node.op_type != "MatMul" or len(node.input) != 2:
            used_outside_quantized_matmul.update(node.input)
            continue
        used_outside_quantized_matmul.add(node.input[0])
        b_init = init_map.get(node.input[1])
        if b_init is None or b_init.data_type != TensorProto.FLOAT or len(b_init.dims) < 2:
            used_outside_quantized_matmul.add(node.input[1])

    new_nodes: list[onnx.NodeProto] = []
    dyn_quant_map: dict[str, tuple[str, str, str]] = {}
    quant_weight_map: dict[str, tuple[str, str, str]] = {}
    added_inits: list[onnx.TensorProto] = []
    replaced_weights: set[str] = set()
    tiny = np.float64(np.finfo(np.float32).tiny)

    for idx, node in enumerate(graph.node):
        if node.op_type != "MatMul" or len(node.input) != 2:
            new_nodes.append(node)
            continue
        a_name, b_name = node.input[0], node.input[1]
        b_init = init_map.get(b_name)
        if b_init is None or b_init.data_type != TensorProto.FLOAT or len(b_init.dims) < 2:
            new_nodes.append(node)
            continue

        if a_name not in dyn_quant_map:
            aq_name = f"{a_name}_quantized"
            as_name = f"{a_name}_scale"
            az_name = f"{a_name}_zero_point"
            new_nodes.append(
                helper.make_node(
                    "DynamicQuantizeLinear",
                    [a_name],
                    [aq_name, as_name, az_name],
                    name=f"{a_name}_QuantizeLinear",
                )
            )
            dyn_quant_map[a_name] = (aq_name, as_name, az_name)
        aq_name, as_name, az_name = dyn_quant_map[a_name]

        if b_name not in quant_weight_map:
            w = numpy_helper.to_array(b_init)
            reduce_axes = tuple(range(w.ndim - 1))
            rmin = np.minimum(w.min(axis=reduce_axes), np.float32(0.0))
            rmax = np.maximum(w.max(axis=reduce_axes), np.float32(0.0))
            scale_f64 = (rmax.astype(np.float64) - rmin.astype(np.float64)) / 255.0
            degenerate = scale_f64 < tiny
            safe_scale = np.where(degenerate, 1.0, scale_f64)
            zp = np.where(degenerate, 0.0, np.round(-rmin.astype(np.float64) / safe_scale)).astype(np.uint8)
            scale = np.where(degenerate, 1.0, scale_f64).astype(np.float32)
            q_w = np.clip(np.round(w / scale) + zp, 0, 255).astype(np.uint8)
            bq_name = f"{b_name}_quantized"
            bs_name = f"{b_name}_scale"
            bz_name = f"{b_name}_zero_point"
            added_inits.extend(
                [
                    numpy_helper.from_array(q_w, name=bq_name),
                    numpy_helper.from_array(scale, name=bs_name),
                    numpy_helper.from_array(zp, name=bz_name),
                ]
            )
            quant_weight_map[b_name] = (bq_name, bs_name, bz_name)
            replaced_weights.add(b_name)
        bq_name, bs_name, bz_name = quant_weight_map[b_name]

        base = node.name or f"matmul_{idx}"
        out_name = node.output[0]
        mm_out = f"{out_name}_output_quantized"
        cast_out = f"{mm_out}_cast_output"
        scales_out = f"{out_name}_scales_mul"
        new_nodes.append(
            helper.make_node("MatMulInteger", [aq_name, bq_name, az_name, bz_name], [mm_out], name=f"{base}_quant")
        )
        new_nodes.append(helper.make_node("Cast", [mm_out], [cast_out], name=f"{mm_out}_cast", to=TensorProto.FLOAT))
        new_nodes.append(helper.make_node("Mul", [as_name, bs_name], [scales_out], name=f"{base}_quant_scales_mul"))
        new_nodes.append(
            helper.make_node("Mul", [cast_out, scales_out], [out_name], name=f"{base}_quant_output_scale_mul")
        )

    dropped_weights = replaced_weights - used_outside_quantized_matmul
    del graph.node[:]
    graph.node.extend(new_nodes)
    # Drop pre-quantization value_info so ORT re-infers types and fuses LayerNormalization cleanly.
    del graph.value_info[:]
    if dropped_weights:
        kept_inits = [init for init in graph.initializer if init.name not in dropped_weights]
        del graph.initializer[:]
        graph.initializer.extend(kept_inits)
        kept_inputs = [inp for inp in graph.input if inp.name not in dropped_weights]
        if len(kept_inputs) != len(graph.input):
            del graph.input[:]
            graph.input.extend(kept_inputs)
    graph.initializer.extend(added_inits)
    return model


def _evict_cpu_embedder_cache_lru(cache_dir: Path, keep_path: Path, max_entries: int) -> None:
    if max_entries < 1 or not cache_dir.is_dir():
        return
    entries: list[tuple[int, Path]] = []
    for entry in cache_dir.glob("embedder_quint8_*.onnx"):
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
            logger.debug("Evicted old CPU QUInt8 embedder cache: %s", oldest.name)
        except OSError:
            continue


def resolve_or_build_cpu_embedder_payload(
    model_source: Path | str | bytes,
    *,
    cache_dir: Path | None = None,
    max_entries: int = CPU_EMBEDDER_CACHE_MAX_ENTRIES,
) -> Path | str | bytes:
    """Return a cached per-channel QUInt8 dynamic-quantized ONNX path for HuBERT/ContentVec embedders on CPU."""
    target_dir = CpuOnnxCacheDir if cache_dir is None else cache_dir
    if isinstance(model_source, bytes):
        model = onnx.load_model_from_string(model_source)
        if not _is_quantizable_hubert_embedder(model):
            return model_source
        model = _quantize_matmul_per_channel_quint8(model)
        onnx.checker.check_model(model)
        return model.SerializeToString()

    src_path = Path(model_source)
    if not src_path.is_file():
        return model_source

    st = src_path.stat()
    key_payload = [str(src_path.resolve()), int(st.st_size), int(st.st_mtime_ns), CPU_EMBEDDER_QUANT_VERSION]
    digest = hashlib.sha256(json.dumps(key_payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    cache_path = target_dir / f"embedder_quint8_{digest}.onnx"

    if cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            os.utime(cache_path, None)
        except OSError:
            pass
        _evict_cpu_embedder_cache_lru(target_dir, cache_path, max_entries=max_entries)
        logger.info("Reusing cached CPU QUInt8 embedder graph: %s", cache_path.name)
        return cache_path

    model = onnx.load(str(src_path))
    if not _is_quantizable_hubert_embedder(model):
        return model_source

    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = target_dir / f".tmp_{uuid.uuid4().hex}_{cache_path.name}"
    try:
        model = _quantize_matmul_per_channel_quint8(model)
        onnx.save(model, str(tmp_path))
        onnx.checker.check_model(str(tmp_path))
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    _evict_cpu_embedder_cache_lru(target_dir, cache_path, max_entries=max_entries)
    logger.info("Built and cached CPU QUInt8 embedder graph: %s", cache_path.name)
    return cache_path


def _prepare_cpu_stft_conv1d_payload(
    model_source: Path | str | bytes,
    cache_dir: Path,
    kind: str,
) -> Path | str | bytes:
    from ..rvc_boost import resolve_or_build_cached_onnx, rewrite_stft_nodes_to_conv1d

    try:
        if isinstance(model_source, bytes):
            model = onnx.load_model_from_string(model_source)
            if rewrite_stft_nodes_to_conv1d(model.graph) == 0:
                return model_source
            return model.SerializeToString()

        source_path = Path(model_source)
        if not source_path.is_file():
            return model_source

        source_stat = source_path.stat()
        key = {
            "kind": kind,
            "recipe": 1,
            "source": (str(source_path.resolve()), source_stat.st_size, source_stat.st_mtime_ns),
        }

        def build(output_path: Path) -> None:
            model = onnx.load(source_path)
            rewrite_stft_nodes_to_conv1d(model.graph)
            onnx.save(model, output_path)

        return resolve_or_build_cached_onnx(key, build, cache_dir=cache_dir)
    except (OSError, ValueError) as exc:
        logger.warning("Could not prepare CPU %s Conv1D graph; using the original model: %s", kind, exc)
        return model_source


def prepare_cpu_model(
    model_payload: str | bytes | Path,
    patch_type: str | None = None,
    *,
    cache_dir: Path | None = None,
) -> str | bytes | Path:
    """Prepare quantized embedders and STFT-based pitch Conv1D frontends for the CPU EP."""
    if patch_type == "embedder":
        return resolve_or_build_cpu_embedder_payload(model_payload, cache_dir=cache_dir)
    if patch_type in ("fcpe", "astraf0"):
        return _prepare_cpu_stft_conv1d_payload(
            model_payload,
            (CpuOnnxCacheDir if cache_dir is None else cache_dir) / patch_type,
            f"{patch_type}_conv1d",
        )
    return model_payload


__all__ = [
    "CPU_EMBEDDER_CACHE_MAX_ENTRIES",
    "CPU_EMBEDDER_QUANT_VERSION",
    "CpuOnnxCacheDir",
    "MAX_CPU_INTRA_OP_THREADS",
    "configure_cpu_session_options",
    "get_default_cpu_intra_op_num_threads",
    "prepare_cpu_model",
    "resolve_cpu_provider",
    "resolve_or_build_cpu_embedder_payload",
]
