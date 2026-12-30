"""Boost Mode monolithic ONNX graph builder, Tier-2 LRU cache, and zero-allocation runner.

Fuses embedder, pitch estimation (`RMVPE` / `FCPE`), rolling raw-Hz F0 update, optional fixed
formant warping, Mel quantization, and progressively trimmed RVC into one static-shape ONNX session
(`BoostFusedRunner`) across all supported EPs while keeping canonical `.onnx` assets device-agnostic:
- `tensorrt_rtx`: selective FP16 (embedder, `RMVPE` ResU-Net / `FCPE` Conformer backbone after folding
  the redundant `/model/If` squeeze guard, and trimmed `RVC`), runtime `p_len`, and fixed `"cuda"`
  `OrtValue` `IOBinding` with `cudart` D2D pitch-history copy (`next_pitchf -> prev_pitchf`) to avoid
  CUDA Graph pointer-swap misses.
- `cuda`: selective FP16 (same components), baked `rvc_p_len`, `STFT -> Conv1D` DFT rewrite, and
  `enable_cuda_graph=1` with dual `gpu_graph_id` ping-pong capture.
- `openvino` GPU, `directml`: selective FP16 (same components) and baked `rvc_p_len` (plus
  `STFT -> Conv1D` rewrite for `openvino` GPU `FCPE` and 1D->2D `ConvTranspose` promotion for
  `openvino` GPU `RMVPE`) with double-buffered host `IOBinding`.
- `cpu`: per-channel `QUInt8` embedder `MatMul` dynamic quantization via `CpuOnnxCacheDir`, FCPE STFT-to-Conv1D, and
  double-buffered host `IOBinding`; ORT stops spinning workers after each inference.
- `mlx`: selective FP16, baked `rvc_p_len`, `STFT -> Conv1D` rewrite for F0 models, 1D->2D
  `ConvTranspose` promotion (`rewrite_1d_conv_transpose_to_2d`), static `RMVPE`
  `/rmvpe/model/unet/intermediate/` 3x3 `Conv` lowering to `Im2Col + MatMul`
  (`rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul`), RVC `/enc_p/` and `/flow/` 1D `Conv`
  lowering (excluding `cond_layer`) to `Im2Col + MatMul`
  (`rewrite_rvc_enc_flow_conv1d_to_im2col_matmul`), and high-channel RVC decoder resblock 1D `Conv`
  lowering in NCL layout (`rewrite_rvc_dec_resblock_conv1d_to_im2col_matmul` when `dec_frames <= 32`)
  with double-buffered host `IOBinding`.
- `webgpu`: static `ORT_ENABLE_BASIC` pre-optimization before selective FP16 (keeping `AstraF0`
  in pure FP32 to avoid `Cast` ping-pong around `Gemm`/`RMSNorm`), embedder and RVC `enc_p` QKV
  projection fusion (`fuse_embedder_qkv_gemms`, `fuse_rvc_enc_p_qkv_convs`), baked `rvc_p_len`,
  `STFT -> Conv1D` rewrite for F0 models, compact static `RMVPE` `BiGRU` parallel unrolling
  (`rewrite_static_bigru_to_unrolled`), in-graph GPU PRNG (`rewrite_webgpu_cpu_fallback_nodes`),
  contiguous 4D `Conv`/`ConvTranspose` island promotion (`promote_1d_conv_islands_to_2d`),
  `enableInt64=1`, and `enableGraphCapture=1` with dual `gpu_graph_id` ping-pong on `"webgpu"`
  `OrtValue`s (single-H2D / single-D2H steady state).
- All Boost EPs: static embedder `pos_conv_embed` dead-tap kernel trimming
  (`trim_static_pos_conv_embed`).
- CPU fallback: double-buffered host `IOBinding`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from vcclient.logger import logger

from .boost_index import (
    BOOST_INDEX_CACHE_MAX_ENTRIES,
    BoostIndexArtifact,
    BoostIndexSkipReason,
    append_boost_index_nodes,
    load_boost_index_arrays,
    resolve_boost_index_for_device,
)
from .data_types import DeviceConfig
from .fp16_patch import (
    convert_astraf0_to_selective_fp16,
    convert_embedder_to_selective_fp16,
    convert_fcpe_to_selective_fp16,
    convert_rvc_to_selective_fp16,
)
from .openvino_patch import patch_rvc_model_for_openvino
from .providers.cpu import CPU_EMBEDDER_QUANT_VERSION, resolve_or_build_cpu_embedder_payload
from .rvc_trim_patch import RvcTrimPlan, patch_rvc_model_for_progressive_trim
from .tensorrt_rtx_patch import _convert_rmvpe_resunet_to_fp16

BoostOnnxCacheDir = Path(tempfile.gettempdir()) / "vcclient" / "boost_onnx_cache"
BOOST_CACHE_MAX_ENTRIES = 2
BOOST_RECIPE_VERSION = "v23"

_RMVPE_HOP_SAMPLES = 160
_RMVPE_BLOCK_FRAMES = 32
_RMVPE_BLOCK_SAMPLES = _RMVPE_HOP_SAMPLES * _RMVPE_BLOCK_FRAMES
_RMVPE_THRESHOLD_VALUE = 0.3
_FCPE_MIN_SAMPLES = 3200
_ASTRAF0_MIN_SAMPLES = 1600
_MLX_DEC_IM2COL_MIN_CHANNELS = 256
_MLX_DEC_IM2COL_MAX_FRAMES = 32
_F0_MIN = 50.0
_F0_MAX = 1100.0
_F0_MEL_MIN = 1127.0 * math.log(1.0 + _F0_MIN / 700.0)
_F0_MEL_MAX = 1127.0 * math.log(1.0 + _F0_MAX / 700.0)
_F0_MEL_SCALE = 254.0 / (_F0_MEL_MAX - _F0_MEL_MIN)
_SLICE_END_INF = 2_147_483_647


@dataclass(frozen=True)
class FormantWarpSpec:
    """Precomputed interpolation tables matching `RVCPipeline._warp_formant_into`."""

    idx_low: np.ndarray
    idx_high: np.ndarray
    frac: np.ndarray
    one_minus_frac: np.ndarray
    feat_w: np.ndarray
    feat_1mw: np.ndarray
    nearest_low: np.ndarray


def compute_formant_warp_spec(src_frames: int, target_frames: int, formant_shift: float) -> FormantWarpSpec:
    """Compute exact interpolation indices and weights matching `RVCPipeline._warp_formant_into`."""
    alpha = 2.0 ** (formant_shift / 12.0)
    if src_frames <= 1:
        src_positions = np.zeros(target_frames, dtype=np.float64)
    else:
        src_positions = (src_frames - 1) - (target_frames - 1 - np.arange(target_frames, dtype=np.float64)) / alpha
        np.clip(src_positions, 0.0, float(src_frames - 1), out=src_positions)
    idx_low = np.floor(src_positions).astype(np.int64)
    idx_high = np.minimum(idx_low + 1, max(0, src_frames - 1))
    frac = src_positions - idx_low
    one_minus_frac = 1.0 - frac
    feat_w = frac.astype(np.float32)[:, np.newaxis]
    feat_1mw = (1.0 - feat_w).astype(np.float32)
    nearest_low = frac < 0.5
    return FormantWarpSpec(
        idx_low=idx_low,
        idx_high=idx_high,
        frac=frac,
        one_minus_frac=one_minus_frac,
        feat_w=feat_w,
        feat_1mw=feat_1mw,
        nearest_low=nearest_low,
    )


def compute_rmvpe_window_spec(convert_size: int, extra_frame_sec: float, sample_rate: int = 16000) -> tuple[str, int]:
    """Return `('slice' | 'pad', sample_count)` matching `RMVPEOnnxPitchEstimator.estimate_raw`."""
    aligned_samples = (
        (convert_size + _RMVPE_HOP_SAMPLES) // _RMVPE_BLOCK_SAMPLES
    ) * _RMVPE_BLOCK_SAMPLES - _RMVPE_HOP_SAMPLES
    minimum_samples = _RMVPE_BLOCK_SAMPLES - _RMVPE_HOP_SAMPLES
    extra_samples = max(0, int(extra_frame_sec * sample_rate))
    required_samples = max(0, convert_size - extra_samples)
    if aligned_samples >= max(minimum_samples, required_samples):
        return ("slice", aligned_samples)
    padded_samples = (
        (convert_size + _RMVPE_HOP_SAMPLES + _RMVPE_BLOCK_SAMPLES - 1) // _RMVPE_BLOCK_SAMPLES
    ) * _RMVPE_BLOCK_SAMPLES - _RMVPE_HOP_SAMPLES
    return ("pad", padded_samples)


def _file_fingerprint(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return (str(path.resolve()), int(st.st_size), int(st.st_mtime_ns))


def _evict_boost_cache_lru(
    cache_dir: Path,
    max_entries: int = BOOST_CACHE_MAX_ENTRIES,
    *,
    protected_bins: set[str] | None = None,
) -> None:
    if max_entries < 1 or not cache_dir.is_dir():
        return
    entries: list[tuple[int, Path]] = []
    for entry in cache_dir.glob("*.onnx"):
        try:
            entries.append((int(entry.stat().st_mtime_ns), entry))
        except OSError:
            continue
    entries.sort(key=lambda item: item[0])
    while len(entries) > max_entries:
        _, oldest = entries.pop(0)
        try:
            oldest.unlink(missing_ok=True)
            oldest.with_suffix(".idxref").unlink(missing_ok=True)
            logger.debug("Evicted old Boost ONNX cache entry: %s", oldest.name)
        except OSError:
            continue

    referenced_bins: set[str] = set(protected_bins or ())
    for _, surviving in entries:
        ref_path = surviving.with_suffix(".idxref")
        if ref_path.is_file():
            try:
                bin_name = ref_path.read_text(encoding="utf-8").strip()
                if bin_name:
                    referenced_bins.add(bin_name)
            except OSError:
                continue

    bin_entries: list[tuple[int, Path]] = []
    for bin_path in cache_dir.glob("index_sq8_*.bin"):
        try:
            bin_entries.append((int(bin_path.stat().st_mtime_ns), bin_path))
        except OSError:
            continue
    bin_entries.sort(key=lambda item: item[0])
    removable = [item for item in bin_entries if item[1].name not in referenced_bins]
    excess = len(bin_entries) - BOOST_INDEX_CACHE_MAX_ENTRIES
    for _, oldest_bin in removable[: max(0, excess)]:
        try:
            oldest_bin.unlink(missing_ok=True)
            oldest_bin.with_suffix(".meta.json").unlink(missing_ok=True)
            logger.debug("Evicted old Boost SQ8 index cache entry: %s", oldest_bin.name)
        except OSError:
            continue


def resolve_or_build_cached_onnx(
    cache_key_payload: dict[str, Any],
    builder_fn: Callable[[Path], None],
    *,
    cache_dir: Path | None = None,
    max_entries: int = BOOST_CACHE_MAX_ENTRIES,
    index_bin_name: str | None = None,
) -> Path:
    """Return a cached derived ONNX file path, building it atomically on miss and evicting old entries."""
    target_dir = BoostOnnxCacheDir if cache_dir is None else cache_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        json.dumps(cache_key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    prefix = str(cache_key_payload.get("kind", "boost"))
    cache_path = target_dir / f"{prefix}_{digest}.onnx"
    protected_bins = {index_bin_name} if index_bin_name else None

    if cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            os.utime(cache_path, None)
            if index_bin_name:
                cache_path.with_suffix(".idxref").write_text(index_bin_name, encoding="utf-8")
        except OSError:
            pass
        _evict_boost_cache_lru(target_dir, max_entries=max_entries, protected_bins=protected_bins)
        logger.info("Reusing cached ONNX graph: %s", cache_path.name)
        return cache_path

    tmp_path = target_dir / f".{uuid.uuid4().hex}.tmp"
    try:
        builder_fn(tmp_path)
        onnx.checker.check_model(str(tmp_path))
        os.replace(tmp_path, cache_path)
        if index_bin_name:
            cache_path.with_suffix(".idxref").write_text(index_bin_name, encoding="utf-8")
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    _evict_boost_cache_lru(target_dir, max_entries=max_entries, protected_bins=protected_bins)
    logger.info("Built and cached ONNX graph: %s", cache_path.name)
    return cache_path


def _collect_subgraph_inputs(graph: onnx.GraphProto, needed: set[str]) -> None:
    """Add outer-scope tensor references from nested subgraphs (e.g. FCPE `If`) into `needed`."""
    local_defined: set[str] = {init.name for init in graph.initializer if init.name}
    for inp in graph.input:
        if inp.name:
            local_defined.add(inp.name)
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _collect_subgraph_inputs(attr.g, needed)
        for inp_name in node.input:
            if inp_name and inp_name not in local_defined:
                needed.add(inp_name)
        for out_name in node.output:
            if out_name:
                local_defined.add(out_name)


def prune_dead_nodes(graph: onnx.GraphProto) -> int:
    """Prune nodes, initializers, and value_infos unreachable from `graph.output`."""
    needed = {o.name for o in graph.output if o.name}
    kept_rev: list[onnx.NodeProto] = []
    for node in reversed(graph.node):
        if any(out in needed for out in node.output):
            kept_rev.append(node)
            for inp in node.input:
                if inp:
                    needed.add(inp)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    _collect_subgraph_inputs(attr.g, needed)
    kept = list(reversed(kept_rev))
    removed = len(graph.node) - len(kept)
    del graph.node[:]
    graph.node.extend(kept)
    kept_inits = [init for init in graph.initializer if init.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    kept_vi = [vi for vi in graph.value_info if vi.name in needed]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)
    return removed


def prefix_graph(graph: onnx.GraphProto, prefix: str) -> None:
    """Prefix every non-empty tensor/node name recursively across subgraphs to avoid collisions."""
    for init in graph.initializer:
        if init.name:
            init.name = prefix + init.name
    for inp in graph.input:
        if inp.name:
            inp.name = prefix + inp.name
    for out in graph.output:
        if out.name:
            out.name = prefix + out.name
    for vi in graph.value_info:
        if vi.name:
            vi.name = prefix + vi.name
    for node in graph.node:
        if node.name:
            node.name = prefix + node.name
        for idx, val in enumerate(node.input):
            if val:
                node.input[idx] = prefix + val
        for idx, val in enumerate(node.output):
            if val:
                node.output[idx] = prefix + val
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                prefix_graph(attr.g, prefix)


def _model_default_opset(model: onnx.ModelProto) -> int:
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            return int(opset.version)
    return 17


_REDUCE_OPS_AXES_TO_INPUT = frozenset(
    {
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceProd",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceSum",
        "ReduceSumSquare",
    }
)


def _normalize_reduce_axes_for_opset18(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    target_opset: int,
) -> None:
    """Convert legacy `axes` attribute on Reduce* ops to a constant input when target opset >= 18."""
    if target_opset < 18:
        return
    for idx, node in enumerate(nodes):
        if node.op_type not in _REDUCE_OPS_AXES_TO_INPUT:
            continue
        axes_attr = next((attr for attr in node.attribute if attr.name == "axes"), None)
        if axes_attr is None:
            continue
        axes_name = f"__op18_axes_{idx}_{node.op_type}"
        inits.append(helper.make_tensor(axes_name, TensorProto.INT64, [len(axes_attr.ints)], list(axes_attr.ints)))
        node.input.append(axes_name)
        node.attribute.remove(axes_attr)


def _is_float32_value_info(vi: onnx.ValueInfoProto) -> bool:
    return vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT


def is_standard_boostable_rvc_graph(model: onnx.ModelProto, *, is_f0: bool) -> bool:
    """Return True when `model` exposes standard FP32 RVC inputs without extra parameters like `rate`."""
    inputs = {inp.name: inp for inp in model.graph.input}
    if not model.graph.output or not _is_float32_value_info(model.graph.output[0]):
        return False
    expected = {"feats", "p_len", "sid"} | ({"pitch", "pitchf"} if is_f0 else set())
    if set(inputs.keys()) != expected:
        return False
    if not _is_float32_value_info(inputs["feats"]):
        return False
    if is_f0 and not _is_float32_value_info(inputs["pitchf"]):
        return False
    return True


def _create_probe_session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def _probe_embedder_out_frames(embedder_path: Path, output_name: str, convert_size: int) -> int:
    sess = _create_probe_session(embedder_path)
    out = sess.run([output_name], {"audio": np.zeros((1, convert_size), dtype=np.float32)})[0]
    return int(np.asarray(out).shape[1])


def _probe_pitch_out_frames(
    pitch_path: Path,
    pitch_estimator_type: str,
    input_samples: int,
) -> tuple[str, int, int]:
    """Return `(output_name, out_frames, threshold_rank)` via a single CPU probe on cold cache miss."""
    sess = _create_probe_session(pitch_path)
    out_name = sess.get_outputs()[0].name
    if pitch_estimator_type == "rmvpe":
        in_meta = {inp.name: inp for inp in sess.get_inputs()}
        th_shape = in_meta["threshold"].shape if "threshold" in in_meta else [1]
        th_rank = len(th_shape)
        th_val = (
            np.array([_RMVPE_THRESHOLD_VALUE], dtype=np.float32)
            if th_rank == 1
            else np.array(_RMVPE_THRESHOLD_VALUE, dtype=np.float32)
        )
        out = sess.run(
            [out_name],
            {
                "waveform": np.zeros((1, input_samples), dtype=np.float32),
                "threshold": th_val,
            },
        )[0]
        return (out_name, int(np.asarray(out).reshape(-1).shape[0]), th_rank)
    if pitch_estimator_type == "astraf0":
        out = sess.run([out_name], {"waveform": np.zeros((1, input_samples), dtype=np.float32)})[0]
        return (out_name, int(np.asarray(out).reshape(-1).shape[0]), 0)
    out = sess.run([out_name], {"audio": np.zeros((1, input_samples, 1), dtype=np.float32)})[0]
    return (out_name, int(np.asarray(out).reshape(-1).shape[0]), 0)


def _probe_rvc_out_samples(
    rvc_source: Path | str | bytes,
    *,
    is_f0: bool,
    enc_frames: int,
    emb_channels: int,
) -> int:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = 1
    payload: str | bytes = str(rvc_source) if isinstance(rvc_source, Path) else rvc_source
    sess = ort.InferenceSession(payload, sess_options=so, providers=["CPUExecutionProvider"])
    out_name = sess.get_outputs()[0].name
    feed: dict[str, np.ndarray] = {
        "feats": np.zeros((1, enc_frames, emb_channels), dtype=np.float32),
        "p_len": np.array([enc_frames], dtype=np.int64),
        "sid": np.array([0], dtype=np.int64),
    }
    if is_f0:
        feed["pitch"] = np.ones((1, enc_frames), dtype=np.int64)
        feed["pitchf"] = np.zeros((1, enc_frames), dtype=np.float32)
    out = sess.run([out_name], feed)[0]
    return int(np.asarray(out).reshape(-1).shape[0])


def _append_right_align_nodes(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    *,
    input_name: str,
    output_name: str,
    src_frames: int,
    target_frames: int,
    rank: int,
    axis: int,
    prefix: str,
) -> str:
    """Append ONNX nodes matching `RVCPipeline._align_right_frames_into` and return `output_name`."""
    if src_frames == target_frames:
        return input_name
    if src_frames > target_frames:
        start = src_frames - target_frames
        s_name = f"{prefix}_start"
        e_name = f"{prefix}_end"
        a_name = f"{prefix}_ax"
        inits.extend(
            [
                helper.make_tensor(s_name, TensorProto.INT64, [1], [start]),
                helper.make_tensor(e_name, TensorProto.INT64, [1], [src_frames]),
                helper.make_tensor(a_name, TensorProto.INT64, [1], [axis]),
            ]
        )
        nodes.append(
            helper.make_node("Slice", [input_name, s_name, e_name, a_name], [output_name], name=f"{prefix}_slice")
        )
        return output_name

    pad = target_frames - src_frames
    s_name = f"{prefix}_pad_start"
    e_name = f"{prefix}_pad_end"
    a_name = f"{prefix}_ax"
    reps_name = f"{prefix}_pad_reps"
    first_name = f"{prefix}_first"
    tiled_name = f"{prefix}_tiled"
    reps = [1] * rank
    reps[axis] = pad
    inits.extend(
        [
            helper.make_tensor(s_name, TensorProto.INT64, [1], [0]),
            helper.make_tensor(e_name, TensorProto.INT64, [1], [1]),
            helper.make_tensor(a_name, TensorProto.INT64, [1], [axis]),
            helper.make_tensor(reps_name, TensorProto.INT64, [rank], reps),
        ]
    )
    nodes.extend(
        [
            helper.make_node("Slice", [input_name, s_name, e_name, a_name], [first_name], name=f"{prefix}_first"),
            helper.make_node("Tile", [first_name, reps_name], [tiled_name], name=f"{prefix}_tile"),
            helper.make_node("Concat", [tiled_name, input_name], [output_name], axis=axis, name=f"{prefix}_concat"),
        ]
    )
    return output_name


def _append_upsample_2x_nodes(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    *,
    input_name: str,
    output_name: str,
    emb_out_frames: int,
    emb_channels: int,
    prefix: str,
) -> int:
    """Upsample 50-fps `[1, T, C]` features 2x to `[1, 2*T, C]` and return `2*T`."""
    up_frames = emb_out_frames * 2
    ax2 = f"{prefix}_ax2"
    exp_shape = f"{prefix}_exp_shape"
    flat_shape = f"{prefix}_flat_shape"
    u4 = f"{prefix}_u4"
    e4 = f"{prefix}_e4"
    inits.extend(
        [
            helper.make_tensor(ax2, TensorProto.INT64, [1], [2]),
            helper.make_tensor(exp_shape, TensorProto.INT64, [4], [1, emb_out_frames, 2, emb_channels]),
            helper.make_tensor(flat_shape, TensorProto.INT64, [3], [1, up_frames, emb_channels]),
        ]
    )
    nodes.extend(
        [
            helper.make_node("Unsqueeze", [input_name, ax2], [u4], name=f"{prefix}_unsqueeze"),
            helper.make_node("Expand", [u4, exp_shape], [e4], name=f"{prefix}_expand"),
            helper.make_node("Reshape", [e4, flat_shape], [output_name], name=f"{prefix}_reshape"),
        ]
    )
    return up_frames


def _append_feature_formant_warp_nodes(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    *,
    input_name: str,
    output_name: str,
    spec: FormantWarpSpec,
    prefix: str,
) -> None:
    """Warp `[1, src_frames, C]` features to `[1, target_frames, C]` using static interpolation tables."""
    target_frames = int(spec.idx_low.shape[0])
    il = f"{prefix}_idx_low"
    ih = f"{prefix}_idx_high"
    fw = f"{prefix}_feat_w"
    f1 = f"{prefix}_feat_1mw"
    inits.extend(
        [
            helper.make_tensor(il, TensorProto.INT64, [target_frames], spec.idx_low.tolist()),
            helper.make_tensor(ih, TensorProto.INT64, [target_frames], spec.idx_high.tolist()),
            helper.make_tensor(fw, TensorProto.FLOAT, [1, target_frames, 1], spec.feat_w.flatten().tolist()),
            helper.make_tensor(f1, TensorProto.FLOAT, [1, target_frames, 1], spec.feat_1mw.flatten().tolist()),
        ]
    )
    gl = f"{prefix}_gl"
    gh = f"{prefix}_gh"
    wl = f"{prefix}_wl"
    wh = f"{prefix}_wh"
    nodes.extend(
        [
            helper.make_node("Gather", [input_name, il], [gl], axis=1, name=f"{prefix}_gather_low"),
            helper.make_node("Gather", [input_name, ih], [gh], axis=1, name=f"{prefix}_gather_high"),
            helper.make_node("Mul", [gl, f1], [wl], name=f"{prefix}_mul_low"),
            helper.make_node("Mul", [gh, fw], [wh], name=f"{prefix}_mul_high"),
            helper.make_node("Add", [wl, wh], [output_name], name=f"{prefix}_add"),
        ]
    )


def _append_f0_formant_warp_nodes(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    *,
    input_name: str,
    output_name: str,
    spec: FormantWarpSpec,
    formant_shift: float,
    prefix: str,
) -> None:
    """Warp `[1, src_frames]` F0 Hz values matching `RVCPipeline._warp_formant_into`."""
    target_frames = int(spec.idx_low.shape[0])
    inv_alpha = float(1.0 / (2.0 ** (formant_shift / 12.0)))
    inits.extend(
        [
            helper.make_tensor(f"{prefix}_inv_alpha", TensorProto.FLOAT, [1], [inv_alpha]),
            helper.make_tensor(f"{prefix}_zero", TensorProto.FLOAT, [1], [0.0]),
            helper.make_tensor(f"{prefix}_idx_low", TensorProto.INT64, [target_frames], spec.idx_low.tolist()),
            helper.make_tensor(f"{prefix}_idx_high", TensorProto.INT64, [target_frames], spec.idx_high.tolist()),
            helper.make_tensor(
                f"{prefix}_frac", TensorProto.FLOAT, [1, target_frames], spec.frac.astype(np.float32).tolist()
            ),
            helper.make_tensor(
                f"{prefix}_1mfrac",
                TensorProto.FLOAT,
                [1, target_frames],
                spec.one_minus_frac.astype(np.float32).tolist(),
            ),
            helper.make_tensor(f"{prefix}_near_low", TensorProto.BOOL, [1, target_frames], spec.nearest_low.tolist()),
        ]
    )
    scaled = f"{prefix}_scaled"
    pl = f"{prefix}_pl"
    ph = f"{prefix}_ph"
    pl_v = f"{prefix}_pl_v"
    ph_v = f"{prefix}_ph_v"
    both_v = f"{prefix}_both_v"
    near = f"{prefix}_near"
    wl = f"{prefix}_wl"
    wh = f"{prefix}_wh"
    lerp = f"{prefix}_lerp"
    nodes.extend(
        [
            helper.make_node("Mul", [input_name, f"{prefix}_inv_alpha"], [scaled], name=f"{prefix}_scale"),
            helper.make_node("Gather", [scaled, f"{prefix}_idx_low"], [pl], axis=1, name=f"{prefix}_gather_low"),
            helper.make_node("Gather", [scaled, f"{prefix}_idx_high"], [ph], axis=1, name=f"{prefix}_gather_high"),
            helper.make_node("Greater", [pl, f"{prefix}_zero"], [pl_v], name=f"{prefix}_gt_low"),
            helper.make_node("Greater", [ph, f"{prefix}_zero"], [ph_v], name=f"{prefix}_gt_high"),
            helper.make_node("And", [pl_v, ph_v], [both_v], name=f"{prefix}_both_voiced"),
            helper.make_node("Where", [f"{prefix}_near_low", pl, ph], [near], name=f"{prefix}_nearest"),
            helper.make_node("Mul", [pl, f"{prefix}_1mfrac"], [wl], name=f"{prefix}_mul_low"),
            helper.make_node("Mul", [ph, f"{prefix}_frac"], [wh], name=f"{prefix}_mul_high"),
            helper.make_node("Add", [wl, wh], [lerp], name=f"{prefix}_lerp"),
            helper.make_node("Where", [both_v, lerp, near], [output_name], name=f"{prefix}_select"),
        ]
    )


def _append_sanitize_f0_hz_nodes(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    *,
    raw_f0_name: str,
    output_name: str,
    prefix: str,
) -> None:
    """Clamp non-finite (`NaN`, `+/-Inf`) and non-positive F0 Hz values to `0.0`.

    Uses `Less(x, FLT_MAX) -> Where -> Relu` instead of `IsNaN` or `Greater`:
    - Avoids OpenVINO CPU (`2026.5.1`) AVX2 bug where `Where -> IsNaN -> Where` zeroes out all frames.
    - Avoids OpenVINO CPU (`2026.5.1`) AVX-512 bug where `Greater` evaluates `True` on `NaN`.
    """
    flt_max = float(np.finfo(np.float32).max)
    inits.extend(
        [
            helper.make_tensor(f"{prefix}_zero", TensorProto.FLOAT, [1], [0.0]),
            helper.make_tensor(f"{prefix}_fmax", TensorProto.FLOAT, [1], [flt_max]),
        ]
    )
    nodes.extend(
        [
            helper.make_node("Less", [raw_f0_name, f"{prefix}_fmax"], [f"{prefix}_lt_max"], name=f"{prefix}_lt_max"),
            helper.make_node(
                "Where",
                [f"{prefix}_lt_max", raw_f0_name, f"{prefix}_zero"],
                [f"{prefix}_upper_ok"],
                name=f"{prefix}_sanitize_upper",
            ),
            helper.make_node("Relu", [f"{prefix}_upper_ok"], [output_name], name=f"{prefix}_sanitize"),
        ]
    )


def _append_mel_quantize_nodes(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    *,
    pitchf_name: str,
    pitch_out_name: str,
    prefix: str,
) -> None:
    """Append ONNX Mel quantization matching `quantize_f0_mel_inplace`."""
    inits.extend(
        [
            helper.make_tensor(f"{prefix}_700", TensorProto.FLOAT, [1], [700.0]),
            helper.make_tensor(f"{prefix}_1", TensorProto.FLOAT, [1], [1.0]),
            helper.make_tensor(f"{prefix}_1127", TensorProto.FLOAT, [1], [1127.0]),
            helper.make_tensor(f"{prefix}_zero", TensorProto.FLOAT, [1], [0.0]),
            helper.make_tensor(f"{prefix}_mel_min", TensorProto.FLOAT, [1], [_F0_MEL_MIN]),
            helper.make_tensor(f"{prefix}_mel_scale", TensorProto.FLOAT, [1], [_F0_MEL_SCALE]),
            helper.make_tensor(f"{prefix}_clip_lo", TensorProto.FLOAT, [], [1.0]),
            helper.make_tensor(f"{prefix}_clip_hi", TensorProto.FLOAT, [], [255.0]),
        ]
    )
    nodes.extend(
        [
            helper.make_node("Max", [pitchf_name, f"{prefix}_zero"], [f"{prefix}_clamped"], name=f"{prefix}_max0"),
            helper.make_node("Div", [f"{prefix}_clamped", f"{prefix}_700"], [f"{prefix}_div"], name=f"{prefix}_div"),
            helper.make_node("Add", [f"{prefix}_div", f"{prefix}_1"], [f"{prefix}_add1"], name=f"{prefix}_add1"),
            helper.make_node("Log", [f"{prefix}_add1"], [f"{prefix}_log"], name=f"{prefix}_log"),
            helper.make_node("Mul", [f"{prefix}_log", f"{prefix}_1127"], [f"{prefix}_raw"], name=f"{prefix}_mul"),
            helper.make_node("Greater", [f"{prefix}_raw", f"{prefix}_zero"], [f"{prefix}_pos"], name=f"{prefix}_gt"),
            helper.make_node("Sub", [f"{prefix}_raw", f"{prefix}_mel_min"], [f"{prefix}_sub"], name=f"{prefix}_sub"),
            helper.make_node(
                "Mul", [f"{prefix}_sub", f"{prefix}_mel_scale"], [f"{prefix}_scaled"], name=f"{prefix}_scale"
            ),
            helper.make_node("Add", [f"{prefix}_scaled", f"{prefix}_1"], [f"{prefix}_shifted"], name=f"{prefix}_shift"),
            helper.make_node(
                "Clip",
                [f"{prefix}_shifted", f"{prefix}_clip_lo", f"{prefix}_clip_hi"],
                [f"{prefix}_clipped"],
                name=f"{prefix}_clip",
            ),
            helper.make_node(
                "Where",
                [f"{prefix}_pos", f"{prefix}_clipped", f"{prefix}_1"],
                [f"{prefix}_where"],
                name=f"{prefix}_where",
            ),
            helper.make_node("Round", [f"{prefix}_where"], [f"{prefix}_round"], name=f"{prefix}_round"),
            helper.make_node(
                "Cast", [f"{prefix}_round"], [pitch_out_name], to=TensorProto.INT64, name=f"{prefix}_cast"
            ),
        ]
    )


def fold_fcpe_squeeze_if(graph: onnx.GraphProto) -> int:
    """Fold PyTorch's exported `If(dim[ax] == 1, Squeeze(X, [ax]), Identity(X))` guard in FCPE.

    `fcpe.onnx` wraps a reflect-padded tensor produced by `Unsqueeze(..., axes=[1]) -> Pad(mode=reflect)`
    with a runtime `If` guard because `torch.squeeze(1)` is a no-op when axis 1 is not 1. Because
    ONNX `reflect` padding on a length-1 axis must be 0, the `then_branch` (`Squeeze`) always executes;
    folding it removes the control-flow subgraph cleanly so selective FP16 can run without type mismatches.
    """
    constants = _resolve_graph_constants(graph)
    producer_by_out = {n.output[0]: n for n in graph.node if len(n.output) == 1 and n.output[0]}

    def _get_unsqueeze_single_axis(node: onnx.NodeProto) -> int | None:
        if node.op_type != "Unsqueeze":
            return None
        if len(node.input) >= 2 and node.input[1] in constants:
            arr = np.asarray(constants[node.input[1]]).reshape(-1)
            return int(arr[0]) if arr.size == 1 else None
        for attr in node.attribute:
            if attr.name == "axes" and len(attr.ints) == 1:
                return int(attr.ints[0])
        return None

    def _is_unit_axis_guaranteed(tensor_name: str, axis: int) -> bool:
        prod = producer_by_out.get(tensor_name)
        if prod is None:
            return False
        if prod.op_type == "Unsqueeze":
            return _get_unsqueeze_single_axis(prod) == axis
        if prod.op_type == "Pad" and prod.input:
            mode = "constant"
            for attr in prod.attribute:
                if attr.name == "mode":
                    mode = attr.s.decode("utf-8")
                    break
            if mode != "reflect":
                return False
            upstream = producer_by_out.get(prod.input[0])
            return upstream is not None and _get_unsqueeze_single_axis(upstream) == axis
        return False

    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = []
    folded = 0

    for idx, node in enumerate(graph.node):
        if node.op_type != "If" or len(node.output) != 1 or not node.output[0]:
            new_nodes.append(node)
            continue
        then_graph: onnx.GraphProto | None = None
        else_graph: onnx.GraphProto | None = None
        for attr in node.attribute:
            if attr.name == "then_branch" and attr.type == onnx.AttributeProto.GRAPH:
                then_graph = attr.g
            elif attr.name == "else_branch" and attr.type == onnx.AttributeProto.GRAPH:
                else_graph = attr.g
        if then_graph is None or else_graph is None:
            new_nodes.append(node)
            continue
        if len(then_graph.output) != 1 or len(else_graph.output) != 1:
            new_nodes.append(node)
            continue

        else_nodes = list(else_graph.node)
        if (
            len(else_nodes) != 1
            or else_nodes[0].op_type != "Identity"
            or len(else_nodes[0].input) != 1
            or else_nodes[0].output != [else_graph.output[0].name]
        ):
            new_nodes.append(node)
            continue
        target_tensor = else_nodes[0].input[0]

        then_consts = _resolve_graph_constants(then_graph)
        then_non_const = [n for n in then_graph.node if n.op_type != "Constant"]
        if (
            len(then_non_const) != 1
            or then_non_const[0].op_type != "Squeeze"
            or not then_non_const[0].input
            or then_non_const[0].input[0] != target_tensor
            or then_non_const[0].output != [then_graph.output[0].name]
        ):
            new_nodes.append(node)
            continue

        sq = then_non_const[0]
        sq_axis: int | None = None
        if len(sq.input) >= 2:
            ax_arr = then_consts.get(sq.input[1])
            if ax_arr is None:
                ax_arr = constants.get(sq.input[1])
            if ax_arr is not None:
                flat = np.asarray(ax_arr).reshape(-1)
                if flat.size == 1:
                    sq_axis = int(flat[0])
        else:
            for attr in sq.attribute:
                if attr.name == "axes" and len(attr.ints) == 1:
                    sq_axis = int(attr.ints[0])
                    break

        if sq_axis is None or not _is_unit_axis_guaranteed(target_tensor, sq_axis):
            new_nodes.append(node)
            continue

        ax_init_name = f"__fcpe_fold_sq_ax_{idx}"
        new_inits.append(helper.make_tensor(ax_init_name, TensorProto.INT64, [1], [sq_axis]))
        new_nodes.append(
            helper.make_node(
                "Squeeze",
                [target_tensor, ax_init_name],
                [node.output[0]],
                name=sq.name or f"{node.name or 'if'}_folded_squeeze",
            )
        )
        folded += 1

    if folded > 0:
        graph.initializer.extend(new_inits)
        del graph.node[:]
        graph.node.extend(new_nodes)
        prune_dead_nodes(graph)
    return folded


def rewrite_fcpe_splits_to_slices(graph: onnx.GraphProto) -> int:
    """Rewrite `Split` nodes in FCPE graphs to explicit `Slice` nodes along the same axis.

    Workaround for an `onnxruntime-directml` 1.24.4 compiler bug triggered when static input shapes
    allow ORT to constant-fold FCPE's `/model/If` guard: the Conformer GLU
    `Conv -> Split(axis=1) -> Sigmoid -> Mul` sequence otherwise collapses `f0_hz` to `0.0`.
    """
    init_by_name = {t.name: t for t in graph.initializer}
    const_by_name = {
        n.output[0]: attr.t
        for n in graph.node
        if n.op_type == "Constant" and len(n.output) == 1
        for attr in n.attribute
        if attr.name == "value" and attr.HasField("t")
    }
    init_dims = {t.name: list(t.dims) for t in graph.initializer}
    for name, tensor in const_by_name.items():
        init_dims[name] = list(tensor.dims)
    producer_by_out = {n.output[0]: n for n in graph.node if len(n.output) == 1}
    vi_dims: dict[str, list[int]] = {}
    for vi in list(graph.value_info) + list(graph.input):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            vi_dims[vi.name] = [
                int(d.dim_value) if d.HasField("dim_value") else -1 for d in vi.type.tensor_type.shape.dim
            ]

    new_nodes: list[onnx.NodeProto] = []
    rewritten = 0
    for idx, node in enumerate(graph.node):
        if node.op_type != "Split" or len(node.output) < 2:
            new_nodes.append(node)
            continue

        axis = 0
        for attr in node.attribute:
            if attr.name == "axis":
                axis = int(attr.i)
                break

        num_outs = len(node.output)
        split_sizes: list[int] | None = None
        if len(node.input) >= 2 and node.input[1]:
            split_tensor = init_by_name.get(node.input[1]) or const_by_name.get(node.input[1])
            if split_tensor is not None:
                arr = numpy_helper.to_array(split_tensor).astype(np.int64).reshape(-1)
                if arr.shape[0] == num_outs and bool(np.all(arr >= 0)):
                    split_sizes = [int(v) for v in arr.tolist()]
        elif axis == 1 and node.input[0] in producer_by_out and producer_by_out[node.input[0]].op_type == "Conv":
            conv_node = producer_by_out[node.input[0]]
            if len(conv_node.input) >= 2 and conv_node.input[1] in init_dims:
                w_dims = init_dims[conv_node.input[1]]
                if w_dims and w_dims[0] > 0 and w_dims[0] % num_outs == 0:
                    step = int(w_dims[0]) // num_outs
                    split_sizes = [step] * num_outs
        if split_sizes is None and node.input[0] in vi_dims:
            dims = vi_dims[node.input[0]]
            eff_axis = axis + len(dims) if axis < 0 else axis
            if 0 <= eff_axis < len(dims) and dims[eff_axis] > 0 and dims[eff_axis] % num_outs == 0:
                step = dims[eff_axis] // num_outs
                split_sizes = [step] * num_outs

        if split_sizes is None:
            new_nodes.append(node)
            continue

        ax_name = f"__fcpe_sl_ax_{idx}"
        graph.initializer.append(helper.make_tensor(ax_name, TensorProto.INT64, [1], [axis]))
        offset = 0
        for k, (out_name, size) in enumerate(zip(node.output, split_sizes)):
            if out_name:
                s_name = f"__fcpe_sl_start_{idx}_{k}"
                e_name = f"__fcpe_sl_end_{idx}_{k}"
                graph.initializer.append(helper.make_tensor(s_name, TensorProto.INT64, [1], [offset]))
                graph.initializer.append(helper.make_tensor(e_name, TensorProto.INT64, [1], [offset + size]))
                new_nodes.append(
                    helper.make_node(
                        "Slice",
                        [node.input[0], s_name, e_name, ax_name],
                        [out_name],
                        name=f"{node.name or 'split'}_slice_{k}",
                    )
                )
            offset += size
        rewritten += 1

    if rewritten > 0:
        del graph.node[:]
        graph.node.extend(new_nodes)
    return rewritten


def _resolve_graph_constants(graph: onnx.GraphProto) -> dict[str, np.ndarray]:
    """Resolve constant tensors defined by initializers, `Constant` nodes, and `Cast`-of-constant chains."""
    constants: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in graph.initializer if init.name
    }
    for node in graph.node:
        if node.op_type != "Constant" or len(node.output) != 1 or not node.output[0]:
            continue
        out_name = node.output[0]
        for attr in node.attribute:
            if attr.name == "value" and attr.HasField("t"):
                constants[out_name] = numpy_helper.to_array(attr.t)
                break
            if attr.name == "value_int":
                constants[out_name] = np.array(attr.i, dtype=np.int64)
                break
            if attr.name == "value_ints":
                constants[out_name] = np.array(list(attr.ints), dtype=np.int64)
                break
            if attr.name == "value_float":
                constants[out_name] = np.array(attr.f, dtype=np.float32)
                break
            if attr.name == "value_floats":
                constants[out_name] = np.array(list(attr.floats), dtype=np.float32)
                break

    changed = True
    while changed:
        changed = False
        for node in graph.node:
            if node.op_type != "Cast" or len(node.output) != 1 or len(node.input) < 1:
                continue
            out_name = node.output[0]
            inp_name = node.input[0]
            if not out_name or out_name in constants or inp_name not in constants:
                continue
            to_attr = next((attr for attr in node.attribute if attr.name == "to"), None)
            if to_attr is None:
                continue
            np_dtype = helper.tensor_dtype_to_np_dtype(int(to_attr.i))
            constants[out_name] = np.asarray(constants[inp_name]).astype(np_dtype)
            changed = True
    return constants


def rewrite_stft_nodes_to_conv1d(graph: onnx.GraphProto) -> int:
    """Rewrite onesided `STFT` nodes with constant parameters into CUDA-friendly `Conv` DFT graphs.

    ONNX Runtime's `CUDAExecutionProvider` places `STFT` on CPU, which blocks whole-graph CUDA Graph
    capture (`enable_cuda_graph=1`). Replacing each onesided `STFT` with a constant float32 DFT
    1D convolution kernel (computed in float64) keeps the entire fused graph on GPU.
    """
    stft_nodes = [node for node in graph.node if node.op_type == "STFT"]
    if not stft_nodes:
        return 0

    constants = _resolve_graph_constants(graph)
    new_nodes: list[onnx.NodeProto] = []
    rewritten = 0

    for idx, node in enumerate(graph.node):
        if node.op_type != "STFT":
            new_nodes.append(node)
            continue

        onesided = 1
        for attr in node.attribute:
            if attr.name == "onesided":
                onesided = int(attr.i)
                break
        if onesided != 1:
            raise ValueError(f"STFT node {node.name!r} uses onesided={onesided}; only onesided=1 is supported.")

        if len(node.input) < 2 or not node.input[1] or node.input[1] not in constants:
            raise ValueError(f"STFT node {node.name!r} has unresolvable frame_step input.")
        hop = int(np.asarray(constants[node.input[1]]).reshape(-1)[0])
        if hop <= 0:
            raise ValueError(f"STFT node {node.name!r} has non-positive frame_step={hop}.")

        win_name = node.input[2] if len(node.input) >= 3 else ""
        len_name = node.input[3] if len(node.input) >= 4 else ""

        win: np.ndarray | None = None
        if win_name:
            if win_name not in constants:
                raise ValueError(f"STFT node {node.name!r} has unresolvable window input {win_name!r}.")
            win = np.asarray(constants[win_name], dtype=np.float64).reshape(-1)

        n_fft: int | None = None
        if len_name:
            if len_name not in constants:
                raise ValueError(f"STFT node {node.name!r} has unresolvable frame_length input {len_name!r}.")
            n_fft = int(np.asarray(constants[len_name]).reshape(-1)[0])
            if n_fft <= 0:
                raise ValueError(f"STFT node {node.name!r} has non-positive frame_length={n_fft}.")

        if win is None and n_fft is None:
            raise ValueError(f"STFT node {node.name!r} specifies neither window nor frame_length.")
        if win is None:
            assert n_fft is not None
            win = np.ones((n_fft,), dtype=np.float64)
        elif n_fft is None:
            n_fft = int(win.shape[0])
        elif win.shape[0] != n_fft:
            raise ValueError(
                f"STFT node {node.name!r} window length ({win.shape[0]}) does not match frame_length ({n_fft})."
            )

        n_freq = n_fft // 2 + 1
        n_idx = np.arange(n_fft, dtype=np.float64)[np.newaxis, :]
        k_idx = np.arange(n_freq, dtype=np.float64)[:, np.newaxis]
        angles = (2.0 * math.pi / n_fft) * k_idx * n_idx
        kernel = np.empty((n_freq, 2, n_fft), dtype=np.float32)
        kernel[:, 0, :] = (np.cos(angles) * win[np.newaxis, :]).astype(np.float32)
        kernel[:, 1, :] = (-np.sin(angles) * win[np.newaxis, :]).astype(np.float32)
        kernel = kernel.reshape(2 * n_freq, 1, n_fft)

        prefix = f"__stft_dft_{idx}"
        in_shape_name = f"{prefix}_in_shape"
        weight_name = f"{prefix}_weight"
        out_shape_name = f"{prefix}_out_shape"
        reshaped_in = f"{prefix}_sig"
        conv_out = f"{prefix}_conv"
        trans_out = f"{prefix}_trans"

        graph.initializer.extend(
            [
                helper.make_tensor(in_shape_name, TensorProto.INT64, [3], [1, 1, -1]),
                numpy_helper.from_array(kernel, name=weight_name),
                helper.make_tensor(out_shape_name, TensorProto.INT64, [4], [1, -1, n_freq, 2]),
            ]
        )
        base_name = node.name or f"stft_{idx}"
        new_nodes.extend(
            [
                helper.make_node(
                    "Reshape", [node.input[0], in_shape_name], [reshaped_in], name=f"{base_name}_in_reshape"
                ),
                helper.make_node(
                    "Conv",
                    [reshaped_in, weight_name],
                    [conv_out],
                    name=f"{base_name}_dft_conv",
                    strides=[hop],
                    pads=[0, 0],
                ),
                helper.make_node("Transpose", [conv_out], [trans_out], name=f"{base_name}_transpose", perm=[0, 2, 1]),
                helper.make_node(
                    "Reshape", [trans_out, out_shape_name], [node.output[0]], name=f"{base_name}_out_reshape"
                ),
            ]
        )
        rewritten += 1

    if rewritten > 0:
        del graph.node[:]
        graph.node.extend(new_nodes)
        prune_dead_nodes(graph)
    return rewritten


def rewrite_1d_conv_transpose_to_2d(graph: onnx.GraphProto) -> int:
    """Promote 1D `ConvTranspose` nodes with 3D constant weights to equivalent 2D ops (`[N, C, L, 1]`).

    OpenVINO's Intel GPU plugin drops graph-wide 4D blocked layout optimization (`aBcd16b`) when a
    fused model also contains RMVPE's `GRU`, leaving 1D `ConvTranspose` nodes in 3D planar `abc`
    format where oneDNN falls back to slow `ocl:ref:any` kernels. On MLX (Apple Silicon), 2D
    promotion also selects faster Metal deconvolution kernels (especially RVC HiFi-GAN `ups.1`).
    """
    init_map = {init.name: init for init in graph.initializer if init.name}
    axis3_name = "__ct2d_axis3"
    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = []
    rewritten = 0

    for idx, node in enumerate(graph.node):
        if node.op_type != "ConvTranspose" or len(node.input) < 2 or not node.output:
            new_nodes.append(node)
            continue
        weight_init = init_map.get(node.input[1])
        if weight_init is None or len(weight_init.dims) != 3:
            new_nodes.append(node)
            continue
        if any(attr.name == "output_shape" for attr in node.attribute):
            new_nodes.append(node)
            continue

        attrs: dict[str, Any] = {}
        supported = True
        for attr in node.attribute:
            if attr.name in ("kernel_shape", "strides", "dilations"):
                if len(attr.ints) != 1:
                    supported = False
                    break
                attrs[attr.name] = [int(attr.ints[0]), 1]
            elif attr.name == "pads":
                if len(attr.ints) != 2:
                    supported = False
                    break
                attrs[attr.name] = [int(attr.ints[0]), 0, int(attr.ints[1]), 0]
            elif attr.name == "output_padding":
                if len(attr.ints) != 1:
                    supported = False
                    break
                attrs[attr.name] = [int(attr.ints[0]), 0]
            elif attr.name == "group":
                attrs[attr.name] = int(attr.i)
            elif attr.name == "auto_pad":
                attrs[attr.name] = attr.s.decode("utf-8")
            else:
                supported = False
                break
        if not supported:
            new_nodes.append(node)
            continue

        weight_arr = numpy_helper.to_array(weight_init)
        if weight_arr.ndim != 3:
            new_nodes.append(node)
            continue

        weight_2d_name = f"{node.input[1]}__ct2d_{idx}"
        new_inits.append(numpy_helper.from_array(weight_arr[:, :, :, np.newaxis], name=weight_2d_name))

        in_2d = f"__ct2d_in_{idx}"
        out_2d = f"__ct2d_out_{idx}"
        base_name = node.name or f"conv_transpose_{idx}"
        new_nodes.extend(
            [
                helper.make_node("Unsqueeze", [node.input[0], axis3_name], [in_2d], name=f"{base_name}_ct2d_unsq"),
                helper.make_node(
                    "ConvTranspose",
                    [in_2d, weight_2d_name, *node.input[2:]],
                    [out_2d],
                    name=node.name,
                    **attrs,
                ),
                helper.make_node("Squeeze", [out_2d, axis3_name], list(node.output), name=f"{base_name}_ct2d_sq"),
            ]
        )
        rewritten += 1

    if rewritten > 0:
        if axis3_name not in init_map:
            graph.initializer.append(helper.make_tensor(axis3_name, TensorProto.INT64, [1], [3]))
        graph.initializer.extend(new_inits)
        del graph.node[:]
        graph.node.extend(new_nodes)
        prune_dead_nodes(graph)
    return rewritten


def _append_tree_split_to_unit_slices(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    src_name: str,
    total_len: int,
    axis: int,
    prefix: str,
    *,
    max_fan: int = 8,
) -> list[str]:
    """Split `src_name` along `axis` into `total_len` length-1 slices with at most `max_fan` outputs per `Split`."""
    if total_len == 1:
        return [src_name]
    cur_items: list[tuple[str, int]] = [(src_name, total_len)]
    lvl = 0
    while any(length > 1 for _, length in cur_items):
        nxt: list[tuple[str, int]] = []
        for idx, (name, length) in enumerate(cur_items):
            if length == 1:
                nxt.append((name, 1))
                continue
            n_way = min(max_fan, length)
            base_sz, rem = divmod(length, n_way)
            sizes = [base_sz + (1 if k < rem else 0) for k in range(n_way)]
            sp_name = f"{prefix}_sp_{lvl}_{idx}"
            inits.append(numpy_helper.from_array(np.array(sizes, dtype=np.int64), sp_name))
            outs = [f"{prefix}_s_{lvl}_{idx}_{k}" for k in range(n_way)]
            nodes.append(
                helper.make_node("Split", [name, sp_name], outs, axis=axis, name=f"{prefix}_split_{lvl}_{idx}")
            )
            for out_name, sz in zip(outs, sizes, strict=True):
                nxt.append((out_name, sz))
        cur_items = nxt
        lvl += 1
    return [name for name, _ in cur_items]


def _append_tree_concat(
    nodes: list[onnx.NodeProto],
    items: list[str],
    axis: int,
    prefix: str,
    *,
    max_fan: int = 8,
) -> str:
    """Concatenate `items` along `axis` using at most `max_fan` inputs per `Concat` node."""
    cur = list(items)
    lvl = 0
    while len(cur) > 1:
        nxt: list[str] = []
        for idx in range(0, len(cur), max_fan):
            chunk = cur[idx : idx + max_fan]
            if len(chunk) == 1:
                nxt.append(chunk[0])
                continue
            out_name = f"{prefix}_cat_{lvl}_{idx}"
            nodes.append(helper.make_node("Concat", chunk, [out_name], axis=axis, name=out_name))
            nxt.append(out_name)
        cur = nxt
        lvl += 1
    return cur[0]


def rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul(
    graph: onnx.GraphProto,
    *,
    spatial_h: int,
    spatial_w: int = 4,
) -> int:
    """Lower static-shape `/rmvpe/model/unet/intermediate/` 3x3 `Conv` nodes to `Im2Col + MatMul`.

    Rewrites 3x3 `Conv(strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1], group=1)` layers with
    float32 constant weights in place. When `spatial_h == 1`, top and bottom padding rows are all
    zeros, so only the middle kernel row (3 slices instead of 9) is materialized.
    """
    if spatial_h < 1 or spatial_w < 1:
        return 0

    init_map = {init.name: init for init in graph.initializer}
    matched_indices: set[int] = set()
    for idx, node in enumerate(graph.node):
        if node.op_type != "Conv" or "/rmvpe/model/unet/intermediate/" not in (node.name or ""):
            continue
        if len(node.input) < 2:
            continue
        w_init = init_map.get(node.input[1])
        if w_init is None or w_init.data_type != TensorProto.FLOAT:
            continue
        dims = list(w_init.dims)
        if len(dims) != 4 or dims[2] != 3 or dims[3] != 3:
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if (
            list(attrs.get("strides", [1, 1])) != [1, 1]
            or list(attrs.get("pads", [0, 0, 0, 0])) != [1, 1, 1, 1]
            or list(attrs.get("dilations", [1, 1])) != [1, 1]
            or int(attrs.get("group", 1)) != 1
        ):
            continue
        matched_indices.add(idx)

    if not matched_indices:
        return 0

    used_elsewhere: set[str] = set()
    for idx, node in enumerate(graph.node):
        if idx in matched_indices:
            used_elsewhere.add(node.input[0])
            used_elsewhere.update(node.input[2:])
        else:
            used_elsewhere.update(node.input)

    kh_range = (1,) if spatial_h == 1 else (0, 1, 2)
    pad_h = 0 if spatial_h == 1 else 1
    pad_spec_val = [0, 0, pad_h, 1, 0, 0, pad_h, 1]

    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = []
    replaced_inits: set[str] = set()
    count = 0

    for idx, node in enumerate(graph.node):
        if idx not in matched_indices:
            new_nodes.append(node)
            continue

        w_name = node.input[1]
        w_arr = numpy_helper.to_array(init_map[w_name])
        c_out, _c_in, _, _ = w_arr.shape
        pfx = f"__im2col_{count}"
        x_in = node.input[0]
        y_out = node.output[0]
        b_name = node.input[2] if len(node.input) > 2 and node.input[2] else ""

        pad_name = f"{pfx}_pads"
        zero_name = f"{pfx}_zero"
        axes_hw = f"{pfx}_axes_hw"
        shp_flat = f"{pfx}_shp_flat"
        shp_nhwc = f"{pfx}_shp_nhwc"
        w_mm_name = f"{pfx}_W_mm"

        w_slices = [w_arr[:, :, kh, kw] for kh in kh_range for kw in (0, 1, 2)]
        w_cat = np.concatenate(w_slices, axis=1)
        w_mm = np.ascontiguousarray(w_cat.T, dtype=np.float32)
        k_total = int(w_mm.shape[0])

        new_inits.extend(
            [
                helper.make_tensor(pad_name, TensorProto.INT64, [8], pad_spec_val),
                helper.make_tensor(zero_name, TensorProto.FLOAT, [], [0.0]),
                helper.make_tensor(axes_hw, TensorProto.INT64, [2], [2, 3]),
                helper.make_tensor(shp_flat, TensorProto.INT64, [3], [1, spatial_h * spatial_w, k_total]),
                helper.make_tensor(shp_nhwc, TensorProto.INT64, [4], [1, spatial_h, spatial_w, c_out]),
                numpy_helper.from_array(w_mm, name=w_mm_name),
            ]
        )
        replaced_inits.add(w_name)

        xp = f"{pfx}_xp"
        new_nodes.append(helper.make_node("Pad", [x_in, pad_name, zero_name], [xp], name=f"{pfx}_pad"))

        slice_outs: list[str] = []
        for s_idx, (kh, kw) in enumerate((kh, kw) for kh in kh_range for kw in (0, 1, 2)):
            h_start = 0 if spatial_h == 1 else kh
            st_name = f"{pfx}_st_{s_idx}"
            en_name = f"{pfx}_en_{s_idx}"
            s_out = f"{pfx}_sl_{s_idx}"
            new_inits.extend(
                [
                    helper.make_tensor(st_name, TensorProto.INT64, [2], [h_start, kw]),
                    helper.make_tensor(en_name, TensorProto.INT64, [2], [h_start + spatial_h, kw + spatial_w]),
                ]
            )
            new_nodes.append(
                helper.make_node("Slice", [xp, st_name, en_name, axes_hw], [s_out], name=f"{pfx}_slice_{s_idx}")
            )
            slice_outs.append(s_out)

        cat_out = f"{pfx}_cat"
        tp_in = f"{pfx}_tp_in"
        flat_in = f"{pfx}_flat_in"
        mm_out = f"{pfx}_mm"
        biased_out = f"{pfx}_biased" if b_name else mm_out
        nhwc_out = f"{pfx}_nhwc"

        new_nodes.extend(
            [
                helper.make_node("Concat", slice_outs, [cat_out], axis=1, name=f"{pfx}_concat"),
                helper.make_node("Transpose", [cat_out], [tp_in], perm=[0, 2, 3, 1], name=f"{pfx}_tp_in"),
                helper.make_node("Reshape", [tp_in, shp_flat], [flat_in], name=f"{pfx}_reshape_in"),
                helper.make_node("MatMul", [flat_in, w_mm_name], [mm_out], name=f"{node.name}_MatMul"),
            ]
        )
        if b_name:
            new_nodes.append(helper.make_node("Add", [mm_out, b_name], [biased_out], name=f"{pfx}_bias"))
        new_nodes.extend(
            [
                helper.make_node("Reshape", [biased_out, shp_nhwc], [nhwc_out], name=f"{pfx}_reshape_out"),
                helper.make_node("Transpose", [nhwc_out], [y_out], perm=[0, 3, 1, 2], name=f"{pfx}_tp_out"),
            ]
        )
        count += 1

    dropped_inits = replaced_inits - used_elsewhere
    del graph.node[:]
    graph.node.extend(new_nodes)
    del graph.value_info[:]
    if dropped_inits:
        kept_inits = [init for init in graph.initializer if init.name not in dropped_inits]
        del graph.initializer[:]
        graph.initializer.extend(kept_inits)
    graph.initializer.extend(new_inits)
    return count


def rewrite_rvc_enc_flow_conv1d_to_im2col_matmul(
    graph: onnx.GraphProto,
    *,
    scope_prefixes: tuple[str, ...] = ("/enc_p/", "/flow/"),
    max_kernel: int = 15,
    fp32_name_substrings: tuple[str, ...] = ("m_source", "cond_layer", "dec/cond"),
) -> int:
    """Lower RVC `/enc_p/` and `/flow/` 1D `Conv` nodes to shape-free `Im2Col + MatMul`.

    Excludes blocklisted FP32 layers (such as `cond_layer`) and mutates `graph` in place so
    downstream selective FP16 conversion preserves original scope prefixes.
    """
    init_map = {init.name: init for init in graph.initializer}
    matched_indices: set[int] = set()
    conv_meta: dict[int, tuple[int, int, int, int]] = {}

    for idx, node in enumerate(graph.node):
        name = node.name or ""
        if node.op_type != "Conv" or not name.startswith(scope_prefixes):
            continue
        if any(sub in name for sub in fp32_name_substrings):
            continue
        if len(node.input) < 2:
            continue
        w_init = init_map.get(node.input[1])
        if w_init is None or w_init.data_type != TensorProto.FLOAT or len(w_init.dims) != 3:
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
            continue
        strides = list(attrs.get("strides", [1]))
        pads = list(attrs.get("pads", [0, 0]))
        dilations = list(attrs.get("dilations", [1]))
        group = int(attrs.get("group", 1))
        if group != 1 or strides != [1] or len(pads) != 2 or len(dilations) != 1:
            continue
        k = int(w_init.dims[2])
        if k < 1 or k > max_kernel:
            continue
        matched_indices.add(idx)
        conv_meta[idx] = (k, int(pads[0]), int(pads[1]), int(dilations[0]))

    if not matched_indices:
        return 0

    used_elsewhere: set[str] = set()
    for idx, node in enumerate(graph.node):
        if idx in matched_indices:
            used_elsewhere.add(node.input[0])
            used_elsewhere.update(node.input[2:])
        else:
            used_elsewhere.update(node.input)

    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = []
    replaced_inits: set[str] = set()
    count = 0

    for idx, node in enumerate(graph.node):
        if idx not in matched_indices:
            new_nodes.append(node)
            continue

        k, pad_l, pad_r, dil = conv_meta[idx]
        w_name = node.input[1]
        w_arr = numpy_helper.to_array(init_map[w_name])
        b_name = node.input[2] if len(node.input) > 2 and node.input[2] else ""
        base_name = node.name or f"rvc_conv1d_{count}"
        pfx = f"{base_name}__im1d"
        replaced_inits.add(w_name)

        if k == 1 and pad_l == 0 and pad_r == 0:
            w_mm = np.ascontiguousarray(w_arr[:, :, 0].T, dtype=np.float32)
            w_mm_name = f"{pfx}_W_mm"
            new_inits.append(numpy_helper.from_array(w_mm, name=w_mm_name))
            tp_in = f"{pfx}_tpin"
            mm_out = f"{pfx}_mm"
            new_nodes.append(
                helper.make_node("Transpose", [node.input[0]], [tp_in], perm=[0, 2, 1], name=f"{pfx}_tpin")
            )
            new_nodes.append(helper.make_node("MatMul", [tp_in, w_mm_name], [mm_out], name=f"{pfx}_mm"))
        else:
            if pad_l > 0 or pad_r > 0:
                pad_name = f"{pfx}_pads"
                zero_name = f"{pfx}_zero"
                new_inits.extend(
                    [
                        helper.make_tensor(pad_name, TensorProto.INT64, [6], [0, 0, pad_l, 0, 0, pad_r]),
                        helper.make_tensor(zero_name, TensorProto.FLOAT, [], [0.0]),
                    ]
                )
                xp = f"{pfx}_xp"
                new_nodes.append(helper.make_node("Pad", [node.input[0], pad_name, zero_name], [xp], name=f"{pfx}_pad"))
            else:
                xp = node.input[0]

            ax2_name = f"{pfx}_ax2"
            new_inits.append(helper.make_tensor(ax2_name, TensorProto.INT64, [1], [2]))
            span = dil * (k - 1)
            slice_outs: list[str] = []
            for ki in range(k):
                st = ki * dil
                rem = span - st
                en = -rem if rem > 0 else _SLICE_END_INF
                st_n = f"{pfx}_st_{ki}"
                en_n = f"{pfx}_en_{ki}"
                s_out = f"{pfx}_sl_{ki}"
                new_inits.extend(
                    [
                        helper.make_tensor(st_n, TensorProto.INT64, [1], [st]),
                        helper.make_tensor(en_n, TensorProto.INT64, [1], [en]),
                    ]
                )
                new_nodes.append(helper.make_node("Slice", [xp, st_n, en_n, ax2_name], [s_out], name=f"{pfx}_sl_{ki}"))
                slice_outs.append(s_out)

            if k == 1:
                cat_out = slice_outs[0]
            else:
                cat_out = f"{pfx}_cat"
                new_nodes.append(helper.make_node("Concat", slice_outs, [cat_out], axis=1, name=f"{pfx}_cat"))

            w_cat = np.concatenate([w_arr[:, :, ki] for ki in range(k)], axis=1)
            w_mm = np.ascontiguousarray(w_cat.T, dtype=np.float32)
            w_mm_name = f"{pfx}_W_mm"
            new_inits.append(numpy_helper.from_array(w_mm, name=w_mm_name))

            tp_in = f"{pfx}_tpin"
            mm_out = f"{pfx}_mm"
            new_nodes.extend(
                [
                    helper.make_node("Transpose", [cat_out], [tp_in], perm=[0, 2, 1], name=f"{pfx}_tpin"),
                    helper.make_node("MatMul", [tp_in, w_mm_name], [mm_out], name=f"{pfx}_mm"),
                ]
            )

        cur = mm_out
        if b_name:
            b_out = f"{pfx}_biased"
            new_nodes.append(helper.make_node("Add", [cur, b_name], [b_out], name=f"{pfx}_bias"))
            cur = b_out
        new_nodes.append(helper.make_node("Transpose", [cur], [node.output[0]], perm=[0, 2, 1], name=f"{pfx}_tpout"))
        count += 1

    dropped_inits = replaced_inits - used_elsewhere
    del graph.node[:]
    graph.node.extend(new_nodes)
    del graph.value_info[:]
    if dropped_inits:
        kept_inits = [init for init in graph.initializer if init.name not in dropped_inits]
        del graph.initializer[:]
        graph.initializer.extend(kept_inits)
    graph.initializer.extend(new_inits)
    return count


def rewrite_rvc_dec_resblock_conv1d_to_im2col_matmul(
    graph: onnx.GraphProto,
    *,
    scope_prefixes: tuple[str, ...] = ("/dec/resblocks.",),
    min_channels: int = _MLX_DEC_IM2COL_MIN_CHANNELS,
    max_kernel: int = 15,
    fp32_name_substrings: tuple[str, ...] = ("m_source", "cond_layer", "dec/cond"),
) -> int:
    """Lower high-channel RVC decoder resblock 1D `Conv` nodes to NCL `Im2Col + MatMul` without `Transpose`.

    Targets compute-dense stage-0 resblocks (`C_in >= 256`, `C_out >= 256`, short `L`) while leaving
    long lower-channel decoder stages as native `Conv` to avoid `Slice`/`Concat` memory-bandwidth overhead.
    """
    init_map = {init.name: init for init in graph.initializer}
    matched_indices: set[int] = set()
    conv_meta: dict[int, tuple[int, int, int, int, int, int]] = {}

    for idx, node in enumerate(graph.node):
        name = node.name or ""
        if node.op_type != "Conv" or not name.startswith(scope_prefixes):
            continue
        if any(sub in name for sub in fp32_name_substrings):
            continue
        if len(node.input) < 2:
            continue
        w_init = init_map.get(node.input[1])
        if w_init is None or w_init.data_type != TensorProto.FLOAT or len(w_init.dims) != 3:
            continue
        c_out, c_in, k = (int(d) for d in w_init.dims)
        if c_out < min_channels or c_in < min_channels or k < 2 or k > max_kernel:
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
            continue
        strides = list(attrs.get("strides", [1]))
        pads = list(attrs.get("pads", [0, 0]))
        dilations = list(attrs.get("dilations", [1]))
        group = int(attrs.get("group", 1))
        if group != 1 or strides != [1] or len(pads) != 2 or len(dilations) != 1:
            continue
        matched_indices.add(idx)
        conv_meta[idx] = (c_out, c_in, k, int(pads[0]), int(pads[1]), int(dilations[0]))

    if not matched_indices:
        return 0

    used_elsewhere: set[str] = set()
    for idx, node in enumerate(graph.node):
        if idx in matched_indices:
            used_elsewhere.add(node.input[0])
            for b_inp in node.input[2:]:
                if b_inp and b_inp not in init_map:
                    used_elsewhere.add(b_inp)
        else:
            used_elsewhere.update(node.input)

    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = []
    replaced_inits: set[str] = set()
    count = 0

    for idx, node in enumerate(graph.node):
        if idx not in matched_indices:
            new_nodes.append(node)
            continue

        c_out, c_in, k, pad_l, pad_r, dil = conv_meta[idx]
        w_name = node.input[1]
        w_arr = numpy_helper.to_array(init_map[w_name]).astype(np.float32, copy=False)
        b_name = node.input[2] if len(node.input) > 2 and node.input[2] else ""
        base_name = node.name or f"rvc_dec_conv1d_{count}"
        pfx = f"{base_name}__im1d"
        replaced_inits.add(w_name)

        if pad_l > 0 or pad_r > 0:
            pad_name = f"{pfx}_pads"
            zero_name = f"{pfx}_zero"
            new_inits.extend(
                [
                    helper.make_tensor(pad_name, TensorProto.INT64, [6], [0, 0, pad_l, 0, 0, pad_r]),
                    helper.make_tensor(zero_name, TensorProto.FLOAT, [], [0.0]),
                ]
            )
            xp = f"{pfx}_xp"
            new_nodes.append(helper.make_node("Pad", [node.input[0], pad_name, zero_name], [xp], name=f"{pfx}_pad"))
        else:
            xp = node.input[0]

        ax2_name = f"{pfx}_ax2"
        new_inits.append(helper.make_tensor(ax2_name, TensorProto.INT64, [1], [2]))
        span = dil * (k - 1)
        slice_outs: list[str] = []
        for ki in range(k):
            st = ki * dil
            rem = span - st
            if st == 0 and rem == 0:
                slice_outs.append(xp)
                continue
            en = -rem if rem > 0 else _SLICE_END_INF
            st_n = f"{pfx}_st_{ki}"
            en_n = f"{pfx}_en_{ki}"
            s_out = f"{pfx}_sl_{ki}"
            new_inits.extend(
                [
                    helper.make_tensor(st_n, TensorProto.INT64, [1], [st]),
                    helper.make_tensor(en_n, TensorProto.INT64, [1], [en]),
                ]
            )
            new_nodes.append(helper.make_node("Slice", [xp, st_n, en_n, ax2_name], [s_out], name=f"{pfx}_sl_{ki}"))
            slice_outs.append(s_out)

        if len(slice_outs) == 1:
            cat_out = slice_outs[0]
        else:
            cat_out = f"{pfx}_cat"
            new_nodes.append(helper.make_node("Concat", slice_outs, [cat_out], axis=1, name=f"{pfx}_cat"))

        w_mm = np.ascontiguousarray(w_arr.transpose(0, 2, 1).reshape(c_out, k * c_in), dtype=np.float32)
        w_mm_name = f"{pfx}_W_mm"
        new_inits.append(numpy_helper.from_array(w_mm, name=w_mm_name))

        mm_out = f"{pfx}_mm" if b_name else node.output[0]
        new_nodes.append(helper.make_node("MatMul", [w_mm_name, cat_out], [mm_out], name=f"{pfx}_mm"))
        if b_name:
            if b_name in init_map:
                replaced_inits.add(b_name)
                b_col = np.ascontiguousarray(
                    numpy_helper.to_array(init_map[b_name]).astype(np.float32, copy=False).reshape(1, c_out, 1)
                )
                b_col_name = f"{pfx}_b_col"
                new_inits.append(numpy_helper.from_array(b_col, name=b_col_name))
                new_nodes.append(helper.make_node("Add", [mm_out, b_col_name], [node.output[0]], name=f"{pfx}_bias"))
            else:
                b_shp_name = f"{pfx}_bshp"
                b_3d = f"{pfx}_b3d"
                new_inits.append(helper.make_tensor(b_shp_name, TensorProto.INT64, [3], [1, c_out, 1]))
                new_nodes.append(helper.make_node("Reshape", [b_name, b_shp_name], [b_3d], name=f"{pfx}_b_rshp"))
                new_nodes.append(helper.make_node("Add", [mm_out, b_3d], [node.output[0]], name=f"{pfx}_bias"))
        count += 1

    dropped_inits = replaced_inits - used_elsewhere
    del graph.node[:]
    graph.node.extend(new_nodes)
    del graph.value_info[:]
    if dropped_inits:
        kept_inits = [init for init in graph.initializer if init.name not in dropped_inits]
        del graph.initializer[:]
        graph.initializer.extend(kept_inits)
    graph.initializer.extend(new_inits)
    return count


def rewrite_static_bigru_to_unrolled(
    graph: onnx.GraphProto,
    *,
    seq_len: int,
    max_seq_len: int = 256,
    max_fan: int = 8,
) -> int:
    """Unroll static-length FP32 bidirectional `GRU` (`linear_before_reset=1`) into parallel batched ONNX ops.

    Computes the input projection `X @ W^T + Wb` across all frames and both directions in one
    batched `MatMul`, then advances forward and reverse hidden states together across `seq_len` steps.
    Uses tree `Split`/`Concat` with fan-out/fan-in capped at `max_fan` to stay within WebGPU's
    `maxStorageBuffersPerShaderStage = 16` limit.
    """
    if seq_len <= 0 or seq_len > max_seq_len or max_fan < 2:
        return 0

    init_map = {init.name: init for init in graph.initializer}
    prod_map = {out: node for node in graph.node for out in node.output if out}
    consumer_count: dict[str, int] = {}
    for out in graph.output:
        if out.name:
            consumer_count[out.name] = consumer_count.get(out.name, 0) + 1
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumer_count[inp] = consumer_count.get(inp, 0) + 1

    vi_shapes: dict[str, list[int]] = {}
    for vi in list(graph.input) + list(graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            dims = [int(d.dim_value) for d in vi.type.tensor_type.shape.dim]
            if dims and all(d > 0 for d in dims):
                vi_shapes[vi.name] = dims

    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = []
    rewritten = 0
    for node in graph.node:
        if node.op_type != "GRU":
            new_nodes.append(node)
            continue

        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        direction_raw = attrs.get("direction", b"forward")
        direction = direction_raw.decode("utf-8") if isinstance(direction_raw, bytes) else str(direction_raw)
        if direction != "bidirectional":
            new_nodes.append(node)
            continue
        if int(attrs.get("linear_before_reset", 0)) != 1:
            new_nodes.append(node)
            continue
        if "clip" in attrs or int(attrs.get("layout", 0)) != 0:
            new_nodes.append(node)
            continue
        if "activations" in attrs:
            raw_acts = attrs["activations"]
            acts = [a.decode("utf-8").lower() if isinstance(a, bytes) else str(a).lower() for a in raw_acts]
            if acts != ["sigmoid", "tanh", "sigmoid", "tanh"]:
                new_nodes.append(node)
                continue
        if "hidden_size" not in attrs:
            new_nodes.append(node)
            continue
        hidden_size = int(attrs["hidden_size"])
        if hidden_size <= 0:
            new_nodes.append(node)
            continue

        if len(node.input) < 3 or not node.input[0] or not node.input[1] or not node.input[2]:
            new_nodes.append(node)
            continue
        x_name, w_name, r_name = node.input[0], node.input[1], node.input[2]
        b_name = node.input[3] if len(node.input) > 3 and node.input[3] else ""
        seq_name = node.input[4] if len(node.input) > 4 and node.input[4] else ""
        h0_name = node.input[5] if len(node.input) > 5 and node.input[5] else ""
        if seq_name:
            new_nodes.append(node)
            continue
        if len(node.output) < 1 or not node.output[0]:
            new_nodes.append(node)
            continue
        y_name = node.output[0]
        yh_name = node.output[1] if len(node.output) > 1 and node.output[1] else ""
        if yh_name and consumer_count.get(yh_name, 0) > 0:
            new_nodes.append(node)
            continue
        if w_name not in init_map or r_name not in init_map:
            new_nodes.append(node)
            continue

        W = numpy_helper.to_array(init_map[w_name])
        R = numpy_helper.to_array(init_map[r_name])
        if W.dtype != np.float32 or R.dtype != np.float32:
            new_nodes.append(node)
            continue
        if W.ndim != 3 or W.shape[0] != 2 or W.shape[1] != 3 * hidden_size:
            new_nodes.append(node)
            continue
        input_size = int(W.shape[2])
        if R.shape != (2, 3 * hidden_size, hidden_size):
            new_nodes.append(node)
            continue

        if x_name in vi_shapes and vi_shapes[x_name] != [seq_len, 1, input_size]:
            new_nodes.append(node)
            continue

        if b_name:
            if b_name not in init_map:
                new_nodes.append(node)
                continue
            bias = numpy_helper.to_array(init_map[b_name])
            if bias.dtype != np.float32 or bias.shape != (2, 6 * hidden_size):
                new_nodes.append(node)
                continue
        else:
            bias = np.zeros((2, 6 * hidden_size), dtype=np.float32)

        if not h0_name:
            h0_arr = np.zeros((2, 1, hidden_size), dtype=np.float32)
        elif h0_name in init_map:
            h0_raw = numpy_helper.to_array(init_map[h0_name])
            if h0_raw.dtype != np.float32 or h0_raw.shape != (2, 1, hidden_size):
                new_nodes.append(node)
                continue
            h0_arr = h0_raw
        else:
            h0_prod = prod_map.get(h0_name)
            if h0_prod is None or h0_prod.op_type != "ConstantOfShape":
                new_nodes.append(node)
                continue
            is_zero = True
            for attr in h0_prod.attribute:
                if attr.name == "value":
                    if not attr.HasField("t") or attr.t.data_type != TensorProto.FLOAT:
                        is_zero = False
                    else:
                        is_zero = bool(np.all(numpy_helper.to_array(attr.t) == 0))
                    break
            if not is_zero:
                new_nodes.append(node)
                continue
            h0_arr = np.zeros((2, 1, hidden_size), dtype=np.float32)

        pfx = f"__bigru_unroll_{rewritten}"
        w_t = np.ascontiguousarray(np.transpose(W, (0, 2, 1)))
        # Pre-fold Rb for update/reset gates into Wb so each step runs one batched Add+Sigmoid.
        wb_raw = bias[:, : 3 * hidden_size].copy()
        wb_raw[:, : 2 * hidden_size] += bias[:, 3 * hidden_size : 5 * hidden_size]
        wb = np.ascontiguousarray(wb_raw.reshape(2, 1, 3 * hidden_size))
        r_t = np.ascontiguousarray(np.transpose(R, (0, 2, 1)))
        rb_h = np.ascontiguousarray(bias[:, 5 * hidden_size : 6 * hidden_size].reshape(2, 1, hidden_size))

        new_inits.extend(
            [
                numpy_helper.from_array(w_t, f"{pfx}_WT"),
                numpy_helper.from_array(wb, f"{pfx}_Wb"),
                numpy_helper.from_array(r_t, f"{pfx}_RT"),
                numpy_helper.from_array(rb_h, f"{pfx}_Rb_h"),
                numpy_helper.from_array(np.ascontiguousarray(h0_arr), f"{pfx}_h0"),
                numpy_helper.from_array(np.arange(seq_len - 1, -1, -1, dtype=np.int64), f"{pfx}_rev"),
                numpy_helper.from_array(np.array([1, seq_len, input_size], dtype=np.int64), f"{pfx}_s1TI"),
                numpy_helper.from_array(np.array([2 * hidden_size, hidden_size], dtype=np.int64), f"{pfx}_sp2h_h"),
                numpy_helper.from_array(np.array([hidden_size, hidden_size], dtype=np.int64), f"{pfx}_sp_h_h"),
                numpy_helper.from_array(np.array([1, 1], dtype=np.int64), f"{pfx}_sp2"),
                numpy_helper.from_array(np.array([seq_len, 2, 1, hidden_size], dtype=np.int64), f"{pfx}_sout"),
            ]
        )

        new_nodes.extend(
            [
                helper.make_node("Gather", [x_name, f"{pfx}_rev"], [f"{pfx}_xr"], axis=0, name=f"{pfx}_gather_xr"),
                helper.make_node("Reshape", [x_name, f"{pfx}_s1TI"], [f"{pfx}_xfb"], name=f"{pfx}_reshape_xf"),
                helper.make_node("Reshape", [f"{pfx}_xr", f"{pfx}_s1TI"], [f"{pfx}_xrb"], name=f"{pfx}_reshape_xr"),
                helper.make_node(
                    "Concat", [f"{pfx}_xfb", f"{pfx}_xrb"], [f"{pfx}_x2"], axis=0, name=f"{pfx}_concat_x2"
                ),
                helper.make_node("MatMul", [f"{pfx}_x2", f"{pfx}_WT"], [f"{pfx}_xw0"], name=f"{pfx}_matmul_xw"),
                helper.make_node("Add", [f"{pfx}_xw0", f"{pfx}_Wb"], [f"{pfx}_xw"], name=f"{pfx}_add_wb"),
                helper.make_node(
                    "Split",
                    [f"{pfx}_xw", f"{pfx}_sp2h_h"],
                    [f"{pfx}_xwzr", f"{pfx}_xwh"],
                    axis=2,
                    name=f"{pfx}_split_xw",
                ),
            ]
        )
        xwzr_t = _append_tree_split_to_unit_slices(
            new_nodes, new_inits, f"{pfx}_xwzr", seq_len, axis=1, prefix=f"{pfx}_tszr", max_fan=max_fan
        )
        xwh_t = _append_tree_split_to_unit_slices(
            new_nodes, new_inits, f"{pfx}_xwh", seq_len, axis=1, prefix=f"{pfx}_tsh", max_fan=max_fan
        )

        hp = f"{pfx}_h0"
        hs: list[str] = []
        for t in range(seq_len):
            new_nodes.extend(
                [
                    helper.make_node("MatMul", [hp, f"{pfx}_RT"], [f"{pfx}_hr0_{t}"], name=f"{pfx}_mm_r_{t}"),
                    helper.make_node(
                        "Split",
                        [f"{pfx}_hr0_{t}", f"{pfx}_sp2h_h"],
                        [f"{pfx}_hrzr_{t}", f"{pfx}_hrh0_{t}"],
                        axis=2,
                        name=f"{pfx}_sp_hr_{t}",
                    ),
                    helper.make_node("Add", [xwzr_t[t], f"{pfx}_hrzr_{t}"], [f"{pfx}_zrp_{t}"], name=f"{pfx}_zrp_{t}"),
                    helper.make_node("Sigmoid", [f"{pfx}_zrp_{t}"], [f"{pfx}_zr_{t}"], name=f"{pfx}_zr_{t}"),
                    helper.make_node(
                        "Split",
                        [f"{pfx}_zr_{t}", f"{pfx}_sp_h_h"],
                        [f"{pfx}_z_{t}", f"{pfx}_r_{t}"],
                        axis=2,
                        name=f"{pfx}_sp_zr_{t}",
                    ),
                    helper.make_node(
                        "Add", [f"{pfx}_hrh0_{t}", f"{pfx}_Rb_h"], [f"{pfx}_hrh_{t}"], name=f"{pfx}_rbh_{t}"
                    ),
                    helper.make_node(
                        "Mul", [f"{pfx}_r_{t}", f"{pfx}_hrh_{t}"], [f"{pfx}_rh_{t}"], name=f"{pfx}_rh_{t}"
                    ),
                    helper.make_node("Add", [xwh_t[t], f"{pfx}_rh_{t}"], [f"{pfx}_np_{t}"], name=f"{pfx}_np_{t}"),
                    helper.make_node("Tanh", [f"{pfx}_np_{t}"], [f"{pfx}_n_{t}"], name=f"{pfx}_n_{t}"),
                    helper.make_node("Sub", [hp, f"{pfx}_n_{t}"], [f"{pfx}_hd_{t}"], name=f"{pfx}_hd_{t}"),
                    helper.make_node(
                        "Mul", [f"{pfx}_z_{t}", f"{pfx}_hd_{t}"], [f"{pfx}_zhd_{t}"], name=f"{pfx}_zhd_{t}"
                    ),
                    helper.make_node("Add", [f"{pfx}_n_{t}", f"{pfx}_zhd_{t}"], [f"{pfx}_h_{t}"], name=f"{pfx}_h_{t}"),
                ]
            )
            hp = f"{pfx}_h_{t}"
            hs.append(hp)

        h2_name = _append_tree_concat(new_nodes, hs, axis=1, prefix=f"{pfx}_tch", max_fan=max_fan)
        new_nodes.extend(
            [
                helper.make_node(
                    "Split",
                    [h2_name, f"{pfx}_sp2"],
                    [f"{pfx}_Hf", f"{pfx}_Hrr"],
                    axis=0,
                    name=f"{pfx}_split_dir",
                ),
                helper.make_node(
                    "Gather", [f"{pfx}_Hrr", f"{pfx}_rev"], [f"{pfx}_Hr"], axis=1, name=f"{pfx}_gather_hr"
                ),
                helper.make_node(
                    "Concat", [f"{pfx}_Hf", f"{pfx}_Hr"], [f"{pfx}_Hcat"], axis=0, name=f"{pfx}_concat_out"
                ),
                helper.make_node(
                    "Transpose", [f"{pfx}_Hcat"], [f"{pfx}_Htp"], perm=[1, 0, 2], name=f"{pfx}_transpose_out"
                ),
                helper.make_node("Reshape", [f"{pfx}_Htp", f"{pfx}_sout"], [y_name], name=f"{pfx}_reshape_out"),
            ]
        )
        rewritten += 1

    if rewritten > 0:
        graph.initializer.extend(new_inits)
        del graph.node[:]
        graph.node.extend(new_nodes)
        del graph.value_info[:]
        prune_dead_nodes(graph)
    return rewritten


def optimize_static_onnx_basic(
    model: onnx.ModelProto,
    static_inputs: list[onnx.ValueInfoProto],
    extra_inits: list[onnx.TensorProto] | None = None,
) -> onnx.ModelProto:
    """Fold static shape chains and fuse LayerNorm via ORT_ENABLE_BASIC before selective FP16."""
    opset = max(17, _model_default_opset(model))
    has_default_opset = False
    for entry in model.opset_import:
        if entry.domain in ("", "ai.onnx"):
            entry.version = opset
            has_default_opset = True
    if not has_default_opset:
        model.opset_import.append(helper.make_opsetid("", opset))
    model.ir_version = max(8, int(model.ir_version))

    del model.graph.input[:]
    model.graph.input.extend(static_inputs)
    if extra_inits:
        existing = {init.name for init in model.graph.initializer}
        for init in extra_inits:
            if init.name not in existing:
                model.graph.initializer.append(init)
                existing.add(init.name)
    if opset >= 18:
        new_inits: list[onnx.TensorProto] = []
        _normalize_reduce_axes_for_opset18(list(model.graph.node), new_inits, opset)
        if new_inits:
            model.graph.initializer.extend(new_inits)

    try:
        with tempfile.TemporaryDirectory() as td:
            opt_path = Path(td) / "static_basic.onnx"
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.intra_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            so.optimized_model_filepath = str(opt_path)
            _ = ort.InferenceSession(model.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
            return onnx.load(str(opt_path))
    except Exception as exc:
        logger.debug("Static ORT_ENABLE_BASIC pre-optimization skipped (%s).", exc)
        return model


_RNG_OPS = frozenset({"RandomNormalLike", "RandomUniformLike", "RandomNormal", "RandomUniform"})


def _collect_graph_dtypes_and_shapes(model: onnx.ModelProto) -> tuple[dict[str, int], dict[str, list[int]]]:
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:
        inferred = model
    g = inferred.graph
    dtypes: dict[str, int] = {}
    shapes: dict[str, list[int]] = {}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        if vi.type.HasField("tensor_type"):
            tt = vi.type.tensor_type
            if tt.elem_type:
                dtypes[vi.name] = int(tt.elem_type)
            if tt.HasField("shape"):
                dims = [int(d.dim_value) if d.HasField("dim_value") else -1 for d in tt.shape.dim]
                if dims and all(d > 0 for d in dims):
                    shapes[vi.name] = dims
    for init in g.initializer:
        dtypes[init.name] = int(init.data_type)
        shapes[init.name] = [int(d) for d in init.dims]
    for node in g.node:
        if not node.output or not node.output[0]:
            continue
        out_name = node.output[0]
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    dtypes[out_name] = int(attr.t.data_type)
                    shapes[out_name] = [int(d) for d in attr.t.dims]
                    break
        elif node.op_type == "ConstantOfShape":
            dt = int(TensorProto.FLOAT)
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    dt = int(attr.t.data_type)
                    break
            dtypes[out_name] = dt
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to":
                    dtypes[out_name] = int(attr.i)
                    break
    return dtypes, shapes


def rewrite_webgpu_cpu_fallback_nodes(model: onnx.ModelProto) -> int:
    """Replace `Random*` ops with an in-graph GPU PRNG for WebGPU Graph Capture compatibility.

    Uses a deterministic seed table plus a golden-ratio phase state
    (`prev_rng_phase: float32[1]` -> `next_rng_phase: float32[1]`) and Box-Muller transform.
    Returns the number of rewritten RNG nodes.
    """
    g = model.graph
    rng_nodes = [n for n in g.node if n.op_type in _RNG_OPS]
    if not rng_nodes:
        return 0

    dtypes, shapes = _collect_graph_dtypes_and_shapes(model)
    rng_shapes: dict[str, list[int]] = {}
    missing_like_inputs: list[str] = []
    for rn in rng_nodes:
        out_name = rn.output[0]
        if rn.op_type in ("RandomNormal", "RandomUniform"):
            shape_attr = next((a for a in rn.attribute if a.name == "shape"), None)
            if shape_attr is not None:
                rng_shapes[out_name] = [int(d) for d in shape_attr.ints]
        elif rn.input and rn.input[0]:
            shp = shapes.get(rn.input[0])
            if shp:
                rng_shapes[out_name] = list(shp)
            elif rn.input[0] not in missing_like_inputs:
                missing_like_inputs.append(rn.input[0])

    if missing_like_inputs:
        probe_model = onnx.ModelProto()
        probe_model.CopyFrom(model)
        existing_outs = {o.name for o in probe_model.graph.output}
        for tname in missing_like_inputs:
            if tname not in existing_outs:
                probe_model.graph.output.append(helper.make_tensor_value_info(tname, TensorProto.FLOAT, None))
                existing_outs.add(tname)
        so_cpu = ort.SessionOptions()
        so_cpu.log_severity_level = 3
        so_cpu.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so_cpu.intra_op_num_threads = 1
        cpu_sess = ort.InferenceSession(
            probe_model.SerializeToString(), sess_options=so_cpu, providers=["CPUExecutionProvider"]
        )
        feed: dict[str, np.ndarray] = {}
        for inp in cpu_sess.get_inputs():
            shp = [int(d) if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
            np_dt: Any = np.float32
            if inp.type == "tensor(int64)":
                np_dt = np.int64
            elif inp.type == "tensor(float16)":
                np_dt = np.float16
            elif inp.type == "tensor(bool)":
                np_dt = np.bool_
            feed[inp.name] = np.zeros(shp, dtype=np_dt)
        probed = cpu_sess.run(missing_like_inputs, feed)
        probed_shapes = {
            name: [int(d) for d in np.asarray(arr).shape] for name, arr in zip(missing_like_inputs, probed, strict=True)
        }
        for rn in rng_nodes:
            out_name = rn.output[0]
            if out_name not in rng_shapes and rn.input and rn.input[0] in probed_shapes:
                rng_shapes[out_name] = probed_shapes[rn.input[0]]

    # Skip RNG replacement if any node's static shape cannot be determined.
    if not all(rn.output[0] in rng_shapes for rn in rng_nodes):
        return 0

    g.input.append(helper.make_tensor_value_info("prev_rng_phase", TensorProto.FLOAT, [1]))
    g.output.append(helper.make_tensor_value_info("next_rng_phase", TensorProto.FLOAT, [1]))
    g.initializer.extend(
        [
            numpy_helper.from_array(np.array([0.38196601125], dtype=np.float32), "__wgpu_rng_step"),
            numpy_helper.from_array(np.array([0.61803398875], dtype=np.float32), "__wgpu_rng_phi"),
            numpy_helper.from_array(np.array([1e-6], dtype=np.float32), "__wgpu_rng_eps"),
            numpy_helper.from_array(np.array([-2.0], dtype=np.float32), "__wgpu_rng_neg2"),
            numpy_helper.from_array(np.array([2.0 * math.pi], dtype=np.float32), "__wgpu_rng_2pi"),
        ]
    )
    new_nodes: list[onnx.NodeProto] = [
        helper.make_node("Add", ["prev_rng_phase", "__wgpu_rng_step"], ["__wgpu_rng_adv"], name="__wgpu_rng_adv"),
        helper.make_node("Floor", ["__wgpu_rng_adv"], ["__wgpu_rng_adv_fl"], name="__wgpu_rng_adv_fl"),
        helper.make_node("Sub", ["__wgpu_rng_adv", "__wgpu_rng_adv_fl"], ["next_rng_phase"], name="__wgpu_rng_adv_mod"),
    ]

    rng_gen = np.random.default_rng(0x57475055)
    n_rng = 0
    for node in g.node:
        if node.op_type in _RNG_OPS:
            out_name = node.output[0]
            shp = rng_shapes[out_name]
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            default_dt = dtypes.get(node.input[0], int(TensorProto.FLOAT)) if node.input else int(TensorProto.FLOAT)
            target_dt = int(attrs.get("dtype", default_dt))
            if node.op_type in ("RandomUniformLike", "RandomUniform"):
                low = float(attrs.get("low", 0.0))
                high = float(attrs.get("high", 1.0))
                p = f"__wgpu_ru_{n_rng}"
                u0_name = f"{p}_u0"
                g.initializer.append(
                    numpy_helper.from_array(rng_gen.uniform(0.0, 1.0, size=shp).astype(np.float32), u0_name)
                )
                new_nodes.extend(
                    [
                        helper.make_node("Add", [u0_name, "next_rng_phase"], [f"{p}_s"], name=f"{p}_s"),
                        helper.make_node("Floor", [f"{p}_s"], [f"{p}_f"], name=f"{p}_f"),
                    ]
                )
                need_post = abs(low) > 0.0 or abs(high - 1.0) > 0.0 or target_dt != TensorProto.FLOAT
                base_out = f"{p}_u" if need_post else out_name
                new_nodes.append(helper.make_node("Sub", [f"{p}_s", f"{p}_f"], [base_out], name=f"{p}_sub"))
                cur = base_out
                if abs(high - low - 1.0) > 0.0:
                    sc_name = f"{p}_span"
                    g.initializer.append(numpy_helper.from_array(np.array([high - low], dtype=np.float32), sc_name))
                    nxt = f"{p}_sc" if (abs(low) > 0.0 or target_dt != TensorProto.FLOAT) else out_name
                    new_nodes.append(helper.make_node("Mul", [cur, sc_name], [nxt], name=nxt))
                    cur = nxt
                if abs(low) > 0.0:
                    lo_name = f"{p}_low"
                    g.initializer.append(numpy_helper.from_array(np.array([low], dtype=np.float32), lo_name))
                    nxt = f"{p}_lo" if target_dt != TensorProto.FLOAT else out_name
                    new_nodes.append(helper.make_node("Add", [cur, lo_name], [nxt], name=nxt))
                    cur = nxt
                if target_dt != TensorProto.FLOAT and cur != out_name:
                    new_nodes.append(helper.make_node("Cast", [cur], [out_name], to=target_dt, name=f"{p}_cast"))
            else:
                mean = float(attrs.get("mean", 0.0))
                scale = float(attrs.get("scale", 1.0))
                p = f"__wgpu_rn_{n_rng}"
                u1_init = f"{p}_u1_0"
                u2_init = f"{p}_u2_0"
                g.initializer.extend(
                    [
                        numpy_helper.from_array(rng_gen.uniform(0.0, 1.0, size=shp).astype(np.float32), u1_init),
                        numpy_helper.from_array(rng_gen.uniform(0.0, 1.0, size=shp).astype(np.float32), u2_init),
                    ]
                )
                need_post = abs(mean) > 0.0 or abs(scale - 1.0) > 0.0 or target_dt != TensorProto.FLOAT
                z_out = f"{p}_z" if need_post else out_name
                new_nodes.extend(
                    [
                        helper.make_node("Add", [u1_init, "next_rng_phase"], [f"{p}_s1"], name=f"{p}_s1"),
                        helper.make_node("Floor", [f"{p}_s1"], [f"{p}_f1"], name=f"{p}_f1"),
                        helper.make_node("Sub", [f"{p}_s1", f"{p}_f1"], [f"{p}_u1r"], name=f"{p}_u1r"),
                        helper.make_node("Max", [f"{p}_u1r", "__wgpu_rng_eps"], [f"{p}_u1"], name=f"{p}_u1"),
                        helper.make_node("Mul", ["next_rng_phase", "__wgpu_rng_phi"], [f"{p}_ph2"], name=f"{p}_ph2"),
                        helper.make_node("Add", [u2_init, f"{p}_ph2"], [f"{p}_s2"], name=f"{p}_s2"),
                        helper.make_node("Floor", [f"{p}_s2"], [f"{p}_f2"], name=f"{p}_f2"),
                        helper.make_node("Sub", [f"{p}_s2", f"{p}_f2"], [f"{p}_u2"], name=f"{p}_u2"),
                        helper.make_node("Log", [f"{p}_u1"], [f"{p}_log"], name=f"{p}_log"),
                        helper.make_node("Mul", [f"{p}_log", "__wgpu_rng_neg2"], [f"{p}_m2l"], name=f"{p}_m2l"),
                        helper.make_node("Sqrt", [f"{p}_m2l"], [f"{p}_rad"], name=f"{p}_rad"),
                        helper.make_node("Mul", [f"{p}_u2", "__wgpu_rng_2pi"], [f"{p}_ang"], name=f"{p}_ang"),
                        helper.make_node("Cos", [f"{p}_ang"], [f"{p}_cos"], name=f"{p}_cos"),
                        helper.make_node("Mul", [f"{p}_rad", f"{p}_cos"], [z_out], name=f"{p}_out"),
                    ]
                )
                cur = z_out
                if abs(scale - 1.0) > 0.0:
                    sc_name = f"{p}_scale"
                    g.initializer.append(numpy_helper.from_array(np.array([scale], dtype=np.float32), sc_name))
                    nxt = f"{p}_sc" if (abs(mean) > 0.0 or target_dt != TensorProto.FLOAT) else out_name
                    new_nodes.append(helper.make_node("Mul", [cur, sc_name], [nxt], name=nxt))
                    cur = nxt
                if abs(mean) > 0.0:
                    mn_name = f"{p}_mean"
                    g.initializer.append(numpy_helper.from_array(np.array([mean], dtype=np.float32), mn_name))
                    nxt = f"{p}_mn" if target_dt != TensorProto.FLOAT else out_name
                    new_nodes.append(helper.make_node("Add", [cur, mn_name], [nxt], name=nxt))
                    cur = nxt
                if target_dt != TensorProto.FLOAT and cur != out_name:
                    new_nodes.append(helper.make_node("Cast", [cur], [out_name], to=target_dt, name=f"{p}_cast"))
            n_rng += 1
        else:
            new_nodes.append(node)

    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    prune_dead_nodes(g)
    return n_rng


_UNARY_4D_ISLAND_OPS = frozenset(
    {
        "LeakyRelu",
        "Relu",
        "Tanh",
        "Sigmoid",
        "Erf",
        "Clip",
        "Cast",
        "Identity",
        "InstanceNormalization",
        "Sqrt",
        "Exp",
        "Abs",
        "Neg",
        "Sin",
        "Cos",
    }
)
_BINARY_4D_ISLAND_OPS = frozenset({"Add", "Sub", "Mul", "Div", "Pow", "Max", "Min"})


def _is_inline_init(init: onnx.TensorProto) -> bool:
    return init.data_location != TensorProto.EXTERNAL


def trim_static_pos_conv_embed(graph: onnx.GraphProto, *, seq_len: int) -> int:
    """Slice zero-padded dead kernel taps from static-shape `pos_conv_embed` grouped 1D `Conv`.

    Returns the number of trimmed nodes. Safe no-op when `seq_len` is wide enough to touch every
    kernel tap (e.g. `seq_len >= 64` for `k=128, pads=[64, 64]`) or when weights are external.
    """
    if seq_len <= 0:
        return 0
    init_map = {init.name: init for init in graph.initializer if init.name}
    trimmed = 0

    for idx, node in enumerate(graph.node):
        if (
            node.op_type != "Conv"
            or node.domain not in ("", "ai.onnx")
            or "pos_conv_embed" not in (node.name or "")
            or len(node.input) < 2
        ):
            continue
        w_init = init_map.get(node.input[1])
        if w_init is None or not _is_inline_init(w_init) or len(w_init.dims) != 3:
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
            continue
        if list(attrs.get("strides", [1])) != [1] or list(attrs.get("dilations", [1])) != [1]:
            continue
        pads = list(attrs.get("pads", [0, 0]))
        if len(pads) != 2:
            continue

        w_arr = numpy_helper.to_array(w_init)
        if w_arr.ndim != 3:
            continue
        k = int(w_arr.shape[2])
        pad_l, pad_r = int(pads[0]), int(pads[1])
        l_out = seq_len + pad_l + pad_r - k + 1
        if l_out <= 0:
            continue
        ki_min = max(0, pad_l - (l_out - 1))
        ki_max = min(k - 1, pad_l + seq_len - 1)
        if ki_min > ki_max or (ki_min == 0 and ki_max == k - 1):
            continue

        w_trim = np.ascontiguousarray(w_arr[:, :, ki_min : ki_max + 1])
        new_k = int(w_trim.shape[2])
        new_pad_l = pad_l - ki_min
        new_pad_r = l_out - 1 - seq_len - new_pad_l + new_k
        w_new_name = f"{node.input[1]}__trim_{idx}"
        graph.initializer.append(numpy_helper.from_array(w_trim, name=w_new_name))
        node.input[1] = w_new_name
        for attr in list(node.attribute):
            if attr.name in ("kernel_shape", "pads"):
                node.attribute.remove(attr)
        node.attribute.append(helper.make_attribute("kernel_shape", [new_k]))
        node.attribute.append(helper.make_attribute("pads", [new_pad_l, new_pad_r]))
        trimmed += 1

    if trimmed > 0:
        del graph.value_info[:]
        prune_dead_nodes(graph)
    return trimmed


def promote_1d_conv_islands_to_2d(model: onnx.ModelProto) -> int:
    """Promote contiguous 1D `Conv`/`ConvTranspose` chains to 4D `[N, C, 1, L]` (`OIHW`) islands.

    Propagates 4D layout across adjacent elementwise, `Pad`, `Split`, `Concat`, and `Slice` ops
    so `WebGpuExecutionProvider` hits its 4D-only `Im2ColMatMul` fast path without inserting
    per-layer `Unsqueeze`/`Squeeze`/`Transpose` boundaries.
    """
    g = model.graph
    _, shapes = _collect_graph_dtypes_and_shapes(model)
    init_map = {init.name: init for init in g.initializer if init.name}
    defined_3d: set[str] = {inp.name for inp in g.input if inp.name} | set(init_map.keys())
    t4_of: dict[str, str] = {}
    promoted_weights: dict[str, str] = {}
    ax2_name = "__wgpu_island2d_ax2"
    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = []
    count = 0

    def _get_4d(t3: str, tag: str) -> str:
        if t3 in t4_of:
            return t4_of[t3]
        init = init_map.get(t3)
        if init is not None and _is_inline_init(init):
            arr = numpy_helper.to_array(init)
            if arr.ndim == 3:
                arr4 = np.ascontiguousarray(arr[:, :, np.newaxis, :])
            elif arr.ndim == 2:
                arr4 = np.ascontiguousarray(arr[np.newaxis, :, np.newaxis, :])
            else:
                arr4 = arr
            c4 = f"{t3}__init4d_{len(new_inits)}"
            new_inits.append(numpy_helper.from_array(arr4, name=c4))
            t4_of[t3] = c4
            return c4
        u4 = f"{tag}__u4_{len(t4_of)}"
        new_nodes.append(helper.make_node("Unsqueeze", [t3, ax2_name], [u4], name=u4))
        t4_of[t3] = u4
        return u4

    def _ensure_3d(t3: str) -> str:
        if not t3 or t3 in defined_3d or t3 not in t4_of:
            return t3
        new_nodes.append(helper.make_node("Squeeze", [t4_of[t3], ax2_name], [t3], name=f"{t3}__sq3d"))
        defined_3d.add(t3)
        return t3

    def _ok_for_4d(t_name: str) -> bool:
        if t_name in t4_of:
            return True
        init = init_map.get(t_name)
        if init is not None:
            return _is_inline_init(init) and len(init.dims) <= 3
        shp = shapes.get(t_name)
        return shp is not None and len(shp) in (0, 1, 3)

    def _lift_binary_operand(t_name: str, tag: str) -> str:
        if t_name in t4_of:
            return t4_of[t_name]
        init = init_map.get(t_name)
        if init is not None:
            if len(init.dims) in (2, 3):
                return _get_4d(t_name, tag)
            return t_name
        shp = shapes.get(t_name)
        if shp is not None and len(shp) == 3:
            return _get_4d(t_name, tag)
        return _ensure_3d(t_name)

    def _extract_1d_conv_attrs(node: onnx.NodeProto, w_dims: Sequence[int]) -> dict[str, Any] | None:
        attrs_raw = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        allowed = {"kernel_shape", "strides", "pads", "dilations", "group", "auto_pad"}
        if node.op_type == "ConvTranspose":
            allowed.add("output_padding")
        if any(k not in allowed for k in attrs_raw):
            return None
        auto_pad = attrs_raw.get("auto_pad", b"NOTSET")
        if isinstance(auto_pad, bytes):
            auto_pad_str = auto_pad.decode("utf-8", errors="ignore")
        else:
            auto_pad_str = str(auto_pad)
        if auto_pad_str != "NOTSET":
            return None
        k = list(attrs_raw.get("kernel_shape", [int(w_dims[2])]))
        s = list(attrs_raw.get("strides", [1]))
        p = list(attrs_raw.get("pads", [0, 0]))
        d = list(attrs_raw.get("dilations", [1]))
        if len(k) != 1 or len(s) != 1 or len(p) != 2 or len(d) != 1:
            return None
        conv_attrs: dict[str, Any] = {
            "kernel_shape": [1, int(k[0])],
            "strides": [1, int(s[0])],
            "pads": [0, int(p[0]), 0, int(p[1])],
            "dilations": [1, int(d[0])],
            "group": int(attrs_raw.get("group", 1)),
        }
        if node.op_type == "ConvTranspose" and "output_padding" in attrs_raw:
            out_pad = list(attrs_raw["output_padding"])
            if len(out_pad) != 1:
                return None
            if int(out_pad[0]) != 0:
                conv_attrs["output_padding"] = [0, int(out_pad[0])]
        return conv_attrs

    for idx, n in enumerate(g.node):
        is_std_op = n.domain in ("", "ai.onnx") and not any(a.type == onnx.AttributeProto.GRAPH for a in n.attribute)
        if is_std_op:
            op = n.op_type
            # 1. 1D Conv / ConvTranspose -> 4D OIHW Conv / ConvTranspose
            if (
                op in ("Conv", "ConvTranspose")
                and len(n.input) >= 2
                and len(n.output) == 1
                and n.output[0]
                and n.input[1] in init_map
            ):
                w_init = init_map[n.input[1]]
                if _is_inline_init(w_init) and len(w_init.dims) == 3:
                    conv_attrs = _extract_1d_conv_attrs(n, [int(d) for d in w_init.dims])
                    if conv_attrs is not None:
                        w_name = n.input[1]
                        w4_name = promoted_weights.get(w_name)
                        if w4_name is None:
                            w_arr = numpy_helper.to_array(w_init)
                            w4_name = f"{w_name}__oihw"
                            new_inits.append(
                                numpy_helper.from_array(np.ascontiguousarray(w_arr[:, :, np.newaxis, :]), name=w4_name)
                            )
                            promoted_weights[w_name] = w4_name
                        x4 = _get_4d(n.input[0], f"c_{idx}")
                        out4 = f"{n.output[0]}__4d"
                        ins = [x4, w4_name, *(_ensure_3d(x) if x else "" for x in n.input[2:])]
                        new_nodes.append(
                            helper.make_node(op, ins, [out4], name=f"{n.name or f'c_{idx}'}__2d", **conv_attrs)
                        )
                        t4_of[n.output[0]] = out4
                        count += 1
                        continue

            # 2. Unary elementwise & InstanceNormalization (preserves 4D [N, C, 1, L])
            if (
                op in _UNARY_4D_ISLAND_OPS
                and len(n.input) >= 1
                and n.input[0] in t4_of
                and len(n.output) == 1
                and n.output[0]
            ):
                attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
                ins = [t4_of[n.input[0]], *(_ensure_3d(x) if x else "" for x in n.input[1:])]
                out4 = f"{n.output[0]}__4d"
                new_nodes.append(helper.make_node(op, ins, [out4], name=f"{n.name or f'u_{idx}'}__4d", **attrs))
                t4_of[n.output[0]] = out4
                continue

            # 3. 3D Pad (pads length 6, no axes input) -> 4D Pad (pads length 8)
            if (
                op == "Pad"
                and 2 <= len(n.input) <= 3
                and len(n.output) == 1
                and n.output[0]
                and n.input[0] in t4_of
                and n.input[1] in init_map
                and _is_inline_init(init_map[n.input[1]])
            ):
                p_arr = numpy_helper.to_array(init_map[n.input[1]]).reshape(-1)
                if len(p_arr) == 6:
                    p4 = np.array(
                        [p_arr[0], p_arr[1], 0, p_arr[2], p_arr[3], p_arr[4], 0, p_arr[5]],
                        dtype=p_arr.dtype,
                    )
                    p4_name = f"__wgpu_pad4d_{idx}"
                    new_inits.append(numpy_helper.from_array(p4, name=p4_name))
                    attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
                    ins = [t4_of[n.input[0]], p4_name, *(_ensure_3d(x) if x else "" for x in n.input[2:])]
                    out4 = f"{n.output[0]}__4d"
                    new_nodes.append(
                        helper.make_node("Pad", ins, [out4], name=f"{n.name or f'pad_{idx}'}__4d", **attrs)
                    )
                    t4_of[n.output[0]] = out4
                    continue

            # 4. Binary elementwise ops with compatible 3D / 2D-init / 1D / scalar operands
            if (
                op in _BINARY_4D_ISLAND_OPS
                and len(n.input) == 2
                and len(n.output) == 1
                and n.output[0]
                and (n.input[0] in t4_of or n.input[1] in t4_of)
            ):
                a, b = n.input[0], n.input[1]
                if _ok_for_4d(a) and _ok_for_4d(b):
                    qa = _lift_binary_operand(a, f"ba_{idx}")
                    qb = _lift_binary_operand(b, f"bb_{idx}")
                    out4 = f"{n.output[0]}__4d"
                    new_nodes.append(helper.make_node(op, [qa, qb], [out4], name=f"{n.name or f'b_{idx}'}__4d"))
                    t4_of[n.output[0]] = out4
                    continue

            # 5. Split on channel/time axis
            if op == "Split" and len(n.input) >= 1 and n.input[0] in t4_of and all(n.output):
                attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
                ax = int(attrs.get("axis", 0))
                if ax in (1, 2, -1):
                    attrs["axis"] = 1 if ax == 1 else 3
                    outs4 = [f"{o}__4d" for o in n.output]
                    ins = [t4_of[n.input[0]], *(_ensure_3d(x) if x else "" for x in n.input[1:])]
                    new_nodes.append(
                        helper.make_node("Split", ins, outs4, name=f"{n.name or f'sp_{idx}'}__4d", **attrs)
                    )
                    for o3, o4 in zip(n.output, outs4, strict=True):
                        t4_of[o3] = o4
                    continue

            # 6. Concat of 3D tensors on channel/time axis
            if op == "Concat" and len(n.output) == 1 and n.output[0] and any(x in t4_of for x in n.input):
                attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
                ax = int(attrs.get("axis", 0))
                if ax in (1, 2, -1) and all(
                    x in t4_of
                    or (x in init_map and _is_inline_init(init_map[x]) and len(init_map[x].dims) == 3)
                    or (shapes.get(x) is not None and len(shapes[x]) == 3)
                    for x in n.input
                ):
                    new_ax = 1 if ax == 1 else 3
                    ins4 = [_get_4d(x, f"cat_{idx}") for x in n.input]
                    out4 = f"{n.output[0]}__4d"
                    new_nodes.append(
                        helper.make_node("Concat", ins4, [out4], name=f"{n.name or f'cat_{idx}'}__4d", axis=new_ax)
                    )
                    t4_of[n.output[0]] = out4
                    continue

            # 7. Slice on channel/time axis with constant single-axis initializer
            if (
                op == "Slice"
                and len(n.input) in (4, 5)
                and len(n.output) == 1
                and n.output[0]
                and n.input[0] in t4_of
                and n.input[3] in init_map
                and _is_inline_init(init_map[n.input[3]])
            ):
                ax_arr = numpy_helper.to_array(init_map[n.input[3]]).reshape(-1)
                if len(ax_arr) == 1 and int(ax_arr[0]) in (1, 2, -1):
                    new_ax_val = 1 if int(ax_arr[0]) == 1 else 3
                    ax_n = f"__wgpu_sl_ax_{idx}"
                    new_inits.append(numpy_helper.from_array(np.array([new_ax_val], dtype=ax_arr.dtype), name=ax_n))
                    ins = [
                        t4_of[n.input[0]],
                        _ensure_3d(n.input[1]),
                        _ensure_3d(n.input[2]),
                        ax_n,
                        *(_ensure_3d(x) if x else "" for x in n.input[4:]),
                    ]
                    out4 = f"{n.output[0]}__4d"
                    new_nodes.append(helper.make_node("Slice", ins, [out4], name=f"{n.name or f'sl_{idx}'}__4d"))
                    t4_of[n.output[0]] = out4
                    continue

        # Default fallthrough: materialize 3D tensor(s) before non-4D op or subgraph capture.
        for inp in n.input:
            if inp:
                _ensure_3d(inp)
        for attr in n.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                sub_refs: set[str] = set()
                _collect_subgraph_inputs(attr.g, sub_refs)
                for ref in sorted(sub_refs):
                    _ensure_3d(ref)
        new_nodes.append(n)
        defined_3d.update(o for o in n.output if o)

    if count == 0:
        return 0

    for out_vi in g.output:
        if out_vi.name:
            _ensure_3d(out_vi.name)

    g.initializer.extend([numpy_helper.from_array(np.array([2], dtype=np.int64), name=ax2_name), *new_inits])
    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    prune_dead_nodes(g)
    return count


def fuse_embedder_qkv_gemms(graph: onnx.GraphProto) -> int:
    """Fuse per-layer attention Q/K/V `Gemm` projections into one `Gemm` + `Split`."""
    nodes = list(graph.node)
    init_map = {init.name: init for init in graph.initializer}
    node_idx = {node.name: idx for idx, node in enumerate(nodes) if node.name}
    prod_by_out = {out: node for node in nodes for out in node.output if out}

    by_layer: dict[str, dict[str, onnx.NodeProto]] = {}
    for node in nodes:
        if node.op_type != "Gemm" or "/attention/" not in node.name:
            continue
        for proj in ("q_proj", "k_proj", "v_proj"):
            if f"/{proj}/" in node.name:
                layer_key = node.name.split("/attention/", 1)[0]
                by_layer.setdefault(layer_key, {})[proj] = node
                break

    def _canonical_input_key(tensor_name: str) -> tuple[str, tuple[int, ...] | None] | None:
        prod = prod_by_out.get(tensor_name)
        if prod is not None and prod.op_type == "Reshape" and len(prod.input) == 2:
            shape_init = init_map.get(prod.input[1])
            if shape_init is not None:
                shape_vals = tuple(int(v) for v in numpy_helper.to_array(shape_init).reshape(-1))
                return (prod.input[0], shape_vals)
        return (tensor_name, None)

    def _gemm_attrs(node: onnx.NodeProto) -> dict[str, float | int]:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        return {
            "alpha": float(attrs.get("alpha", 1.0)),
            "beta": float(attrs.get("beta", 1.0)),
            "transA": int(attrs.get("transA", 0)),
            "transB": int(attrs.get("transB", 0)),
        }

    skip_names: set[str] = set()
    repl_at: dict[int, list[onnx.NodeProto]] = {}
    new_inits: list[onnx.TensorProto] = []
    fused = 0

    for group in by_layer.values():
        if set(group.keys()) != {"q_proj", "k_proj", "v_proj"}:
            continue
        nq, nk, nv = group["q_proj"], group["k_proj"], group["v_proj"]
        if any(
            not n.name or n.name not in node_idx or len(n.input) != 3 or len(n.output) != 1 or not all(n.input)
            for n in (nq, nk, nv)
        ):
            continue
        if not nq.output[0] or not nk.output[0] or not nv.output[0]:
            continue

        direct_same = nq.input[0] == nk.input[0] == nv.input[0]
        if not direct_same:
            kq, kk, kv = (
                _canonical_input_key(nq.input[0]),
                _canonical_input_key(nk.input[0]),
                _canonical_input_key(nv.input[0]),
            )
            if kq is None or kq[1] is None or not (kq == kk == kv):
                continue

        attrs_q = _gemm_attrs(nq)
        if attrs_q["transA"] != 0 or attrs_q != _gemm_attrs(nk) or attrs_q != _gemm_attrs(nv):
            continue
        if any(n.input[1] not in init_map or n.input[2] not in init_map for n in (nq, nk, nv)):
            continue

        weights = [numpy_helper.to_array(init_map[n.input[1]]) for n in (nq, nk, nv)]
        biases = [numpy_helper.to_array(init_map[n.input[2]]) for n in (nq, nk, nv)]
        if any(w.ndim != 2 for w in weights) or any(b.ndim != 1 for b in biases):
            continue
        if not (weights[0].dtype == weights[1].dtype == weights[2].dtype):
            continue
        if not (weights[0].shape == weights[1].shape == weights[2].shape):
            continue
        if not (biases[0].dtype == biases[1].dtype == biases[2].dtype):
            continue
        if not (biases[0].shape == biases[1].shape == biases[2].shape):
            continue

        dim = int(biases[0].shape[0])
        cat_axis = 0 if attrs_q["transB"] else 1
        w_qkv = np.ascontiguousarray(np.concatenate(weights, axis=cat_axis))
        b_qkv = np.ascontiguousarray(np.concatenate(biases, axis=0))
        pfx = f"__emb_qkv_{fused}"
        new_inits.extend(
            [
                numpy_helper.from_array(w_qkv, f"{pfx}_w"),
                numpy_helper.from_array(b_qkv, f"{pfx}_b"),
                numpy_helper.from_array(np.array([dim, dim, dim], dtype=np.int64), f"{pfx}_sp"),
            ]
        )
        if direct_same:
            insert_idx = min(node_idx[nq.name], node_idx[nk.name], node_idx[nv.name])
            chosen_input = nq.input[0]
        else:
            # All three inputs are duplicate Reshapes of the same upstream tensor.
            # Pick the earliest Reshape output and insert immediately after it (never before it)
            # so every downstream consumer stays topologically ordered.
            reshape_nodes = [prod_by_out[n.input[0]] for n in (nq, nk, nv)]
            chosen_reshape = min(reshape_nodes, key=lambda r: node_idx[r.name])
            chosen_input = chosen_reshape.output[0]
            insert_idx = max(
                node_idx[chosen_reshape.name] + 1, min(node_idx[nq.name], node_idx[nk.name], node_idx[nv.name])
            )
        skip_names.update((nq.name, nk.name, nv.name))
        repl_at.setdefault(insert_idx, []).extend(
            [
                helper.make_node(
                    "Gemm",
                    [chosen_input, f"{pfx}_w", f"{pfx}_b"],
                    [f"{pfx}_out"],
                    name=f"{pfx}_gemm",
                    alpha=float(attrs_q["alpha"]),
                    beta=float(attrs_q["beta"]),
                    transA=int(attrs_q["transA"]),
                    transB=int(attrs_q["transB"]),
                ),
                helper.make_node(
                    "Split",
                    [f"{pfx}_out", f"{pfx}_sp"],
                    [nq.output[0], nk.output[0], nv.output[0]],
                    axis=1,
                    name=f"{pfx}_split",
                ),
            ]
        )
        fused += 1

    if fused > 0:
        out_nodes: list[onnx.NodeProto] = []
        for idx, node in enumerate(nodes):
            if idx in repl_at:
                out_nodes.extend(repl_at[idx])
            if node.name in skip_names:
                continue
            out_nodes.append(node)
        graph.initializer.extend(new_inits)
        del graph.node[:]
        graph.node.extend(out_nodes)
        del graph.value_info[:]
        prune_dead_nodes(graph)
    return fused


def fuse_rvc_enc_p_qkv_convs(graph: onnx.GraphProto) -> int:
    """Fuse RVC `enc_p` attention Q/K/V 1x1 `Conv` projections into one `Conv` + `Split`."""
    nodes = list(graph.node)
    init_map = {init.name: init for init in graph.initializer}
    node_idx = {node.name: idx for idx, node in enumerate(nodes) if node.name}

    by_layer: dict[str, dict[str, onnx.NodeProto]] = {}
    for node in nodes:
        if node.op_type != "Conv" or "enc_p/encoder/attn_layers." not in node.name:
            continue
        for proj in ("conv_q", "conv_k", "conv_v"):
            token = f"/{proj}/"
            if token in node.name:
                layer_key = node.name.split(token, 1)[0]
                by_layer.setdefault(layer_key, {})[proj] = node
                break

    def _conv_attrs(node: onnx.NodeProto) -> dict[str, Any]:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        return {
            "dilations": list(attrs.get("dilations", [1])),
            "group": int(attrs.get("group", 1)),
            "kernel_shape": list(attrs.get("kernel_shape", [1])),
            "pads": list(attrs.get("pads", [0, 0])),
            "strides": list(attrs.get("strides", [1])),
        }

    skip_names: set[str] = set()
    repl_at: dict[int, list[onnx.NodeProto]] = {}
    new_inits: list[onnx.TensorProto] = []
    fused = 0

    for group in by_layer.values():
        if set(group.keys()) != {"conv_q", "conv_k", "conv_v"}:
            continue
        nq, nk, nv = group["conv_q"], group["conv_k"], group["conv_v"]
        if any(
            not n.name or n.name not in node_idx or len(n.input) != 3 or len(n.output) != 1 or not all(n.input)
            for n in (nq, nk, nv)
        ):
            continue
        if not nq.output[0] or not nk.output[0] or not nv.output[0]:
            continue
        if not (nq.input[0] == nk.input[0] == nv.input[0]):
            continue

        attrs_q = _conv_attrs(nq)
        if (
            attrs_q["group"] != 1
            or attrs_q["kernel_shape"] != [1]
            or attrs_q != _conv_attrs(nk)
            or attrs_q != _conv_attrs(nv)
        ):
            continue
        if any(n.input[1] not in init_map or n.input[2] not in init_map for n in (nq, nk, nv)):
            continue

        weights = [numpy_helper.to_array(init_map[n.input[1]]) for n in (nq, nk, nv)]
        biases = [numpy_helper.to_array(init_map[n.input[2]]) for n in (nq, nk, nv)]
        if any(w.ndim != 3 or w.shape[2] != 1 for w in weights) or any(b.ndim != 1 for b in biases):
            continue
        if not (weights[0].dtype == weights[1].dtype == weights[2].dtype):
            continue
        if not (weights[0].shape == weights[1].shape == weights[2].shape):
            continue
        if not (biases[0].dtype == biases[1].dtype == biases[2].dtype):
            continue
        if not (biases[0].shape == biases[1].shape == biases[2].shape):
            continue

        c_out = int(weights[0].shape[0])
        if int(biases[0].shape[0]) != c_out:
            continue
        w_qkv = np.ascontiguousarray(np.concatenate(weights, axis=0))
        b_qkv = np.ascontiguousarray(np.concatenate(biases, axis=0))
        pfx = f"__rvc_qkv_{fused}"
        new_inits.extend(
            [
                numpy_helper.from_array(w_qkv, f"{pfx}_w"),
                numpy_helper.from_array(b_qkv, f"{pfx}_b"),
                numpy_helper.from_array(np.array([c_out, c_out, c_out], dtype=np.int64), f"{pfx}_sp"),
            ]
        )
        first_idx = min(node_idx[nq.name], node_idx[nk.name], node_idx[nv.name])
        skip_names.update((nq.name, nk.name, nv.name))
        repl_at.setdefault(first_idx, []).extend(
            [
                helper.make_node(
                    "Conv",
                    [nq.input[0], f"{pfx}_w", f"{pfx}_b"],
                    [f"{pfx}_out"],
                    name=f"{pfx}_conv",
                    **attrs_q,
                ),
                helper.make_node(
                    "Split",
                    [f"{pfx}_out", f"{pfx}_sp"],
                    [nq.output[0], nk.output[0], nv.output[0]],
                    axis=1,
                    name=f"{pfx}_split",
                ),
            ]
        )
        fused += 1

    if fused > 0:
        out_nodes: list[onnx.NodeProto] = []
        for idx, node in enumerate(nodes):
            if idx in repl_at:
                out_nodes.extend(repl_at[idx])
            if node.name in skip_names:
                continue
            out_nodes.append(node)
        graph.initializer.extend(new_inits)
        del graph.node[:]
        graph.node.extend(out_nodes)
        del graph.value_info[:]
        prune_dead_nodes(graph)
    return fused


def _load_trimmed_rvc_model(
    rvc_path: Path,
    trim_plan: RvcTrimPlan,
    *,
    apply_openvino_patch: bool,
) -> tuple[onnx.ModelProto, Path | bytes] | None:
    raw_model = onnx.load(str(rvc_path))
    if not is_standard_boostable_rvc_graph(raw_model, is_f0=("pitchf" in {i.name for i in raw_model.graph.input})):
        return None
    trimmed_payload: Path | str | bytes = rvc_path
    if trim_plan.is_trimmed:
        trimmed_payload, _ = patch_rvc_model_for_progressive_trim(rvc_path, trim_plan)
    probe_source: Path | bytes = Path(trimmed_payload) if isinstance(trimmed_payload, str) else trimmed_payload
    final_payload: Path | str | bytes = trimmed_payload
    if apply_openvino_patch:
        final_payload = patch_rvc_model_for_openvino(trimmed_payload)
    model = onnx.load_model_from_string(final_payload) if isinstance(final_payload, bytes) else raw_model
    return (model, probe_source)


def _build_boost_fused_file(
    out_path: Path,
    *,
    embedder_path: Path,
    embedder_output_name: str,
    emb_channels: int,
    pitch_path: Path | None,
    pitch_estimator_type: str | None,
    rvc_path: Path,
    is_f0: bool,
    convert_size: int,
    hop_frames: int,
    extra_frame_sec: float,
    trim_plan: RvcTrimPlan,
    formant_shift: float,
    apply_openvino_patch: bool,
    apply_cuda_graph_patch: bool = False,
    apply_webgpu_graph_patch: bool = False,
    apply_fp16_patch: bool = False,
    apply_cpu_embedder_quant: bool = False,
    bake_p_len: bool = False,
    rewrite_stft: bool = False,
    promote_conv_transpose_2d: bool = False,
    rewrite_rvc_enc_flow_im2col: bool = False,
    rewrite_rvc_dec_im2col: bool = False,
    rewrite_rmvpe_im2col: bool = False,
    unroll_rmvpe_bigru: bool = False,
    boost_index: BoostIndexArtifact | None = None,
    index_query_len: int = 0,
    external_index_inputs: bool = False,
) -> tuple[int, int]:
    """Build a single static-shape fused ONNX model at `out_path`.

    Returns `(up_frames, out_samples)`.
    """
    effective_bake_p_len = bake_p_len or apply_cuda_graph_patch or apply_webgpu_graph_patch
    effective_rewrite_stft = rewrite_stft or apply_cuda_graph_patch or (apply_webgpu_graph_patch and is_f0)
    loaded_rvc = _load_trimmed_rvc_model(rvc_path, trim_plan, apply_openvino_patch=apply_openvino_patch)
    if loaded_rvc is None:
        raise ValueError(f"Model {rvc_path.name} is not compatible with Boost Mode graph fusion.")
    rvc_model, rvc_probe_source = loaded_rvc

    if promote_conv_transpose_2d:
        n_ct2d = rewrite_1d_conv_transpose_to_2d(rvc_model.graph)
        if n_ct2d > 0:
            logger.info("Promoted %d RVC 1D ConvTranspose node(s) to 2D.", n_ct2d)

    if rewrite_rvc_enc_flow_im2col:
        n_rvc_im2col = rewrite_rvc_enc_flow_conv1d_to_im2col_matmul(rvc_model.graph)
        if n_rvc_im2col > 0:
            logger.info(
                "Lowered %d RVC enc_p/flow 1D Conv node(s) to Im2Col+MatMul.",
                n_rvc_im2col,
            )

    if rewrite_rvc_dec_im2col:
        n_dec_im2col = rewrite_rvc_dec_resblock_conv1d_to_im2col_matmul(rvc_model.graph)
        if n_dec_im2col > 0:
            logger.info(
                "Lowered %d RVC decoder stage-0 1D Conv node(s) to NCL Im2Col+MatMul.",
                n_dec_im2col,
            )

    enc_frames = trim_plan.enc_frames
    rvc_prebaked_ids = False
    if apply_webgpu_graph_patch:
        rvc_static_inputs = [helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, enc_frames, emb_channels])]
        if is_f0:
            rvc_static_inputs.extend(
                [
                    helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, enc_frames]),
                    helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, enc_frames]),
                ]
            )
        rvc_baked_inits = [
            helper.make_tensor("p_len", TensorProto.INT64, [1], [enc_frames]),
            helper.make_tensor("sid", TensorProto.INT64, [1], [0]),
        ]
        rvc_model = optimize_static_onnx_basic(rvc_model, rvc_static_inputs, rvc_baked_inits)
        rvc_init_names = {init.name for init in rvc_model.graph.initializer}
        rvc_prebaked_ids = "p_len" in rvc_init_names and "sid" in rvc_init_names

    if apply_fp16_patch:
        rvc_model, n_rvc_fp16 = convert_rvc_to_selective_fp16(rvc_model)
        if n_rvc_fp16 > 0:
            logger.info("Converted %d RVC fused node(s) to selective FP16.", n_rvc_fp16)

    if apply_webgpu_graph_patch:
        n_rvc_qkv = fuse_rvc_enc_p_qkv_convs(rvc_model.graph)
        if n_rvc_qkv > 0:
            logger.info("Fused %d RVC enc_p QKV 1x1 Conv group(s) for WebGPU.", n_rvc_qkv)

    emb_out_frames = _probe_embedder_out_frames(embedder_path, embedder_output_name, convert_size)
    up_frames = emb_out_frames * 2
    apply_formant = is_f0 and abs(formant_shift) >= 1e-6

    emb_source: Path | str | bytes = embedder_path
    if apply_cpu_embedder_quant and not apply_fp16_patch:
        emb_source = resolve_or_build_cpu_embedder_payload(embedder_path)
    emb_model = onnx.load_model_from_string(emb_source) if isinstance(emb_source, bytes) else onnx.load(str(emb_source))
    kept_emb_outs = [o for o in emb_model.graph.output if o.name == embedder_output_name]
    if not kept_emb_outs:
        raise ValueError(f"Embedder {embedder_path.name} is missing expected output {embedder_output_name!r}.")
    del emb_model.graph.output[:]
    emb_model.graph.output.extend(kept_emb_outs)
    prune_dead_nodes(emb_model.graph)
    n_pos_trim = trim_static_pos_conv_embed(emb_model.graph, seq_len=emb_out_frames)
    if n_pos_trim > 0:
        logger.info(
            "Trimmed %d embedder pos_conv_embed kernel(s) for static seq_len=%d.",
            n_pos_trim,
            emb_out_frames,
        )
    if apply_webgpu_graph_patch:
        emb_in_name = emb_model.graph.input[0].name
        emb_model = optimize_static_onnx_basic(
            emb_model,
            [helper.make_tensor_value_info(emb_in_name, TensorProto.FLOAT, [1, convert_size])],
        )
    if apply_fp16_patch:
        emb_model, n_emb_fp16 = convert_embedder_to_selective_fp16(emb_model)
        if n_emb_fp16 > 0:
            logger.info("Converted %d embedder fused node(s) to selective FP16.", n_emb_fp16)

    if apply_webgpu_graph_patch:
        n_emb_qkv = fuse_embedder_qkv_gemms(emb_model.graph)
        if n_emb_qkv > 0:
            logger.info("Fused %d embedder QKV Gemm group(s) for WebGPU.", n_emb_qkv)

    max_opset = max(17, _model_default_opset(emb_model), _model_default_opset(rvc_model))
    max_ir = max(8, int(emb_model.ir_version), int(rvc_model.ir_version))

    emb_audio_orig = emb_model.graph.input[0].name
    prefix_graph(emb_model.graph, "emb_")
    prefix_graph(rvc_model.graph, "rvc_")
    emb_audio_pref = "emb_" + emb_audio_orig
    emb_out_pref = "emb_" + embedder_output_name

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = list(emb_model.graph.initializer) + list(rvc_model.graph.initializer)
    inputs: list[onnx.ValueInfoProto] = [
        helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, convert_size]),
    ]
    existing_inits = {init.name for init in inits}
    if effective_bake_p_len:
        if not (rvc_prebaked_ids or "rvc_p_len" in existing_inits):
            inits.append(helper.make_tensor("rvc_p_len", TensorProto.INT64, [1], [enc_frames]))
    else:
        inputs.append(helper.make_tensor_value_info("p_len", TensorProto.INT64, [1]))
    if not (rvc_prebaked_ids or "rvc_sid" in existing_inits):
        inits.append(helper.make_tensor("rvc_sid", TensorProto.INT64, [1], [0]))

    for node in emb_model.graph.node:
        for i, val in enumerate(node.input):
            if val == emb_audio_pref:
                node.input[i] = "audio"
    nodes.extend(emb_model.graph.node)

    outputs: list[onnx.ValueInfoProto] = []
    emb_feats_for_up = emb_out_pref
    if boost_index is not None:
        emb_feats_for_up = "__boost_idx_feats"
        append_boost_index_nodes(
            nodes,
            inits,
            inputs,
            outputs,
            artifact=boost_index,
            input_name=emb_out_pref,
            output_name=emb_feats_for_up,
            emb_out_frames=emb_out_frames,
            query_len=index_query_len,
            apply_fp16_patch=apply_fp16_patch,
            external_index_inputs=external_index_inputs,
        )

    _append_upsample_2x_nodes(
        nodes,
        inits,
        input_name=emb_feats_for_up,
        output_name="__boost_up_feats",
        emb_out_frames=emb_out_frames,
        emb_channels=emb_channels,
        prefix="__boost_up",
    )
    if apply_formant:
        warp_spec = compute_formant_warp_spec(up_frames, enc_frames, formant_shift)
        _append_feature_formant_warp_nodes(
            nodes,
            inits,
            input_name="__boost_up_feats",
            output_name="rvc_feats",
            spec=warp_spec,
            prefix="__boost_fw",
        )
    else:
        aligned_feats = _append_right_align_nodes(
            nodes,
            inits,
            input_name="__boost_up_feats",
            output_name="rvc_feats",
            src_frames=up_frames,
            target_frames=enc_frames,
            rank=3,
            axis=1,
            prefix="__boost_fa",
        )
        if aligned_feats != "rvc_feats":
            nodes.append(helper.make_node("Identity", [aligned_feats], ["rvc_feats"], name="__boost_feats_id"))

    if is_f0:
        assert pitch_path is not None and pitch_estimator_type in ("rmvpe", "fcpe", "astraf0")
        if pitch_estimator_type == "rmvpe":
            mode, f0_in_samples = compute_rmvpe_window_spec(convert_size, extra_frame_sec)
            f0_out_name_orig, f0_out_frames, th_rank = _probe_pitch_out_frames(
                pitch_path, pitch_estimator_type, f0_in_samples
            )
            pitch_model = onnx.load(str(pitch_path))
        elif pitch_estimator_type == "astraf0":
            f0_in_samples = max(_ASTRAF0_MIN_SAMPLES, convert_size)
            f0_out_name_orig, f0_out_frames, th_rank = _probe_pitch_out_frames(
                pitch_path, pitch_estimator_type, f0_in_samples
            )
            pitch_model = onnx.load(str(pitch_path))
            mode = "pad" if convert_size < _ASTRAF0_MIN_SAMPLES else "direct"
        else:
            f0_in_samples = max(_FCPE_MIN_SAMPLES, convert_size)
            f0_out_name_orig, f0_out_frames, th_rank = _probe_pitch_out_frames(
                pitch_path, pitch_estimator_type, f0_in_samples
            )
            pitch_model = onnx.load(str(pitch_path))
            mode = "pad" if convert_size < _FCPE_MIN_SAMPLES else "reshape"

        kept_f0_outs = [o for o in pitch_model.graph.output if o.name == f0_out_name_orig]
        del pitch_model.graph.output[:]
        pitch_model.graph.output.extend(kept_f0_outs)
        prune_dead_nodes(pitch_model.graph)
        orig_pitch_in_names = [inp.name for inp in pitch_model.graph.input]
        stft_rewritten_early = False
        rmvpe_prebaked_threshold = False
        if pitch_estimator_type == "fcpe":
            rewritten_splits = rewrite_fcpe_splits_to_slices(pitch_model.graph)
            if rewritten_splits > 0:
                logger.info(
                    "Rewrote %d FCPE Split node(s) to Slice for DirectML static-shape compatibility.",
                    rewritten_splits,
                )
            if apply_fp16_patch:
                folded_ifs = fold_fcpe_squeeze_if(pitch_model.graph)
                if folded_ifs > 0:
                    logger.info("Folded %d FCPE Squeeze If guard(s) for selective FP16.", folded_ifs)
            if apply_webgpu_graph_patch:
                if effective_rewrite_stft:
                    rewritten_stft = rewrite_stft_nodes_to_conv1d(pitch_model.graph)
                    stft_rewritten_early = True
                    if rewritten_stft > 0:
                        logger.info("Rewrote %d FCPE STFT node(s) to Conv1D DFT.", rewritten_stft)
                fcpe_in_orig = orig_pitch_in_names[0]
                pitch_model = optimize_static_onnx_basic(
                    pitch_model,
                    [helper.make_tensor_value_info(fcpe_in_orig, TensorProto.FLOAT, [1, f0_in_samples, 1])],
                )
            if apply_fp16_patch:
                pitch_model, n_fcpe_fp16 = convert_fcpe_to_selective_fp16(pitch_model)
                if n_fcpe_fp16 > 0:
                    logger.info("Converted %d FCPE Conformer fused node(s) to selective FP16.", n_fcpe_fp16)
        elif pitch_estimator_type == "astraf0":
            if promote_conv_transpose_2d:
                n_astra_ct2d = rewrite_1d_conv_transpose_to_2d(pitch_model.graph)
                if n_astra_ct2d > 0:
                    logger.info(
                        "Promoted %d AstraF0 1D ConvTranspose node(s) to 2D.",
                        n_astra_ct2d,
                    )
            if apply_webgpu_graph_patch:
                if effective_rewrite_stft:
                    rewritten_stft = rewrite_stft_nodes_to_conv1d(pitch_model.graph)
                    stft_rewritten_early = True
                    if rewritten_stft > 0:
                        logger.info("Rewrote %d AstraF0 STFT node(s) to Conv1D DFT.", rewritten_stft)
                astraf0_in_orig = orig_pitch_in_names[0]
                pitch_model = optimize_static_onnx_basic(
                    pitch_model,
                    [helper.make_tensor_value_info(astraf0_in_orig, TensorProto.FLOAT, [1, f0_in_samples])],
                )
            if apply_fp16_patch and not apply_webgpu_graph_patch:
                pitch_model, n_astra_fp16 = convert_astraf0_to_selective_fp16(pitch_model)
                if n_astra_fp16 > 0:
                    logger.info("Converted %d AstraF0 backbone fused node(s) to selective FP16.", n_astra_fp16)
        elif apply_webgpu_graph_patch and pitch_estimator_type == "rmvpe":
            if effective_rewrite_stft:
                rewritten_stft = rewrite_stft_nodes_to_conv1d(pitch_model.graph)
                stft_rewritten_early = True
                if rewritten_stft > 0:
                    logger.info("Rewrote %d RMVPE STFT node(s) to Conv1D DFT.", rewritten_stft)
            rmv_wave_orig = "waveform" if "waveform" in orig_pitch_in_names else orig_pitch_in_names[0]
            th_shape = [1] if th_rank == 1 else []
            rmv_extra = (
                [helper.make_tensor("threshold", TensorProto.FLOAT, th_shape, [_RMVPE_THRESHOLD_VALUE])]
                if "threshold" in orig_pitch_in_names
                else None
            )
            pitch_model = optimize_static_onnx_basic(
                pitch_model,
                [helper.make_tensor_value_info(rmv_wave_orig, TensorProto.FLOAT, [1, f0_in_samples])],
                rmv_extra,
            )
            rmvpe_prebaked_threshold = "threshold" in {init.name for init in pitch_model.graph.initializer}
        if (
            rewrite_rmvpe_im2col
            and pitch_estimator_type == "rmvpe"
            and f0_out_frames > 0
            and f0_out_frames % _RMVPE_BLOCK_FRAMES == 0
        ):
            spatial_h = f0_out_frames // _RMVPE_BLOCK_FRAMES
            n_im2col = rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul(
                pitch_model.graph,
                spatial_h=spatial_h,
            )
            if n_im2col > 0:
                logger.info(
                    "Lowered %d RMVPE intermediate 3x3 Conv node(s) to Im2Col+MatMul (H=%d).",
                    n_im2col,
                    spatial_h,
                )
        if apply_fp16_patch and pitch_estimator_type == "rmvpe":
            pitch_model, n_rmv_fp16 = _convert_rmvpe_resunet_to_fp16(pitch_model)
            if n_rmv_fp16 > 0:
                logger.info("Converted %d RMVPE ResU-Net fused node(s) to FP16.", n_rmv_fp16)
        if unroll_rmvpe_bigru and pitch_estimator_type == "rmvpe":
            unrolled_gru = rewrite_static_bigru_to_unrolled(pitch_model.graph, seq_len=f0_out_frames)
            if unrolled_gru > 0:
                logger.info(
                    "Unrolled %d RMVPE BiGRU node(s) into parallel batched ONNX ops (seq_len=%d).",
                    unrolled_gru,
                    f0_out_frames,
                )
        if effective_rewrite_stft and not stft_rewritten_early:
            rewritten_stft = rewrite_stft_nodes_to_conv1d(pitch_model.graph)
            if rewritten_stft > 0:
                logger.info(
                    "Rewrote %d %s STFT node(s) to Conv1D DFT.",
                    rewritten_stft,
                    pitch_estimator_type.upper(),
                )

        max_opset = max(max_opset, _model_default_opset(pitch_model))
        max_ir = max(max_ir, int(pitch_model.ir_version))

        pitch_in_names = orig_pitch_in_names
        prefix_graph(pitch_model.graph, "f0_")
        inits.extend(pitch_model.graph.initializer)

        if pitch_estimator_type == "rmvpe":
            rmv_wave_name = "f0_waveform" if "waveform" in pitch_in_names else "f0_" + pitch_in_names[0]
            th_name = "f0_threshold"
            th_shape = [1] if th_rank == 1 else []
            if not (rmvpe_prebaked_threshold or th_name in {init.name for init in pitch_model.graph.initializer}):
                inits.append(helper.make_tensor(th_name, TensorProto.FLOAT, th_shape, [_RMVPE_THRESHOLD_VALUE]))
            if mode == "slice":
                inits.extend(
                    [
                        helper.make_tensor("__f0_in_start", TensorProto.INT64, [1], [convert_size - f0_in_samples]),
                        helper.make_tensor("__f0_in_end", TensorProto.INT64, [1], [convert_size]),
                        helper.make_tensor("__f0_ax1", TensorProto.INT64, [1], [1]),
                    ]
                )
                nodes.append(
                    helper.make_node(
                        "Slice",
                        ["audio", "__f0_in_start", "__f0_in_end", "__f0_ax1"],
                        [rmv_wave_name],
                        name="__f0_rmvpe_slice",
                    )
                )
            else:
                pad_left = f0_in_samples - convert_size
                inits.extend(
                    [
                        helper.make_tensor("__f0_pad_spec", TensorProto.INT64, [4], [0, pad_left, 0, 0]),
                        helper.make_tensor("__f0_pad_val", TensorProto.FLOAT, [], [0.0]),
                    ]
                )
                nodes.append(
                    helper.make_node(
                        "Pad",
                        ["audio", "__f0_pad_spec", "__f0_pad_val"],
                        [rmv_wave_name],
                        name="__f0_rmvpe_pad",
                    )
                )
            nodes.extend(pitch_model.graph.node)
            raw_f0_pref = "f0_" + f0_out_name_orig
        elif pitch_estimator_type == "astraf0":
            astra_in_name = "f0_" + pitch_in_names[0]
            if mode == "pad":
                pad_left = _ASTRAF0_MIN_SAMPLES - convert_size
                inits.extend(
                    [
                        helper.make_tensor("__f0_astra_pad_spec", TensorProto.INT64, [4], [0, pad_left, 0, 0]),
                        helper.make_tensor("__f0_astra_pad_val", TensorProto.FLOAT, [], [0.0]),
                    ]
                )
                nodes.append(
                    helper.make_node(
                        "Pad",
                        ["audio", "__f0_astra_pad_spec", "__f0_astra_pad_val"],
                        [astra_in_name],
                        name="__f0_astra_pad",
                    )
                )
            else:
                nodes.append(helper.make_node("Identity", ["audio"], [astra_in_name], name="__f0_astra_in"))
            nodes.extend(pitch_model.graph.node)
            astra_raw_pref = "f0_" + f0_out_name_orig
            _append_sanitize_f0_hz_nodes(
                nodes,
                inits,
                raw_f0_name=astra_raw_pref,
                output_name="__f0_astra_sanitized",
                prefix="__f0_astra",
            )
            raw_f0_pref = "__f0_astra_sanitized"
        else:
            fcpe_in_name = "f0_" + pitch_in_names[0]
            inits.append(helper.make_tensor("__f0_fcpe_shape", TensorProto.INT64, [3], [1, convert_size, 1]))
            if mode == "pad":
                pad_left = _FCPE_MIN_SAMPLES - convert_size
                inits.extend(
                    [
                        helper.make_tensor("__f0_fcpe_pad_spec", TensorProto.INT64, [6], [0, pad_left, 0, 0, 0, 0]),
                        helper.make_tensor("__f0_fcpe_pad_val", TensorProto.FLOAT, [], [0.0]),
                    ]
                )
                nodes.append(
                    helper.make_node(
                        "Reshape", ["audio", "__f0_fcpe_shape"], ["__f0_fcpe_3d"], name="__f0_fcpe_reshape"
                    )
                )
                nodes.append(
                    helper.make_node(
                        "Pad",
                        ["__f0_fcpe_3d", "__f0_fcpe_pad_spec", "__f0_fcpe_pad_val"],
                        [fcpe_in_name],
                        name="__f0_fcpe_pad",
                    )
                )
            else:
                nodes.append(
                    helper.make_node("Reshape", ["audio", "__f0_fcpe_shape"], [fcpe_in_name], name="__f0_fcpe_reshape")
                )
            nodes.extend(pitch_model.graph.node)
            fcpe_raw_pref = "f0_" + f0_out_name_orig
            _append_sanitize_f0_hz_nodes(
                nodes,
                inits,
                raw_f0_name=fcpe_raw_pref,
                output_name="__f0_fcpe_sanitized",
                prefix="__f0_fcpe",
            )
            raw_f0_pref = "__f0_fcpe_sanitized"

        inputs.extend(
            [
                helper.make_tensor_value_info("prev_pitchf", TensorProto.FLOAT, [1, up_frames]),
                helper.make_tensor_value_info("pitch_scale", TensorProto.FLOAT, [1]),
            ]
        )

        # Rolling raw-Hz F0 update matching `RVCPipeline._update_rolling_f0`.
        inits.append(helper.make_tensor("__f0_2d_shape", TensorProto.INT64, [2], [1, f0_out_frames]))
        nodes.append(helper.make_node("Reshape", [raw_f0_pref, "__f0_2d_shape"], ["__f0_2d"], name="__f0_2d_reshape"))

        pitch_length = convert_size // _RMVPE_HOP_SAMPLES
        effective_f0_len = min(f0_out_frames, pitch_length)
        copy_len = min(up_frames, effective_f0_len)
        inits.append(helper.make_tensor("__roll_ax1", TensorProto.INT64, [1], [1]))

        if copy_len == 0:
            shifted_prev_name = "__roll_shifted_prev"
            if hop_frames >= up_frames:
                inits.append(
                    helper.make_tensor("__roll_zero_full", TensorProto.FLOAT, [1, up_frames], [0.0] * up_frames)
                )
                nodes.append(
                    helper.make_node("Identity", ["__roll_zero_full"], ["next_pitchf"], name="__roll_zero_out")
                )
            else:
                keep_prev = up_frames - hop_frames
                inits.extend(
                    [
                        helper.make_tensor("__roll_ps", TensorProto.INT64, [1], [hop_frames]),
                        helper.make_tensor("__roll_pe", TensorProto.INT64, [1], [up_frames]),
                        helper.make_tensor("__roll_zf", TensorProto.FLOAT, [1, hop_frames], [0.0] * hop_frames),
                    ]
                )
                nodes.extend(
                    [
                        helper.make_node(
                            "Slice",
                            ["prev_pitchf", "__roll_ps", "__roll_pe", "__roll_ax1"],
                            [shifted_prev_name],
                            name="__roll_prev_slice",
                        ),
                        helper.make_node(
                            "Concat",
                            [shifted_prev_name, "__roll_zf"],
                            ["next_pitchf"],
                            axis=1,
                            name="__roll_zero_concat",
                        ),
                    ]
                )
        else:
            tail_start = f0_out_frames - copy_len
            if tail_start == 0:
                new_tail_name = "__f0_2d"
            else:
                new_tail_name = "__roll_new_tail"
                inits.extend(
                    [
                        helper.make_tensor("__roll_ns", TensorProto.INT64, [1], [tail_start]),
                        helper.make_tensor("__roll_ne", TensorProto.INT64, [1], [f0_out_frames]),
                    ]
                )
                nodes.append(
                    helper.make_node(
                        "Slice",
                        ["__f0_2d", "__roll_ns", "__roll_ne", "__roll_ax1"],
                        [new_tail_name],
                        name="__roll_new_slice",
                    )
                )

            prefix_len = up_frames - copy_len
            if prefix_len == 0:
                nodes.append(helper.make_node("Identity", [new_tail_name], ["next_pitchf"], name="__roll_full_tail"))
            else:
                prev_end = max(0, up_frames - hop_frames)
                kept_len = min(prefix_len, prev_end)
                parts: list[str] = []
                if kept_len > 0:
                    inits.extend(
                        [
                            helper.make_tensor("__roll_ps", TensorProto.INT64, [1], [hop_frames]),
                            helper.make_tensor("__roll_pe", TensorProto.INT64, [1], [hop_frames + kept_len]),
                        ]
                    )
                    nodes.append(
                        helper.make_node(
                            "Slice",
                            ["prev_pitchf", "__roll_ps", "__roll_pe", "__roll_ax1"],
                            ["__roll_prev_kept"],
                            name="__roll_prev_slice",
                        )
                    )
                    parts.append("__roll_prev_kept")
                zero_gap = prefix_len - kept_len
                if zero_gap > 0:
                    inits.append(helper.make_tensor("__roll_zgap", TensorProto.FLOAT, [1, zero_gap], [0.0] * zero_gap))
                    parts.append("__roll_zgap")
                parts.append(new_tail_name)
                nodes.append(helper.make_node("Concat", parts, ["next_pitchf"], axis=1, name="__roll_concat"))

        nodes.append(
            helper.make_node("Mul", ["next_pitchf", "pitch_scale"], ["__f0_scaled_full"], name="__f0_pitch_scale")
        )
        if apply_formant:
            warp_spec = compute_formant_warp_spec(up_frames, enc_frames, formant_shift)
            _append_f0_formant_warp_nodes(
                nodes,
                inits,
                input_name="__f0_scaled_full",
                output_name="rvc_pitchf",
                spec=warp_spec,
                formant_shift=formant_shift,
                prefix="__boost_f0w",
            )
        else:
            aligned_pf = _append_right_align_nodes(
                nodes,
                inits,
                input_name="__f0_scaled_full",
                output_name="rvc_pitchf",
                src_frames=up_frames,
                target_frames=enc_frames,
                rank=2,
                axis=1,
                prefix="__boost_pfa",
            )
            if aligned_pf != "rvc_pitchf":
                nodes.append(helper.make_node("Identity", [aligned_pf], ["rvc_pitchf"], name="__boost_pf_id"))

        _append_mel_quantize_nodes(
            nodes,
            inits,
            pitchf_name="rvc_pitchf",
            pitch_out_name="rvc_pitch",
            prefix="__boost_mel",
        )
        outputs.append(helper.make_tensor_value_info("next_pitchf", TensorProto.FLOAT, [1, up_frames]))

    if not effective_bake_p_len:
        for node in rvc_model.graph.node:
            for i, val in enumerate(node.input):
                if val == "rvc_p_len":
                    node.input[i] = "p_len"
    nodes.extend(rvc_model.graph.node)

    out_samples = _probe_rvc_out_samples(
        rvc_probe_source, is_f0=is_f0, enc_frames=enc_frames, emb_channels=emb_channels
    )
    rvc_out_name = rvc_model.graph.output[0].name
    inits.append(helper.make_tensor("__boost_out_1d", TensorProto.INT64, [1], [-1]))
    nodes.append(
        helper.make_node("Reshape", [rvc_out_name, "__boost_out_1d"], ["audio_out"], name="__boost_out_reshape")
    )
    outputs.insert(0, helper.make_tensor_value_info("audio_out", TensorProto.FLOAT, [out_samples]))

    _normalize_reduce_axes_for_opset18(nodes, inits, max_opset)
    graph = helper.make_graph(nodes, "vcforge_boost_fused", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", max_opset)])
    model.ir_version = max_ir
    if apply_webgpu_graph_patch:
        n_rng = rewrite_webgpu_cpu_fallback_nodes(model)
        if n_rng > 0:
            logger.info("Rewrote %d Random* node(s) to in-graph GPU PRNG for WebGPU.", n_rng)
        n_conv2d = promote_1d_conv_islands_to_2d(model)
        if n_conv2d > 0:
            logger.info("Promoted %d 1D Conv/ConvTranspose node(s) into 4D islands for WebGPU.", n_conv2d)
    onnx.save(model, str(out_path))

    return (up_frames, out_samples)


def _copy_webgpu_tensors(src: Sequence[ort.OrtValue], dst: Sequence[ort.OrtValue]) -> None:
    ort.copy_tensors(src, dst)


class BoostFusedRunner:
    """Single-session static-shape Boost runner with host, fixed GPU, CUDA Graph, or WebGPU Graph `IOBinding`."""

    def __init__(
        self,
        *,
        session: ort.InferenceSession,
        providers_list: list[str],
        provider_options: list[dict[str, Any]],
        cache_path: Path,
        convert_size: int,
        enc_frames: int,
        up_frames: int,
        out_samples: int,
        is_f0: bool,
        cuda_graph_enabled: bool = False,
        webgpu_graph_enabled: bool = False,
        fixed_gpu_iobinding: bool = False,
        bake_p_len: bool = False,
        device_index: int = 0,
        emb_out_frames: int = 0,
        emb_channels: int = 0,
        has_index: bool = False,
        index_query_len: int = 0,
        index_skip_reason: BoostIndexSkipReason | None = None,
        index_arrays: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.onnx_session = session
        self.candidate_onnx_providers = providers_list
        self.candidate_onnx_provider_options = provider_options
        self.cache_path = cache_path
        self.convert_size = convert_size
        self.enc_frames = enc_frames
        self.up_frames = up_frames
        self.out_samples = out_samples
        self.is_f0 = is_f0
        self.cuda_graph_enabled = cuda_graph_enabled
        self._webgpu_graph_enabled = False
        self._has_p_len_input = not (cuda_graph_enabled or webgpu_graph_enabled or bake_p_len)
        self._fixed_gpu_iobinding = False
        self._device_index = device_index
        self.emb_out_frames = emb_out_frames if emb_out_frames > 0 else up_frames // 2
        self.emb_channels = emb_channels
        self.has_index = has_index
        self.index_skip_reason: BoostIndexSkipReason | None = index_skip_reason
        self._index_query_len = min(self.emb_out_frames, max(1, index_query_len)) if has_index else 0

        self._audio_buf = np.empty((1, convert_size), dtype=np.float32)
        self._p_len_buf = np.array([enc_frames], dtype=np.int64)
        self._pitch_scale_buf = np.array([1.0], dtype=np.float32)
        self._rng_init_buf = np.array([0.13], dtype=np.float32)
        self._out_bufs = (
            np.empty((out_samples,), dtype=np.float32),
            np.empty((out_samples,), dtype=np.float32),
        )
        self._pitchf_bufs: tuple[np.ndarray, np.ndarray] | None = None
        if is_f0:
            self._pitchf_bufs = (
                np.zeros((1, up_frames), dtype=np.float32),
                np.zeros((1, up_frames), dtype=np.float32),
            )

        self._retr_bufs: tuple[np.ndarray, np.ndarray] | None = None
        self._valid_mask_buf = np.zeros((1, max(1, self.emb_out_frames), 1), dtype=np.float32)
        self._index_ratio_buf = np.array([0.0], dtype=np.float32)
        self._retr_valid_bits: int = 0
        self._last_mask_bits: int = -1
        self._last_index_ratio: float = -1.0
        self._full_valid_mask_bits: int = (1 << self.emb_out_frames) - 1 if has_index else 0
        if has_index:
            assert emb_channels > 0 and self.emb_out_frames > 0
            self._retr_bufs = (
                np.zeros((1, self.emb_out_frames, emb_channels), dtype=np.float32),
                np.zeros((1, self.emb_out_frames, emb_channels), dtype=np.float32),
            )

        self._cuda_memcpy_d2h: Callable[[int, int, int], None] | None = None
        self._cuda_memcpy_d2d: Callable[[int, int, int], None] | None = None
        self._gpu_audio: ort.OrtValue | None = None
        self._gpu_p_len: ort.OrtValue | None = None
        self._gpu_out: ort.OrtValue | None = None
        self._gpu_pitch_scale: ort.OrtValue | None = None
        self._gpu_pitchf: tuple[ort.OrtValue, ort.OrtValue] | None = None
        self._gpu_pitchf_dirty: bool = False
        self._pitchf_zeroed: bool = True
        self._gpu_rng: tuple[ort.OrtValue, ort.OrtValue] | None = None
        self._gpu_retr: tuple[ort.OrtValue, ort.OrtValue] | None = None
        self._gpu_retr_dirty: bool = False
        self._retr_zeroed: bool = True
        self._gpu_valid_mask: ort.OrtValue | None = None
        self._gpu_index_ratio: ort.OrtValue | None = None
        self._gpu_index_tables: dict[str, ort.OrtValue] = {}
        self._cpu_index_tables: dict[str, ort.OrtValue] = {}
        self._run_options: tuple[ort.RunOptions, ort.RunOptions] | None = None
        self._captured_webgpu_graph_ids: tuple[int, ...] = ()
        self._wgpu_out_src: tuple[ort.OrtValue, ...] = ()
        self._wgpu_out_dsts: tuple[tuple[ort.OrtValue, ...], tuple[ort.OrtValue, ...]] | None = None
        self._last_pitch_shift: int = 0
        self._ov_out: tuple[ort.OrtValue, ort.OrtValue] | None = None
        self._ov_pitchf: tuple[ort.OrtValue, ort.OrtValue] | None = None
        self._ov_retr: tuple[ort.OrtValue, ort.OrtValue] | None = None

        if cuda_graph_enabled:
            from .providers.cuda import get_cudart_memcpy_d2h

            self._cuda_memcpy_d2h = get_cudart_memcpy_d2h()
            self._gpu_audio = ort.OrtValue.ortvalue_from_shape_and_type(
                [1, convert_size], np.float32, "cuda", device_index
            )
            self._gpu_out = ort.OrtValue.ortvalue_from_shape_and_type([out_samples], np.float32, "cuda", device_index)
            ro0 = ort.RunOptions()
            ro0.add_run_config_entry("gpu_graph_id", "0")
            needs_ping_pong = is_f0 or has_index
            io0 = session.io_binding()
            io0.bind_ortvalue_input("audio", self._gpu_audio)
            io0.bind_ortvalue_output("audio_out", self._gpu_out)

            if needs_ping_pong:
                ro1 = ort.RunOptions()
                ro1.add_run_config_entry("gpu_graph_id", "1")
                self._run_options = (ro0, ro1)
                io1 = session.io_binding()
                io1.bind_ortvalue_input("audio", self._gpu_audio)
                io1.bind_ortvalue_output("audio_out", self._gpu_out)

                if is_f0:
                    assert self._pitchf_bufs is not None
                    self._gpu_pitch_scale = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1], np.float32, "cuda", device_index
                    )
                    self._gpu_pitch_scale.update_inplace(self._pitch_scale_buf)
                    pf_gpu0 = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, up_frames], np.float32, "cuda", device_index
                    )
                    pf_gpu1 = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, up_frames], np.float32, "cuda", device_index
                    )
                    pf_gpu0.update_inplace(self._pitchf_bufs[0])
                    pf_gpu1.update_inplace(self._pitchf_bufs[1])
                    self._gpu_pitchf = (pf_gpu0, pf_gpu1)
                    io0.bind_ortvalue_input("prev_pitchf", pf_gpu0)
                    io0.bind_ortvalue_input("pitch_scale", self._gpu_pitch_scale)
                    io0.bind_ortvalue_output("next_pitchf", pf_gpu1)
                    io1.bind_ortvalue_input("prev_pitchf", pf_gpu1)
                    io1.bind_ortvalue_input("pitch_scale", self._gpu_pitch_scale)
                    io1.bind_ortvalue_output("next_pitchf", pf_gpu0)

                if has_index:
                    assert self._retr_bufs is not None
                    retr_gpu0 = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, self.emb_out_frames, emb_channels], np.float32, "cuda", device_index
                    )
                    retr_gpu1 = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, self.emb_out_frames, emb_channels], np.float32, "cuda", device_index
                    )
                    retr_gpu0.update_inplace(self._retr_bufs[0])
                    retr_gpu1.update_inplace(self._retr_bufs[1])
                    self._gpu_retr = (retr_gpu0, retr_gpu1)
                    self._gpu_valid_mask = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, self.emb_out_frames, 1], np.float32, "cuda", device_index
                    )
                    self._gpu_valid_mask.update_inplace(self._valid_mask_buf)
                    self._gpu_index_ratio = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1], np.float32, "cuda", device_index
                    )
                    self._gpu_index_ratio.update_inplace(self._index_ratio_buf)
                    io0.bind_ortvalue_input("prev_retr_feats", retr_gpu0)
                    io0.bind_ortvalue_input("retr_valid_mask", self._gpu_valid_mask)
                    io0.bind_ortvalue_input("index_ratio", self._gpu_index_ratio)
                    io0.bind_ortvalue_output("next_retr_feats", retr_gpu1)
                    io1.bind_ortvalue_input("prev_retr_feats", retr_gpu1)
                    io1.bind_ortvalue_input("retr_valid_mask", self._gpu_valid_mask)
                    io1.bind_ortvalue_input("index_ratio", self._gpu_index_ratio)
                    io1.bind_ortvalue_output("next_retr_feats", retr_gpu0)
                    if index_arrays:
                        for name, arr in index_arrays.items():
                            gpu_tbl = ort.OrtValue.ortvalue_from_numpy(arr, "cuda", device_index)
                            self._gpu_index_tables[name] = gpu_tbl
                            io0.bind_ortvalue_input(name, gpu_tbl)
                            io1.bind_ortvalue_input(name, gpu_tbl)

                self._io_bindings = (io0, io1)
            else:
                self._run_options = (ro0, ro0)
                self._io_bindings = (io0, io0)
        elif fixed_gpu_iobinding:
            try:
                from .providers.cuda import get_cudart_memcpy_d2d, get_cudart_memcpy_d2h

                self._cuda_memcpy_d2h = get_cudart_memcpy_d2h()
                self._cuda_memcpy_d2d = get_cudart_memcpy_d2d()
                self._gpu_audio = ort.OrtValue.ortvalue_from_shape_and_type(
                    [1, convert_size], np.float32, "cuda", device_index
                )
                self._gpu_p_len = ort.OrtValue.ortvalue_from_shape_and_type([1], np.int64, "cuda", device_index)
                self._gpu_p_len.update_inplace(self._p_len_buf)
                self._gpu_out = ort.OrtValue.ortvalue_from_shape_and_type(
                    [out_samples], np.float32, "cuda", device_index
                )
                io0 = session.io_binding()
                io0.bind_ortvalue_input("audio", self._gpu_audio)
                io0.bind_ortvalue_input("p_len", self._gpu_p_len)
                io0.bind_ortvalue_output("audio_out", self._gpu_out)
                if is_f0:
                    assert self._pitchf_bufs is not None
                    self._gpu_pitch_scale = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1], np.float32, "cuda", device_index
                    )
                    self._gpu_pitch_scale.update_inplace(self._pitch_scale_buf)
                    pf_prev = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, up_frames], np.float32, "cuda", device_index
                    )
                    pf_next = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, up_frames], np.float32, "cuda", device_index
                    )
                    pf_prev.update_inplace(self._pitchf_bufs[0])
                    pf_next.update_inplace(self._pitchf_bufs[1])
                    self._gpu_pitchf = (pf_prev, pf_next)
                    io0.bind_ortvalue_input("prev_pitchf", pf_prev)
                    io0.bind_ortvalue_input("pitch_scale", self._gpu_pitch_scale)
                    io0.bind_ortvalue_output("next_pitchf", pf_next)
                if has_index:
                    assert self._retr_bufs is not None
                    retr_prev = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, self.emb_out_frames, emb_channels], np.float32, "cuda", device_index
                    )
                    retr_next = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, self.emb_out_frames, emb_channels], np.float32, "cuda", device_index
                    )
                    retr_prev.update_inplace(self._retr_bufs[0])
                    retr_next.update_inplace(self._retr_bufs[1])
                    self._gpu_retr = (retr_prev, retr_next)
                    self._gpu_valid_mask = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1, self.emb_out_frames, 1], np.float32, "cuda", device_index
                    )
                    self._gpu_valid_mask.update_inplace(self._valid_mask_buf)
                    self._gpu_index_ratio = ort.OrtValue.ortvalue_from_shape_and_type(
                        [1], np.float32, "cuda", device_index
                    )
                    self._gpu_index_ratio.update_inplace(self._index_ratio_buf)
                    io0.bind_ortvalue_input("prev_retr_feats", retr_prev)
                    io0.bind_ortvalue_input("retr_valid_mask", self._gpu_valid_mask)
                    io0.bind_ortvalue_input("index_ratio", self._gpu_index_ratio)
                    io0.bind_ortvalue_output("next_retr_feats", retr_next)
                    if index_arrays:
                        for name, arr in index_arrays.items():
                            gpu_tbl = ort.OrtValue.ortvalue_from_numpy(arr, "cuda", device_index)
                            self._gpu_index_tables[name] = gpu_tbl
                            io0.bind_ortvalue_input(name, gpu_tbl)
                self._io_bindings = (io0, io0)
                self._fixed_gpu_iobinding = True
            except (RuntimeError, ValueError) as exc:
                logger.debug(
                    "CUDA OrtValue allocation unavailable for fixed GPU IOBinding (%s); falling back to host IOBinding.",
                    exc,
                )
                self._cuda_memcpy_d2h = None
                self._cuda_memcpy_d2d = None
                self._gpu_audio = None
                self._gpu_p_len = None
                self._gpu_out = None
                self._gpu_pitch_scale = None
                self._gpu_pitchf = None
                self._gpu_retr = None
                self._gpu_valid_mask = None
                self._gpu_index_ratio = None
                self._gpu_index_tables.clear()
                self._fixed_gpu_iobinding = False

        if webgpu_graph_enabled and not self.cuda_graph_enabled and not self._fixed_gpu_iobinding:
            try:
                self._gpu_audio = session.create_ortvalue_from_shape_and_type(
                    [1, convert_size], np.float32, "webgpu", 0
                )
                self._gpu_out = session.create_ortvalue_from_shape_and_type([out_samples], np.float32, "webgpu", 0)
                self._ov_out = (
                    ort.OrtValue.ortvalue_from_numpy(self._out_bufs[0]),
                    ort.OrtValue.ortvalue_from_numpy(self._out_bufs[1]),
                )
                self._wgpu_out_src = (self._gpu_out,)
                self._wgpu_out_dsts = ((self._ov_out[0],), (self._ov_out[1],))

                has_gpu_rng = any(getattr(inp, "name", "") == "prev_rng_phase" for inp in session.get_inputs())
                needs_ping_pong = is_f0 or has_index or has_gpu_rng

                ro0 = ort.RunOptions()
                ro0.add_run_config_entry("gpu_graph_id", "0")
                io0 = session.io_binding()
                io0.bind_ortvalue_input("audio", self._gpu_audio)
                io0.bind_ortvalue_output("audio_out", self._gpu_out)

                if needs_ping_pong:
                    ro1 = ort.RunOptions()
                    ro1.add_run_config_entry("gpu_graph_id", "1")
                    io1 = session.io_binding()
                    io1.bind_ortvalue_input("audio", self._gpu_audio)
                    io1.bind_ortvalue_output("audio_out", self._gpu_out)
                    self._run_options = (ro0, ro1)
                    self._io_bindings = (io0, io1)
                    self._captured_webgpu_graph_ids = (0, 1)
                else:
                    io1 = io0
                    self._run_options = (ro0, ro0)
                    self._io_bindings = (io0, io0)
                    self._captured_webgpu_graph_ids = (0,)

                if is_f0:
                    assert self._pitchf_bufs is not None
                    self._gpu_pitch_scale = session.create_ortvalue_from_shape_and_type([1], np.float32, "webgpu", 0)
                    self._gpu_pitch_scale.update_inplace(self._pitch_scale_buf)
                    pf_gpu0 = session.create_ortvalue_from_shape_and_type([1, up_frames], np.float32, "webgpu", 0)
                    pf_gpu1 = session.create_ortvalue_from_shape_and_type([1, up_frames], np.float32, "webgpu", 0)
                    pf_gpu0.update_inplace(self._pitchf_bufs[0])
                    pf_gpu1.update_inplace(self._pitchf_bufs[1])
                    self._gpu_pitchf = (pf_gpu0, pf_gpu1)
                    self._ov_pitchf = (
                        ort.OrtValue.ortvalue_from_numpy(self._pitchf_bufs[0]),
                        ort.OrtValue.ortvalue_from_numpy(self._pitchf_bufs[1]),
                    )
                    io0.bind_ortvalue_input("prev_pitchf", pf_gpu0)
                    io0.bind_ortvalue_input("pitch_scale", self._gpu_pitch_scale)
                    io0.bind_ortvalue_output("next_pitchf", pf_gpu1)
                    io1.bind_ortvalue_input("prev_pitchf", pf_gpu1)
                    io1.bind_ortvalue_input("pitch_scale", self._gpu_pitch_scale)
                    io1.bind_ortvalue_output("next_pitchf", pf_gpu0)

                if has_gpu_rng:
                    rng_gpu0 = session.create_ortvalue_from_shape_and_type([1], np.float32, "webgpu", 0)
                    rng_gpu1 = session.create_ortvalue_from_shape_and_type([1], np.float32, "webgpu", 0)
                    rng_gpu0.update_inplace(self._rng_init_buf)
                    rng_gpu1.update_inplace(self._rng_init_buf)
                    self._gpu_rng = (rng_gpu0, rng_gpu1)
                    io0.bind_ortvalue_input("prev_rng_phase", rng_gpu0)
                    io0.bind_ortvalue_output("next_rng_phase", rng_gpu1)
                    io1.bind_ortvalue_input("prev_rng_phase", rng_gpu1)
                    io1.bind_ortvalue_output("next_rng_phase", rng_gpu0)

                if has_index:
                    assert self._retr_bufs is not None
                    retr_gpu0 = session.create_ortvalue_from_shape_and_type(
                        [1, self.emb_out_frames, emb_channels], np.float32, "webgpu", 0
                    )
                    retr_gpu1 = session.create_ortvalue_from_shape_and_type(
                        [1, self.emb_out_frames, emb_channels], np.float32, "webgpu", 0
                    )
                    retr_gpu0.update_inplace(self._retr_bufs[0])
                    retr_gpu1.update_inplace(self._retr_bufs[1])
                    self._gpu_retr = (retr_gpu0, retr_gpu1)
                    self._ov_retr = (
                        ort.OrtValue.ortvalue_from_numpy(self._retr_bufs[0]),
                        ort.OrtValue.ortvalue_from_numpy(self._retr_bufs[1]),
                    )
                    self._gpu_valid_mask = session.create_ortvalue_from_shape_and_type(
                        [1, self.emb_out_frames, 1], np.float32, "webgpu", 0
                    )
                    self._gpu_valid_mask.update_inplace(self._valid_mask_buf)
                    self._gpu_index_ratio = session.create_ortvalue_from_shape_and_type([1], np.float32, "webgpu", 0)
                    self._gpu_index_ratio.update_inplace(self._index_ratio_buf)
                    io0.bind_ortvalue_input("prev_retr_feats", retr_gpu0)
                    io0.bind_ortvalue_input("retr_valid_mask", self._gpu_valid_mask)
                    io0.bind_ortvalue_input("index_ratio", self._gpu_index_ratio)
                    io0.bind_ortvalue_output("next_retr_feats", retr_gpu1)
                    io1.bind_ortvalue_input("prev_retr_feats", retr_gpu1)
                    io1.bind_ortvalue_input("retr_valid_mask", self._gpu_valid_mask)
                    io1.bind_ortvalue_input("index_ratio", self._gpu_index_ratio)
                    io1.bind_ortvalue_output("next_retr_feats", retr_gpu0)

                self._webgpu_graph_enabled = True
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "WebGPU OrtValue allocation unavailable for graph capture (%s); falling back to host IOBinding.",
                    exc,
                )
                self._gpu_audio = None
                self._gpu_out = None
                self._gpu_pitch_scale = None
                self._gpu_pitchf = None
                self._gpu_rng = None
                self._gpu_retr = None
                self._gpu_valid_mask = None
                self._gpu_index_ratio = None
                self._ov_out = None
                self._ov_pitchf = None
                self._ov_retr = None
                self._run_options = None
                self._captured_webgpu_graph_ids = ()
                self._wgpu_out_src = ()
                self._wgpu_out_dsts = None
                self._webgpu_graph_enabled = False

        if not self.cuda_graph_enabled and not self._fixed_gpu_iobinding and not self._webgpu_graph_enabled:
            self._ov_out = (
                ort.OrtValue.ortvalue_from_numpy(self._out_bufs[0]),
                ort.OrtValue.ortvalue_from_numpy(self._out_bufs[1]),
            )
            self._io_bindings = (session.io_binding(), session.io_binding())
            self._io_bindings[0].bind_ortvalue_output("audio_out", self._ov_out[0])
            self._io_bindings[1].bind_ortvalue_output("audio_out", self._ov_out[1])

            if is_f0:
                assert self._pitchf_bufs is not None
                self._ov_pitchf = (
                    ort.OrtValue.ortvalue_from_numpy(self._pitchf_bufs[0]),
                    ort.OrtValue.ortvalue_from_numpy(self._pitchf_bufs[1]),
                )
                self._io_bindings[0].bind_ortvalue_output("next_pitchf", self._ov_pitchf[1])
                self._io_bindings[1].bind_ortvalue_output("next_pitchf", self._ov_pitchf[0])

            if has_index:
                assert self._retr_bufs is not None
                self._ov_retr = (
                    ort.OrtValue.ortvalue_from_numpy(self._retr_bufs[0]),
                    ort.OrtValue.ortvalue_from_numpy(self._retr_bufs[1]),
                )
                self._io_bindings[0].bind_ortvalue_output("next_retr_feats", self._ov_retr[1])
                self._io_bindings[1].bind_ortvalue_output("next_retr_feats", self._ov_retr[0])
                if index_arrays:
                    for name, arr in index_arrays.items():
                        self._cpu_index_tables[name] = ort.OrtValue.ortvalue_from_numpy(arr)

        self._slot = 0

    def _copy_d2h(
        self,
        gpu_ov: ort.OrtValue,
        dst_buf: np.ndarray,
        dst_ov: ort.OrtValue | None = None,
    ) -> None:
        if self._cuda_memcpy_d2h is not None:
            self._cuda_memcpy_d2h(int(dst_buf.ctypes.data), int(gpu_ov.data_ptr()), int(dst_buf.nbytes))
        elif self._webgpu_graph_enabled:
            target_ov = dst_ov if dst_ov is not None else ort.OrtValue.ortvalue_from_numpy(dst_buf)
            _copy_webgpu_tensors((gpu_ov,), (target_ov,))
        else:
            np.copyto(dst_buf, gpu_ov.numpy())

    def close(self) -> None:
        if not self._captured_webgpu_graph_ids:
            return
        ids = self._captured_webgpu_graph_ids
        self._captured_webgpu_graph_ids = ()
        release_fn = getattr(self.onnx_session, "release_captured_graph", None)
        if release_fn is None:
            return
        for gid in ids:
            try:
                release_fn(gid)
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()

    @property
    def pitchf_buffer(self) -> np.ndarray | None:
        if self._pitchf_bufs is None:
            return None
        return self._pitchf_bufs[self._slot]

    def reset_buffers(self) -> None:
        self._slot = 0
        self._gpu_pitchf_dirty = False
        self._pitchf_zeroed = True
        self._gpu_retr_dirty = False
        self._retr_zeroed = True
        if self._pitchf_bufs is not None:
            self._pitchf_bufs[0].fill(0.0)
            self._pitchf_bufs[1].fill(0.0)
            if self._gpu_pitchf is not None:
                self._gpu_pitchf[0].update_inplace(self._pitchf_bufs[0])
                self._gpu_pitchf[1].update_inplace(self._pitchf_bufs[1])
        if self._gpu_rng is not None:
            self._gpu_rng[0].update_inplace(self._rng_init_buf)
            self._gpu_rng[1].update_inplace(self._rng_init_buf)
        if self._retr_bufs is not None:
            self._retr_bufs[0].fill(0.0)
            self._retr_bufs[1].fill(0.0)
            self._valid_mask_buf.fill(0.0)
            self._retr_valid_bits = 0
            self._last_mask_bits = -1
            self._last_index_ratio = -1.0
            if self._gpu_retr is not None:
                self._gpu_retr[0].update_inplace(self._retr_bufs[0])
                self._gpu_retr[1].update_inplace(self._retr_bufs[1])

    def advance_silence(self, hop_frames: int, query_len: int = 0) -> None:
        """Advance rolling F0 and retrieved-feature histories across a gated silence chunk."""
        slot = self._slot
        if self._pitchf_bufs is not None and hop_frames > 0 and not self._pitchf_zeroed:
            buf = self._pitchf_bufs[slot]
            scratch = self._pitchf_bufs[slot ^ 1]
            buf_len = buf.shape[1]
            target_slot = 0 if self._fixed_gpu_iobinding else slot
            if hop_frames >= buf_len:
                buf.fill(0.0)
                if self._gpu_pitchf is not None:
                    self._gpu_pitchf[target_slot].update_inplace(buf)
                self._gpu_pitchf_dirty = False
                self._pitchf_zeroed = True
            else:
                if self._gpu_pitchf is not None and self._gpu_pitchf_dirty:
                    dst_ov = self._ov_pitchf[slot] if self._ov_pitchf is not None else None
                    self._copy_d2h(self._gpu_pitchf[target_slot], buf, dst_ov)
                    self._gpu_pitchf_dirty = False
                if not np.any(buf):
                    self._pitchf_zeroed = True
                else:
                    keep = buf_len - hop_frames
                    np.copyto(scratch[0, :keep], buf[0, hop_frames:])
                    scratch[0, keep:].fill(0.0)
                    np.copyto(buf, scratch)
                    if self._gpu_pitchf is not None:
                        self._gpu_pitchf[target_slot].update_inplace(buf)
                    if not np.any(buf):
                        self._pitchf_zeroed = True

        if self._retr_bufs is not None and query_len > 0 and not self._retr_zeroed:
            buf = self._retr_bufs[slot]
            scratch = self._retr_bufs[slot ^ 1]
            target_slot = 0 if self._fixed_gpu_iobinding else slot
            if query_len >= self.emb_out_frames or self._retr_valid_bits == 0:
                self._retr_valid_bits = 0
                buf.fill(0.0)
                if self._gpu_retr is not None:
                    self._gpu_retr[target_slot].update_inplace(buf)
                self._gpu_retr_dirty = False
                self._retr_zeroed = True
            else:
                if self._gpu_retr is not None and self._gpu_retr_dirty:
                    dst_ov = self._ov_retr[slot] if self._ov_retr is not None else None
                    self._copy_d2h(self._gpu_retr[target_slot], buf, dst_ov)
                    self._gpu_retr_dirty = False
                self._retr_valid_bits >>= query_len
                if self._retr_valid_bits == 0:
                    buf.fill(0.0)
                else:
                    keep = self.emb_out_frames - query_len
                    np.copyto(scratch[0, :keep], buf[0, query_len:])
                    scratch[0, keep:].fill(0.0)
                    np.copyto(buf, scratch)
                if self._gpu_retr is not None:
                    self._gpu_retr[target_slot].update_inplace(buf)
                if self._retr_valid_bits == 0:
                    self._retr_zeroed = True

    def advance_pitch_history_silence(self, hop_frames: int) -> None:
        self.advance_silence(hop_frames, 0)

    def _prepare_index_step(self, index_ratio: float) -> None:
        q = self._index_query_len
        rem = self.emb_out_frames - q
        new_bits = ((self._retr_valid_bits >> q) | (((1 << q) - 1) << rem)) & self._full_valid_mask_bits
        self._retr_valid_bits = new_bits
        if new_bits != self._last_mask_bits:
            mask_buf = self._valid_mask_buf
            for i in range(self.emb_out_frames):
                mask_buf[0, i, 0] = 1.0 if ((new_bits >> i) & 1) else 0.0
            self._last_mask_bits = new_bits
            if self._gpu_valid_mask is not None:
                self._gpu_valid_mask.update_inplace(mask_buf)
        ratio = float(index_ratio)
        if ratio != self._last_index_ratio:
            self._index_ratio_buf[0] = ratio
            self._last_index_ratio = ratio
            if self._gpu_index_ratio is not None:
                self._gpu_index_ratio.update_inplace(self._index_ratio_buf)

    def run(self, audio_1d: np.ndarray, pitch_shift: int, index_ratio: float = 0.0) -> np.ndarray:
        if audio_1d.dtype == np.float32 and audio_1d.flags.c_contiguous and audio_1d.shape[0] == self.convert_size:
            audio_2d = audio_1d.reshape(1, self.convert_size)
        else:
            np.copyto(self._audio_buf[0], audio_1d, casting="unsafe")
            audio_2d = self._audio_buf

        if self.has_index:
            self._prepare_index_step(index_ratio)

        if self._pitchf_bufs is not None:
            self._pitchf_zeroed = False
        if self._retr_bufs is not None:
            self._retr_zeroed = False

        slot = self._slot
        io = self._io_bindings[slot]
        out_buf = self._out_bufs[slot]
        if self.cuda_graph_enabled:
            assert self._gpu_audio is not None and self._gpu_out is not None and self._run_options is not None
            self._gpu_audio.update_inplace(audio_2d)
            if self._gpu_pitch_scale is not None and pitch_shift != self._last_pitch_shift:
                self._pitch_scale_buf[0] = 1.0 if pitch_shift == 0 else float(2.0 ** (pitch_shift / 12.0))
                self._gpu_pitch_scale.update_inplace(self._pitch_scale_buf)
                self._last_pitch_shift = pitch_shift

            self.onnx_session.run_with_iobinding(io, self._run_options[slot])
            io.synchronize_outputs()
            self._copy_d2h(self._gpu_out, out_buf)
            next_slot = slot ^ 1
            if self._gpu_pitchf is not None and self._pitchf_bufs is not None:
                self._copy_d2h(self._gpu_pitchf[next_slot], self._pitchf_bufs[next_slot])
            if self._gpu_retr is not None:
                self._gpu_retr_dirty = True
            self._slot = next_slot
            return out_buf

        if self._webgpu_graph_enabled:
            assert self._gpu_audio is not None and self._run_options is not None and self._wgpu_out_dsts is not None
            self._gpu_audio.update_inplace(audio_2d)
            if self._gpu_pitch_scale is not None and pitch_shift != self._last_pitch_shift:
                self._pitch_scale_buf[0] = 1.0 if pitch_shift == 0 else float(2.0 ** (pitch_shift / 12.0))
                self._gpu_pitch_scale.update_inplace(self._pitch_scale_buf)
                self._last_pitch_shift = pitch_shift

            self.onnx_session.run_with_iobinding(io, self._run_options[slot])
            _copy_webgpu_tensors(self._wgpu_out_src, self._wgpu_out_dsts[slot])
            if self._gpu_pitchf is not None:
                self._gpu_pitchf_dirty = True
            if self._gpu_retr is not None:
                self._gpu_retr_dirty = True
            self._slot = slot ^ 1
            return out_buf

        if self._fixed_gpu_iobinding:
            assert self._gpu_audio is not None and self._gpu_out is not None
            self._gpu_audio.update_inplace(audio_2d)
            if self._gpu_pitch_scale is not None and pitch_shift != self._last_pitch_shift:
                self._pitch_scale_buf[0] = 1.0 if pitch_shift == 0 else float(2.0 ** (pitch_shift / 12.0))
                self._gpu_pitch_scale.update_inplace(self._pitch_scale_buf)
                self._last_pitch_shift = pitch_shift

            self.onnx_session.run_with_iobinding(io)
            io.synchronize_outputs()
            self._copy_d2h(self._gpu_out, out_buf)
            next_slot = slot ^ 1
            if self._gpu_pitchf is not None and self._pitchf_bufs is not None:
                pf_prev, pf_next = self._gpu_pitchf
                next_buf = self._pitchf_bufs[next_slot]
                self._copy_d2h(pf_next, next_buf)
                if self._cuda_memcpy_d2d is not None:
                    self._cuda_memcpy_d2d(int(pf_prev.data_ptr()), int(pf_next.data_ptr()), int(next_buf.nbytes))
                else:
                    pf_prev.update_inplace(next_buf)
            if self._gpu_retr is not None and self._retr_bufs is not None:
                retr_prev, retr_next = self._gpu_retr
                retr_nbytes = int(self._retr_bufs[0].nbytes)
                if self._cuda_memcpy_d2d is not None:
                    self._cuda_memcpy_d2d(int(retr_prev.data_ptr()), int(retr_next.data_ptr()), retr_nbytes)
                    self._gpu_retr_dirty = True
                else:
                    self._copy_d2h(retr_next, self._retr_bufs[next_slot])
                    retr_prev.update_inplace(self._retr_bufs[next_slot])
                    self._gpu_retr_dirty = False
            self._slot = next_slot
            return out_buf

        io.clear_binding_inputs()
        io.bind_cpu_input("audio", audio_2d)
        if self._has_p_len_input:
            io.bind_cpu_input("p_len", self._p_len_buf)
        if self._pitchf_bufs is not None:
            self._pitch_scale_buf[0] = 1.0 if pitch_shift == 0 else float(2.0 ** (pitch_shift / 12.0))
            io.bind_cpu_input("prev_pitchf", self._pitchf_bufs[slot])
            io.bind_cpu_input("pitch_scale", self._pitch_scale_buf)
        if self._retr_bufs is not None:
            io.bind_cpu_input("prev_retr_feats", self._retr_bufs[slot])
            io.bind_cpu_input("retr_valid_mask", self._valid_mask_buf)
            io.bind_cpu_input("index_ratio", self._index_ratio_buf)
            for name, cpu_tbl in self._cpu_index_tables.items():
                io.bind_ortvalue_input(name, cpu_tbl)

        self.onnx_session.run_with_iobinding(io)
        io.synchronize_outputs()
        self._slot = slot ^ 1
        return out_buf


def try_build_boost_fused_runner(
    *,
    device: DeviceConfig,
    embedder_path: Path,
    embedder_output_name: str,
    emb_channels: int,
    pitch_path: Path | None,
    pitch_estimator_type: str | None,
    rvc_path: Path,
    is_f0: bool,
    convert_size: int,
    hop_frames: int,
    extra_frame_sec: float,
    sample_rate: int,
    trim_plan: RvcTrimPlan,
    formant_shift: float,
    index_path: Path | None = None,
    index_query_len: int = 0,
    initial_index_ratio: float = 0.0,
) -> BoostFusedRunner | None:
    """Attempt to build and load a monolithic fused Boost session; return `None` to fall back cleanly."""
    if device.provider == "openvino" and device.device_type == "NPU":
        logger.info("Skipping monolithic Boost fusion on OpenVINO NPU (RVC vocoder runs on CPU).")
        return None

    rvc_check = onnx.load(str(rvc_path), load_external_data=False)
    if not is_standard_boostable_rvc_graph(rvc_check, is_f0=is_f0):
        logger.info("Skipping Boost fusion for non-standard RVC graph: %s", rvc_path.name)
        return None

    boost_index: BoostIndexArtifact | None = None
    index_skip_reason: BoostIndexSkipReason | None = None
    if index_path is not None:
        if float(initial_index_ratio) <= 0.0:
            index_skip_reason = "zero_ratio"
        elif index_query_len > 0:
            boost_index, index_skip_reason = resolve_boost_index_for_device(
                index_path,
                device=device,
                emb_channels=emb_channels,
                cache_dir=BoostOnnxCacheDir,
            )

    ov_cpu = device.is_openvino_cpu()
    apply_ov = device.provider == "openvino" and not ov_cpu
    if ov_cpu:
        from .providers.openvino_cpu import prepare_module

        embedder_path = prepare_module(embedder_path, "embedder", output=embedder_output_name)
        if is_f0 and pitch_path is not None and pitch_estimator_type:
            if pitch_estimator_type == "rmvpe":
                samples = compute_rmvpe_window_spec(convert_size, extra_frame_sec)[1]
            elif pitch_estimator_type == "astraf0":
                samples = max(_ASTRAF0_MIN_SAMPLES, convert_size)
            else:
                samples = convert_size
            pitch_path = prepare_module(pitch_path, pitch_estimator_type, samples=samples)
    is_trt_rtx = device.provider == "tensorrt_rtx"
    apply_cuda_cg = device.provider == "cuda"
    is_mlx = device.provider == "mlx"
    is_webgpu = device.provider == "webgpu"
    apply_webgpu_cg = is_webgpu
    bake_p_len = device.provider in ("cuda", "openvino", "directml", "mlx", "webgpu")
    rewrite_stft = apply_cuda_cg or (
        is_f0
        and (
            is_mlx
            or is_webgpu
            or ((apply_ov or device.provider == "cpu") and pitch_estimator_type in ("fcpe", "astraf0"))
        )
    )
    promote_conv_transpose_2d = (
        is_mlx or ov_cpu or (apply_ov and is_f0 and pitch_estimator_type in ("rmvpe", "astraf0"))
    )
    rewrite_rvc_enc_flow_im2col = is_mlx
    rewrite_rvc_dec_im2col = is_mlx and trim_plan.dec_frames <= _MLX_DEC_IM2COL_MAX_FRAMES
    rewrite_rmvpe_im2col = is_mlx and is_f0 and pitch_estimator_type == "rmvpe"
    ov_gpu_lacks_gru = False
    if apply_ov and is_f0 and pitch_estimator_type == "rmvpe":
        ov_dev = device.metadata.get("ov_device")
        if ov_dev:
            from .providers.openvino import supports_openvino_gpu_gru

            ov_gpu_lacks_gru = not supports_openvino_gpu_gru(str(ov_dev).upper())
    unroll_bigru = is_f0 and pitch_estimator_type == "rmvpe" and (is_webgpu or ov_gpu_lacks_gru)
    apply_fp16 = apply_ov or device.provider in ("cuda", "tensorrt_rtx", "directml", "mlx", "webgpu")
    apply_cpu_embedder_quant = device.provider == "cpu"
    external_index_inputs = (boost_index is not None) and device.provider in ("cuda", "tensorrt_rtx")
    formant_key = round(float(formant_shift), 4) if (is_f0 and abs(formant_shift) >= 1e-6) else 0.0
    key_payload: dict[str, Any] = {
        "kind": "fused",
        "recipe": BOOST_RECIPE_VERSION,
        "ort_version": ort.__version__,
        "provider": device.provider,
        "device_type": device.device_type,
        "embedder": _file_fingerprint(embedder_path),
        "embedder_out": embedder_output_name,
        "emb_channels": emb_channels,
        "pitch": _file_fingerprint(pitch_path) if (is_f0 and pitch_path is not None) else None,
        "pitch_type": pitch_estimator_type if is_f0 else None,
        "rvc": _file_fingerprint(rvc_path),
        "is_f0": is_f0,
        "convert_size": convert_size,
        "hop_frames": hop_frames,
        "extra_frame_sec": round(float(extra_frame_sec), 6),
        "enc_frames": trim_plan.enc_frames,
        "flow_frames": trim_plan.flow_frames,
        "dec_frames": trim_plan.dec_frames,
        "formant_shift": formant_key,
        "ov_patch": "resize" if apply_ov else False,
        "cuda_cg": apply_cuda_cg,
        "webgpu_cg": apply_webgpu_cg,
        "bake_p_len": bake_p_len,
        "rewrite_stft": rewrite_stft,
        "promote_ct2d": promote_conv_transpose_2d,
        "rvc_enc_flow_im2col": rewrite_rvc_enc_flow_im2col,
        "rvc_dec_im2col": rewrite_rvc_dec_im2col,
        "rmvpe_im2col": rewrite_rmvpe_im2col,
        "unroll_bigru": unroll_bigru,
        "fp16": apply_fp16,
        "cpu_emb_q8": CPU_EMBEDDER_QUANT_VERSION if apply_cpu_embedder_quant else None,
        "index_key": boost_index.cache_key if boost_index is not None else None,
        "index_q": index_query_len if boost_index is not None else 0,
        "index_ext_in": external_index_inputs,
    }

    build_meta: dict[str, int] = {}

    def _build(tmp_path: Path) -> None:
        up_frames, out_samples = _build_boost_fused_file(
            tmp_path,
            embedder_path=embedder_path,
            embedder_output_name=embedder_output_name,
            emb_channels=emb_channels,
            pitch_path=pitch_path,
            pitch_estimator_type=pitch_estimator_type,
            rvc_path=rvc_path,
            is_f0=is_f0,
            convert_size=convert_size,
            hop_frames=hop_frames,
            extra_frame_sec=extra_frame_sec,
            trim_plan=trim_plan,
            formant_shift=formant_key,
            apply_openvino_patch=apply_ov,
            apply_cuda_graph_patch=apply_cuda_cg,
            apply_webgpu_graph_patch=apply_webgpu_cg,
            apply_fp16_patch=apply_fp16,
            apply_cpu_embedder_quant=apply_cpu_embedder_quant,
            bake_p_len=bake_p_len,
            rewrite_stft=rewrite_stft,
            promote_conv_transpose_2d=promote_conv_transpose_2d,
            rewrite_rvc_enc_flow_im2col=rewrite_rvc_enc_flow_im2col,
            rewrite_rvc_dec_im2col=rewrite_rvc_dec_im2col,
            rewrite_rmvpe_im2col=rewrite_rmvpe_im2col,
            unroll_rmvpe_bigru=unroll_bigru,
            boost_index=boost_index,
            index_query_len=index_query_len,
            external_index_inputs=external_index_inputs,
        )
        build_meta["up_frames"] = up_frames
        build_meta["out_samples"] = out_samples

    cache_path = resolve_or_build_cached_onnx(
        key_payload,
        _build,
        index_bin_name=boost_index.bin_path.name if boost_index is not None else None,
    )
    upsample_rate = sample_rate // 100 if sample_rate > 0 else 400
    session, providers_list, provider_options = device.create_session(
        cache_path,
        patch_type="rvc_boost_fused",
        target_frames=trim_plan.enc_frames,
        upsample_rate=upsample_rate,
        trim_plan=trim_plan,
    )
    if apply_cuda_cg and "CUDAExecutionProvider" not in session.get_providers():
        logger.warning(
            "Boost fused session fell back off CUDAExecutionProvider (%s); disabling CUDA Graph fused runner.",
            session.get_providers(),
        )
        return None
    if is_trt_rtx and "NvTensorRTRTXExecutionProvider" not in session.get_providers():
        logger.warning(
            "Boost fused session fell back off NvTensorRTRTXExecutionProvider (%s); disabling TRT-RTX fused runner.",
            session.get_providers(),
        )
        return None
    if is_mlx and "MLXExecutionProvider" not in session.get_providers():
        logger.warning(
            "Boost fused session fell back off MLXExecutionProvider (%s); disabling MLX fused runner.",
            session.get_providers(),
        )
        return None
    if is_webgpu and "WebGpuExecutionProvider" not in session.get_providers():
        logger.warning(
            "Boost fused session fell back off WebGpuExecutionProvider (%s); disabling WebGPU fused runner.",
            session.get_providers(),
        )
        return None

    out_shape = session.get_outputs()[0].shape
    out_samples = (
        build_meta["out_samples"]
        if "out_samples" in build_meta
        else (
            int(out_shape[0])
            if (out_shape and isinstance(out_shape[0], int) and out_shape[0] > 0)
            else _probe_rvc_out_samples(
                patch_rvc_model_for_progressive_trim(rvc_path, trim_plan)[0] if trim_plan.is_trimmed else rvc_path,
                is_f0=is_f0,
                enc_frames=trim_plan.enc_frames,
                emb_channels=emb_channels,
            )
        )
    )
    if boost_index is not None:
        retr_in = next(inp for inp in session.get_inputs() if inp.name == "prev_retr_feats")
        emb_out_frames = int(retr_in.shape[1])
        up_frames = emb_out_frames * 2
    elif "up_frames" in build_meta:
        up_frames = build_meta["up_frames"]
        emb_out_frames = up_frames // 2
    elif is_f0:
        pf_in = next(inp for inp in session.get_inputs() if inp.name == "prev_pitchf")
        up_frames = int(pf_in.shape[1])
        emb_out_frames = up_frames // 2
    else:
        up_frames = trim_plan.enc_frames
        emb_out_frames = up_frames // 2

    index_arrays = load_boost_index_arrays(boost_index) if (boost_index is not None and external_index_inputs) else None

    logger.info(
        "Boost fused session ready for %s (providers=%s, enc=%d, flow=%d, dec=%d, up=%d, out=%d, index=%s, skip=%s)",
        rvc_path.name,
        session.get_providers(),
        trim_plan.enc_frames,
        trim_plan.flow_frames,
        trim_plan.dec_frames,
        up_frames,
        out_samples,
        boost_index.mode if boost_index is not None else "none",
        index_skip_reason,
    )
    return BoostFusedRunner(
        session=session,
        providers_list=providers_list,
        provider_options=provider_options,
        cache_path=cache_path,
        convert_size=convert_size,
        enc_frames=trim_plan.enc_frames,
        up_frames=up_frames,
        out_samples=out_samples,
        is_f0=is_f0,
        cuda_graph_enabled=apply_cuda_cg,
        webgpu_graph_enabled=apply_webgpu_cg,
        fixed_gpu_iobinding=is_trt_rtx,
        bake_p_len=bake_p_len,
        device_index=device.device_index,
        emb_out_frames=emb_out_frames,
        emb_channels=emb_channels,
        has_index=boost_index is not None,
        index_query_len=index_query_len,
        index_skip_reason=index_skip_reason,
        index_arrays=index_arrays,
    )


__all__ = [
    "BOOST_CACHE_MAX_ENTRIES",
    "BoostFusedRunner",
    "BoostOnnxCacheDir",
    "FormantWarpSpec",
    "compute_formant_warp_spec",
    "compute_rmvpe_window_spec",
    "fold_fcpe_squeeze_if",
    "fuse_embedder_qkv_gemms",
    "fuse_rvc_enc_p_qkv_convs",
    "is_standard_boostable_rvc_graph",
    "optimize_static_onnx_basic",
    "prefix_graph",
    "promote_1d_conv_islands_to_2d",
    "prune_dead_nodes",
    "resolve_or_build_cached_onnx",
    "rewrite_1d_conv_transpose_to_2d",
    "rewrite_fcpe_splits_to_slices",
    "rewrite_rmvpe_intermediate_conv3x3_to_im2col_matmul",
    "rewrite_rvc_dec_resblock_conv1d_to_im2col_matmul",
    "rewrite_rvc_enc_flow_conv1d_to_im2col_matmul",
    "rewrite_static_bigru_to_unrolled",
    "rewrite_stft_nodes_to_conv1d",
    "rewrite_webgpu_cpu_fallback_nodes",
    "trim_static_pos_conv_embed",
    "try_build_boost_fused_runner",
]
