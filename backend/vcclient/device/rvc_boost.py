"""Boost Mode ONNX graph builders, Tier-2 LRU cache, and zero-allocation inference runners.

Provides two EP-appropriate execution paths while keeping canonical `.onnx` assets device-agnostic:
- GPU-resident `OrtValue` chaining (`BoostGpuChainRunner`) for `tensorrt_rtx`, reusing shared
  `Embedder` and `PitchEstimator` sessions with a compact shape-specialized Boost RVC graph.
- Monolithic static-shape graph fusion (`BoostFusedRunner`) for `cuda` (with CUDA Graph capture
  and replay via `STFT -> Conv1D` rewrite and baked `p_len`), `directml`, `cpu`, `openvino` GPU,
  `coreml`, `webgpu`, and CPU fallback, fusing embedder, pitch estimation, rolling F0 update,
  optional fixed formant warping, Mel quantization, and progressively trimmed RVC into one session.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from vcclient.logger import logger

from .data_types import DeviceConfig
from .fp16_patch import convert_embedder_to_selective_fp16, convert_rvc_to_selective_fp16
from .openvino_patch import patch_rmvpe_model_for_openvino, patch_rvc_model_for_openvino
from .rvc_trim_patch import RvcTrimPlan, patch_rvc_model_for_progressive_trim
from .tensorrt_rtx_patch import _convert_rmvpe_resunet_to_fp16

BoostOnnxCacheDir = Path(tempfile.gettempdir()) / "vcclient" / "boost_onnx_cache"
BOOST_CACHE_MAX_ENTRIES = 2
BOOST_RECIPE_VERSION = "v5"

_RMVPE_HOP_SAMPLES = 160
_RMVPE_BLOCK_FRAMES = 32
_RMVPE_BLOCK_SAMPLES = _RMVPE_HOP_SAMPLES * _RMVPE_BLOCK_FRAMES
_RMVPE_THRESHOLD_VALUE = 0.3
_FCPE_MIN_SAMPLES = 3200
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


def _evict_boost_cache_lru(cache_dir: Path, max_entries: int = BOOST_CACHE_MAX_ENTRIES) -> None:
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
            logger.debug("Evicted old Boost ONNX cache entry: %s", oldest.name)
        except OSError:
            continue


def resolve_or_build_cached_onnx(
    cache_key_payload: dict[str, Any],
    builder_fn: Callable[[Path], None],
    *,
    cache_dir: Path | None = None,
    max_entries: int = BOOST_CACHE_MAX_ENTRIES,
) -> Path:
    """Return a cached derived Boost ONNX file path, building and LRU-evicting atomically on miss."""
    target_dir = BoostOnnxCacheDir if cache_dir is None else cache_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        json.dumps(cache_key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    prefix = str(cache_key_payload.get("kind", "boost"))
    cache_path = target_dir / f"{prefix}_{digest}.onnx"

    if cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            os.utime(cache_path, None)
        except OSError:
            pass
        _evict_boost_cache_lru(target_dir, max_entries=max_entries)
        logger.info("Reusing cached Boost ONNX graph: %s", cache_path.name)
        return cache_path

    tmp_path = target_dir / f".{cache_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        builder_fn(tmp_path)
        onnx.checker.check_model(str(tmp_path))
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    _evict_boost_cache_lru(target_dir, max_entries=max_entries)
    logger.info("Built and cached Boost ONNX graph: %s", cache_path.name)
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


def _build_boost_rvc_2x_file(
    out_path: Path,
    *,
    rvc_path: Path,
    is_f0: bool,
    emb_out_frames: int,
    emb_channels: int,
    trim_plan: RvcTrimPlan,
    formant_shift: float,
    apply_openvino_patch: bool,
    apply_fp16_patch: bool = False,
) -> int:
    loaded_rvc = _load_trimmed_rvc_model(rvc_path, trim_plan, apply_openvino_patch=apply_openvino_patch)
    if loaded_rvc is None:
        raise ValueError(f"Model {rvc_path.name} is not compatible with Boost Mode graph specialization.")
    rvc_model, rvc_probe_source = loaded_rvc

    enc_frames = trim_plan.enc_frames
    apply_formant = is_f0 and abs(formant_shift) >= 1e-6

    prefix_nodes: list[onnx.NodeProto] = []
    prefix_inits: list[onnx.TensorProto] = []
    up_frames = _append_upsample_2x_nodes(
        prefix_nodes,
        prefix_inits,
        input_name="feats_50",
        output_name="__boost_up_feats",
        emb_out_frames=emb_out_frames,
        emb_channels=emb_channels,
        prefix="__boost_up",
    )
    if apply_formant:
        spec = compute_formant_warp_spec(up_frames, enc_frames, formant_shift)
        _append_feature_formant_warp_nodes(
            prefix_nodes,
            prefix_inits,
            input_name="__boost_up_feats",
            output_name="feats",
            spec=spec,
            prefix="__boost_fw",
        )
    else:
        aligned = _append_right_align_nodes(
            prefix_nodes,
            prefix_inits,
            input_name="__boost_up_feats",
            output_name="feats",
            src_frames=up_frames,
            target_frames=enc_frames,
            rank=3,
            axis=1,
            prefix="__boost_align",
        )
        if aligned != "feats":
            prefix_nodes.append(helper.make_node("Identity", [aligned], ["feats"], name="__boost_feats_id"))

    graph = rvc_model.graph
    new_inputs = [
        helper.make_tensor_value_info("feats_50", TensorProto.FLOAT, [1, emb_out_frames, emb_channels]),
        helper.make_tensor_value_info("p_len", TensorProto.INT64, [1]),
    ]
    if is_f0:
        new_inputs.extend(
            [
                helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, enc_frames]),
                helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, enc_frames]),
            ]
        )
    del graph.input[:]
    graph.input.extend(new_inputs)
    prefix_inits.append(helper.make_tensor("sid", TensorProto.INT64, [1], [0]))
    graph.initializer.extend(prefix_inits)
    for idx, node in enumerate(prefix_nodes):
        graph.node.insert(idx, node)

    out_samples = _probe_rvc_out_samples(
        rvc_probe_source, is_f0=is_f0, enc_frames=enc_frames, emb_channels=emb_channels
    )
    orig_out_name = graph.output[0].name
    if orig_out_name == "audio_out":
        orig_out_name = "__boost_raw_audio_out"
        for node in graph.node:
            for idx, val in enumerate(node.output):
                if val == "audio_out":
                    node.output[idx] = orig_out_name
            for idx, val in enumerate(node.input):
                if val == "audio_out":
                    node.input[idx] = orig_out_name
    graph.initializer.append(helper.make_tensor("__boost_out_1d", TensorProto.INT64, [1], [-1]))
    graph.node.append(
        helper.make_node("Reshape", [orig_out_name, "__boost_out_1d"], ["audio_out"], name="__boost_out_reshape")
    )
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("audio_out", TensorProto.FLOAT, [out_samples]))

    if apply_fp16_patch:
        rvc_model, n_rvc_fp16 = convert_rvc_to_selective_fp16(rvc_model)
        if n_rvc_fp16 > 0:
            logger.info("Converted %d RVC Boost rvc2x node(s) to selective FP16.", n_rvc_fp16)

    onnx.save(rvc_model, str(out_path))
    return out_samples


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
    apply_fp16_patch: bool = False,
) -> tuple[int, int]:
    """Build a single static-shape fused ONNX model at `out_path`.

    Returns `(up_frames, out_samples)`.
    """
    loaded_rvc = _load_trimmed_rvc_model(rvc_path, trim_plan, apply_openvino_patch=apply_openvino_patch)
    if loaded_rvc is None:
        raise ValueError(f"Model {rvc_path.name} is not compatible with Boost Mode graph fusion.")
    rvc_model, rvc_probe_source = loaded_rvc

    if apply_fp16_patch:
        rvc_model, n_rvc_fp16 = convert_rvc_to_selective_fp16(rvc_model)
        if n_rvc_fp16 > 0:
            logger.info("Converted %d RVC fused node(s) to selective FP16.", n_rvc_fp16)

    emb_out_frames = _probe_embedder_out_frames(embedder_path, embedder_output_name, convert_size)
    up_frames = emb_out_frames * 2
    enc_frames = trim_plan.enc_frames
    apply_formant = is_f0 and abs(formant_shift) >= 1e-6

    emb_model = onnx.load(str(embedder_path))
    kept_emb_outs = [o for o in emb_model.graph.output if o.name == embedder_output_name]
    if not kept_emb_outs:
        raise ValueError(f"Embedder {embedder_path.name} is missing expected output {embedder_output_name!r}.")
    del emb_model.graph.output[:]
    emb_model.graph.output.extend(kept_emb_outs)
    prune_dead_nodes(emb_model.graph)
    if apply_fp16_patch:
        emb_model, n_emb_fp16 = convert_embedder_to_selective_fp16(emb_model)
        if n_emb_fp16 > 0:
            logger.info("Converted %d embedder fused node(s) to selective FP16.", n_emb_fp16)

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
    if apply_cuda_graph_patch:
        inits.append(helper.make_tensor("rvc_p_len", TensorProto.INT64, [1], [enc_frames]))
    else:
        inputs.append(helper.make_tensor_value_info("p_len", TensorProto.INT64, [1]))
    inits.append(helper.make_tensor("rvc_sid", TensorProto.INT64, [1], [0]))

    for node in emb_model.graph.node:
        for i, val in enumerate(node.input):
            if val == emb_audio_pref:
                node.input[i] = "audio"
    nodes.extend(emb_model.graph.node)

    _append_upsample_2x_nodes(
        nodes,
        inits,
        input_name=emb_out_pref,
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

    outputs: list[onnx.ValueInfoProto] = []
    if is_f0:
        assert pitch_path is not None and pitch_estimator_type in ("rmvpe", "fcpe")
        if pitch_estimator_type == "rmvpe":
            mode, f0_in_samples = compute_rmvpe_window_spec(convert_size, extra_frame_sec)
            f0_out_name_orig, f0_out_frames, th_rank = _probe_pitch_out_frames(
                pitch_path, pitch_estimator_type, f0_in_samples
            )
            rmv_payload: Path | str | bytes = pitch_path
            if apply_openvino_patch:
                rmv_payload = patch_rmvpe_model_for_openvino(pitch_path)
            pitch_model = (
                onnx.load_model_from_string(rmv_payload)
                if isinstance(rmv_payload, bytes)
                else onnx.load(str(rmv_payload))
            )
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
        if pitch_estimator_type == "fcpe":
            rewritten_splits = rewrite_fcpe_splits_to_slices(pitch_model.graph)
            if rewritten_splits > 0:
                logger.info(
                    "Rewrote %d FCPE Split node(s) to Slice for DirectML static-shape compatibility.",
                    rewritten_splits,
                )
        if apply_fp16_patch and pitch_estimator_type == "rmvpe":
            pitch_model, n_rmv_fp16 = _convert_rmvpe_resunet_to_fp16(pitch_model)
            if n_rmv_fp16 > 0:
                logger.info("Converted %d RMVPE ResU-Net fused node(s) to FP16.", n_rmv_fp16)
        if apply_cuda_graph_patch:
            rewritten_stft = rewrite_stft_nodes_to_conv1d(pitch_model.graph)
            if rewritten_stft > 0:
                logger.info(
                    "Rewrote %d %s STFT node(s) to Conv1D DFT for CUDA Graph capture compatibility.",
                    rewritten_stft,
                    pitch_estimator_type.upper(),
                )

        max_opset = max(max_opset, _model_default_opset(pitch_model))
        max_ir = max(max_ir, int(pitch_model.ir_version))

        pitch_in_names = [inp.name for inp in pitch_model.graph.input]
        prefix_graph(pitch_model.graph, "f0_")
        inits.extend(pitch_model.graph.initializer)

        if pitch_estimator_type == "rmvpe":
            rmv_wave_name = "f0_waveform" if "waveform" in pitch_in_names else "f0_" + pitch_in_names[0]
            th_name = "f0_threshold"
            th_shape = [1] if th_rank == 1 else []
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
            inits.extend(
                [
                    helper.make_tensor("__f0_zero_s", TensorProto.FLOAT, [], [0.0]),
                    helper.make_tensor("__f0_inf_s", TensorProto.FLOAT, [], [float("inf")]),
                ]
            )
            nodes.extend(
                [
                    helper.make_node("IsNaN", [fcpe_raw_pref], ["__f0_isnan"], name="__f0_fcpe_isnan"),
                    helper.make_node(
                        "Clip",
                        [fcpe_raw_pref, "__f0_zero_s", "__f0_inf_s"],
                        ["__f0_clipped"],
                        name="__f0_fcpe_clip",
                    ),
                    helper.make_node(
                        "Where",
                        ["__f0_isnan", "__f0_zero_s", "__f0_clipped"],
                        ["__f0_fcpe_sanitized"],
                        name="__f0_fcpe_sanitize",
                    ),
                ]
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

    if not apply_cuda_graph_patch:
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
    onnx.save(model, str(out_path))

    return (up_frames, out_samples)


class BoostFusedRunner:
    """Single-session static-shape Boost runner with host double-buffering or CUDA Graph replay."""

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
        device_index: int = 0,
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
        self._device_index = device_index

        self._audio_buf = np.empty((1, convert_size), dtype=np.float32)
        self._p_len_buf = np.array([enc_frames], dtype=np.int64)
        self._pitch_scale_buf = np.array([1.0], dtype=np.float32)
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

        self._cuda_memcpy_d2h: Callable[[int, int, int], None] | None = None
        self._gpu_audio: ort.OrtValue | None = None
        self._gpu_out: ort.OrtValue | None = None
        self._gpu_pitch_scale: ort.OrtValue | None = None
        self._gpu_pitchf: tuple[ort.OrtValue, ort.OrtValue] | None = None
        self._run_options: tuple[ort.RunOptions, ort.RunOptions] | None = None
        self._last_pitch_shift: int = 0
        self._ov_out: tuple[ort.OrtValue, ort.OrtValue] | None = None
        self._ov_pitchf: tuple[ort.OrtValue, ort.OrtValue] | None = None

        if cuda_graph_enabled:
            from .providers.cuda import get_cudart_memcpy_d2h

            self._cuda_memcpy_d2h = get_cudart_memcpy_d2h()
            self._gpu_audio = ort.OrtValue.ortvalue_from_shape_and_type(
                [1, convert_size], np.float32, "cuda", device_index
            )
            self._gpu_out = ort.OrtValue.ortvalue_from_shape_and_type([out_samples], np.float32, "cuda", device_index)
            ro0 = ort.RunOptions()
            ro0.add_run_config_entry("gpu_graph_id", "0")
            if is_f0:
                assert self._pitchf_bufs is not None
                self._gpu_pitch_scale = ort.OrtValue.ortvalue_from_shape_and_type([1], np.float32, "cuda", device_index)
                self._gpu_pitch_scale.update_inplace(self._pitch_scale_buf)
                pf_gpu0 = ort.OrtValue.ortvalue_from_shape_and_type([1, up_frames], np.float32, "cuda", device_index)
                pf_gpu1 = ort.OrtValue.ortvalue_from_shape_and_type([1, up_frames], np.float32, "cuda", device_index)
                pf_gpu0.update_inplace(self._pitchf_bufs[0])
                pf_gpu1.update_inplace(self._pitchf_bufs[1])
                self._gpu_pitchf = (pf_gpu0, pf_gpu1)
                ro1 = ort.RunOptions()
                ro1.add_run_config_entry("gpu_graph_id", "1")
                self._run_options = (ro0, ro1)
                io0 = session.io_binding()
                io0.bind_ortvalue_input("audio", self._gpu_audio)
                io0.bind_ortvalue_input("prev_pitchf", pf_gpu0)
                io0.bind_ortvalue_input("pitch_scale", self._gpu_pitch_scale)
                io0.bind_ortvalue_output("audio_out", self._gpu_out)
                io0.bind_ortvalue_output("next_pitchf", pf_gpu1)
                io1 = session.io_binding()
                io1.bind_ortvalue_input("audio", self._gpu_audio)
                io1.bind_ortvalue_input("prev_pitchf", pf_gpu1)
                io1.bind_ortvalue_input("pitch_scale", self._gpu_pitch_scale)
                io1.bind_ortvalue_output("audio_out", self._gpu_out)
                io1.bind_ortvalue_output("next_pitchf", pf_gpu0)
                self._io_bindings = (io0, io1)
            else:
                self._run_options = (ro0, ro0)
                io0 = session.io_binding()
                io0.bind_ortvalue_input("audio", self._gpu_audio)
                io0.bind_ortvalue_output("audio_out", self._gpu_out)
                self._io_bindings = (io0, io0)
        else:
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

        self._slot = 0

    def _copy_d2h(self, gpu_ov: ort.OrtValue, dst_buf: np.ndarray) -> None:
        if self._cuda_memcpy_d2h is not None:
            self._cuda_memcpy_d2h(int(dst_buf.ctypes.data), int(gpu_ov.data_ptr()), int(dst_buf.nbytes))
        else:
            np.copyto(dst_buf, gpu_ov.numpy())

    @property
    def pitchf_buffer(self) -> np.ndarray | None:
        if self._pitchf_bufs is None:
            return None
        return self._pitchf_bufs[self._slot]

    def reset_buffers(self) -> None:
        self._slot = 0
        if self._pitchf_bufs is not None:
            self._pitchf_bufs[0].fill(0.0)
            self._pitchf_bufs[1].fill(0.0)
            if self._gpu_pitchf is not None:
                self._gpu_pitchf[0].update_inplace(self._pitchf_bufs[0])
                self._gpu_pitchf[1].update_inplace(self._pitchf_bufs[1])

    def advance_pitch_history_silence(self, hop_frames: int) -> None:
        if self._pitchf_bufs is None or hop_frames <= 0:
            return
        buf_len = self._pitchf_bufs[0].shape[1]
        if hop_frames >= buf_len:
            self._pitchf_bufs[self._slot].fill(0.0)
            if self._gpu_pitchf is not None:
                self._gpu_pitchf[self._slot].update_inplace(self._pitchf_bufs[self._slot])
            return
        src = self._pitchf_bufs[self._slot]
        next_slot = self._slot ^ 1
        dst = self._pitchf_bufs[next_slot]
        keep = buf_len - hop_frames
        np.copyto(dst[0, :keep], src[0, hop_frames:])
        dst[0, keep:].fill(0.0)
        self._slot = next_slot
        if self._gpu_pitchf is not None:
            self._gpu_pitchf[next_slot].update_inplace(dst)

    def run(self, audio_1d: np.ndarray, pitch_shift: int) -> np.ndarray:
        if audio_1d.dtype == np.float32 and audio_1d.flags.c_contiguous and audio_1d.shape[0] == self.convert_size:
            audio_2d = audio_1d.reshape(1, self.convert_size)
        else:
            np.copyto(self._audio_buf[0], audio_1d, casting="unsafe")
            audio_2d = self._audio_buf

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
            self._slot = next_slot
            return out_buf

        io.clear_binding_inputs()
        io.bind_cpu_input("audio", audio_2d)
        io.bind_cpu_input("p_len", self._p_len_buf)
        if self._pitchf_bufs is not None:
            self._pitch_scale_buf[0] = 1.0 if pitch_shift == 0 else float(2.0 ** (pitch_shift / 12.0))
            io.bind_cpu_input("prev_pitchf", self._pitchf_bufs[slot])
            io.bind_cpu_input("pitch_scale", self._pitch_scale_buf)

        self.onnx_session.run_with_iobinding(io)
        io.synchronize_outputs()
        self._slot = slot ^ 1
        return out_buf


class BoostGpuChainRunner:
    """Device-resident `OrtValue` chaining runner with pre-bound GPU `IOBinding` for `tensorrt_rtx`."""

    def __init__(
        self,
        *,
        embedder_session: ort.InferenceSession,
        embedder_output_name: str,
        rvc_session: ort.InferenceSession,
        rvc_providers_list: list[str],
        rvc_provider_options: list[dict[str, Any]],
        cache_path: Path,
        device_index: int,
        convert_size: int,
        emb_out_frames: int,
        emb_channels: int,
        enc_frames: int,
        out_samples: int,
        is_f0: bool,
    ) -> None:
        from .providers.cuda import get_cudart_memcpy_d2h

        self.embedder_session = embedder_session
        self.embedder_output_name = embedder_output_name
        self.onnx_session = rvc_session
        self.candidate_onnx_providers = rvc_providers_list
        self.candidate_onnx_provider_options = rvc_provider_options
        self.cache_path = cache_path
        self.convert_size = convert_size
        self.enc_frames = enc_frames
        self.up_frames = emb_out_frames * 2
        self.out_samples = out_samples
        self.is_f0 = is_f0
        self._rvc_output_name = rvc_session.get_outputs()[0].name
        self._emb_input_name = embedder_session.get_inputs()[0].name
        self._cuda_memcpy_d2h = get_cudart_memcpy_d2h()

        self._audio_buf = np.empty((1, convert_size), dtype=np.float32)
        self._p_len_buf = np.array([enc_frames], dtype=np.int64)
        self._out_bufs = (
            np.empty((out_samples,), dtype=np.float32),
            np.empty((out_samples,), dtype=np.float32),
        )
        self._gpu_audio = ort.OrtValue.ortvalue_from_shape_and_type([1, convert_size], np.float32, "cuda", device_index)
        self._gpu_feats = ort.OrtValue.ortvalue_from_shape_and_type(
            [1, emb_out_frames, emb_channels],
            np.float32,
            "cuda",
            device_index,
        )
        self._gpu_p_len = ort.OrtValue.ortvalue_from_shape_and_type([1], np.int64, "cuda", device_index)
        self._gpu_p_len.update_inplace(self._p_len_buf)
        self._gpu_out = ort.OrtValue.ortvalue_from_shape_and_type([out_samples], np.float32, "cuda", device_index)

        self._io_emb = embedder_session.io_binding()
        self._io_emb.bind_ortvalue_input(self._emb_input_name, self._gpu_audio)
        self._io_emb.bind_ortvalue_output(embedder_output_name, self._gpu_feats)

        self._io_rvc = rvc_session.io_binding()
        self._io_rvc.bind_ortvalue_input("feats_50", self._gpu_feats)
        self._io_rvc.bind_ortvalue_input("p_len", self._gpu_p_len)
        self._pitch_buf: np.ndarray | None = None
        self._pitchf_in_buf: np.ndarray | None = None
        self._gpu_pitch: ort.OrtValue | None = None
        self._gpu_pitchf: ort.OrtValue | None = None
        if is_f0:
            self._pitch_buf = np.empty((1, enc_frames), dtype=np.int64)
            self._pitchf_in_buf = np.empty((1, enc_frames), dtype=np.float32)
            self._gpu_pitch = ort.OrtValue.ortvalue_from_shape_and_type([1, enc_frames], np.int64, "cuda", device_index)
            self._gpu_pitchf = ort.OrtValue.ortvalue_from_shape_and_type(
                [1, enc_frames], np.float32, "cuda", device_index
            )
            self._io_rvc.bind_ortvalue_input("pitch", self._gpu_pitch)
            self._io_rvc.bind_ortvalue_input("pitchf", self._gpu_pitchf)
        self._io_rvc.bind_ortvalue_output(self._rvc_output_name, self._gpu_out)
        self._slot = 0

    def reset_buffers(self) -> None:
        self._slot = 0

    def run_embedder_to_gpu(self, audio_1d: np.ndarray) -> None:
        if audio_1d.dtype == np.float32 and audio_1d.flags.c_contiguous and audio_1d.shape[0] == self.convert_size:
            audio_2d = audio_1d.reshape(1, self.convert_size)
        else:
            np.copyto(self._audio_buf[0], audio_1d, casting="unsafe")
            audio_2d = self._audio_buf
        self._gpu_audio.update_inplace(audio_2d)
        self.embedder_session.run_with_iobinding(self._io_emb)

    def run_rvc(self, pitch_coarse: np.ndarray | None, pitchf: np.ndarray | None) -> np.ndarray:
        if self.is_f0:
            assert (
                pitch_coarse is not None
                and pitchf is not None
                and self._gpu_pitch is not None
                and self._gpu_pitchf is not None
                and self._pitch_buf is not None
                and self._pitchf_in_buf is not None
            )
            if (
                pitch_coarse.dtype == np.int64
                and pitch_coarse.flags.c_contiguous
                and pitch_coarse.shape == (1, self.enc_frames)
            ):
                pc_in = pitch_coarse
            else:
                np.copyto(self._pitch_buf, pitch_coarse, casting="unsafe")
                pc_in = self._pitch_buf
            if pitchf.dtype == np.float32 and pitchf.flags.c_contiguous and pitchf.shape == (1, self.enc_frames):
                pf_in = pitchf
            else:
                np.copyto(self._pitchf_in_buf, pitchf, casting="unsafe")
                pf_in = self._pitchf_in_buf
            self._gpu_pitch.update_inplace(pc_in)
            self._gpu_pitchf.update_inplace(pf_in)

        slot = self._slot
        out_buf = self._out_bufs[slot]
        self.onnx_session.run_with_iobinding(self._io_rvc)
        self._io_rvc.synchronize_outputs()
        if self._cuda_memcpy_d2h is not None:
            self._cuda_memcpy_d2h(int(out_buf.ctypes.data), int(self._gpu_out.data_ptr()), int(out_buf.nbytes))
        else:
            np.copyto(out_buf, self._gpu_out.numpy())
        self._slot = slot ^ 1
        return out_buf


def should_use_boost_gpu_chain(device: DeviceConfig) -> bool:
    """Return True for `tensorrt_rtx` where shared sessions + device-resident `OrtValue` chaining win."""
    return device.provider == "tensorrt_rtx"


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
) -> BoostFusedRunner | None:
    """Attempt to build and load a monolithic fused Boost session; return `None` to fall back cleanly."""
    if device.provider == "openvino" and device.device_type == "NPU":
        logger.info("Skipping monolithic Boost fusion on OpenVINO NPU (RVC vocoder runs on CPU).")
        return None

    rvc_check = onnx.load(str(rvc_path), load_external_data=False)
    if not is_standard_boostable_rvc_graph(rvc_check, is_f0=is_f0):
        logger.info("Skipping Boost fusion for non-standard RVC graph: %s", rvc_path.name)
        return None

    apply_ov = device.provider == "openvino"
    apply_cuda_cg = device.provider == "cuda"
    apply_fp16 = device.provider == "cuda"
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
        "ov_patch": apply_ov,
        "cuda_cg": apply_cuda_cg,
        "fp16": apply_fp16,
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
            apply_fp16_patch=apply_fp16,
        )
        build_meta["up_frames"] = up_frames
        build_meta["out_samples"] = out_samples

    cache_path = resolve_or_build_cached_onnx(key_payload, _build)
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
    if "up_frames" in build_meta:
        up_frames = build_meta["up_frames"]
    elif is_f0:
        pf_in = next(inp for inp in session.get_inputs() if inp.name == "prev_pitchf")
        up_frames = int(pf_in.shape[1])
    else:
        up_frames = trim_plan.enc_frames

    logger.info(
        "Boost fused session ready for %s (providers=%s, enc=%d, flow=%d, dec=%d, up=%d, out=%d)",
        rvc_path.name,
        session.get_providers(),
        trim_plan.enc_frames,
        trim_plan.flow_frames,
        trim_plan.dec_frames,
        up_frames,
        out_samples,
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
        device_index=device.device_index,
    )


def try_build_boost_gpu_chain_runner(
    *,
    device: DeviceConfig,
    embedder_session: ort.InferenceSession,
    embedder_path: Path,
    embedder_output_name: str,
    emb_channels: int,
    rvc_path: Path,
    is_f0: bool,
    convert_size: int,
    sample_rate: int,
    trim_plan: RvcTrimPlan,
    formant_shift: float,
) -> BoostGpuChainRunner | None:
    """Attempt to build a GPU-resident `OrtValue` chaining runner; return `None` to fall back."""
    cuda_eps = {"NvTensorRTRTXExecutionProvider", "CUDAExecutionProvider"}
    if not (cuda_eps & set(embedder_session.get_providers())):
        return None

    rvc_check = onnx.load(str(rvc_path), load_external_data=False)
    if not is_standard_boostable_rvc_graph(rvc_check, is_f0=is_f0):
        logger.info("Skipping Boost GPU chain for non-standard RVC graph: %s", rvc_path.name)
        return None

    emb_out_frames = _probe_embedder_out_frames(embedder_path, embedder_output_name, convert_size)
    apply_fp16 = device.provider == "tensorrt_rtx"
    formant_key = round(float(formant_shift), 4) if (is_f0 and abs(formant_shift) >= 1e-6) else 0.0
    key_payload: dict[str, Any] = {
        "kind": "rvc2x",
        "recipe": BOOST_RECIPE_VERSION,
        "ort_version": ort.__version__,
        "provider": device.provider,
        "rvc": _file_fingerprint(rvc_path),
        "is_f0": is_f0,
        "emb_out_frames": emb_out_frames,
        "emb_channels": emb_channels,
        "enc_frames": trim_plan.enc_frames,
        "flow_frames": trim_plan.flow_frames,
        "dec_frames": trim_plan.dec_frames,
        "formant_shift": formant_key,
        "fp16": apply_fp16,
    }
    build_meta: dict[str, int] = {}

    def _build(tmp_path: Path) -> None:
        build_meta["out_samples"] = _build_boost_rvc_2x_file(
            tmp_path,
            rvc_path=rvc_path,
            is_f0=is_f0,
            emb_out_frames=emb_out_frames,
            emb_channels=emb_channels,
            trim_plan=trim_plan,
            formant_shift=formant_key,
            apply_openvino_patch=False,
            apply_fp16_patch=apply_fp16,
        )

    cache_path = resolve_or_build_cached_onnx(key_payload, _build)
    upsample_rate = sample_rate // 100 if sample_rate > 0 else 400
    rvc_session, providers_list, provider_options = device.create_session(
        cache_path,
        patch_type="rvc_boost_2x",
        target_frames=trim_plan.enc_frames,
        upsample_rate=upsample_rate,
        trim_plan=trim_plan,
    )
    if not (cuda_eps & set(rvc_session.get_providers())):
        logger.warning(
            "Boost RVC session fell back off CUDA/TRT-RTX (%s); disabling GPU chain.", rvc_session.get_providers()
        )
        return None

    out_shape = rvc_session.get_outputs()[0].shape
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
    logger.info(
        "Boost GPU-chain session ready for %s (providers=%s, enc=%d, flow=%d, dec=%d, emb_frames=%d, out=%d)",
        rvc_path.name,
        rvc_session.get_providers(),
        trim_plan.enc_frames,
        trim_plan.flow_frames,
        trim_plan.dec_frames,
        emb_out_frames,
        out_samples,
    )
    return BoostGpuChainRunner(
        embedder_session=embedder_session,
        embedder_output_name=embedder_output_name,
        rvc_session=rvc_session,
        rvc_providers_list=providers_list,
        rvc_provider_options=provider_options,
        cache_path=cache_path,
        device_index=device.device_index,
        convert_size=convert_size,
        emb_out_frames=emb_out_frames,
        emb_channels=emb_channels,
        enc_frames=trim_plan.enc_frames,
        out_samples=out_samples,
        is_f0=is_f0,
    )


__all__ = [
    "BOOST_CACHE_MAX_ENTRIES",
    "BoostFusedRunner",
    "BoostGpuChainRunner",
    "BoostOnnxCacheDir",
    "FormantWarpSpec",
    "compute_formant_warp_spec",
    "compute_rmvpe_window_spec",
    "is_standard_boostable_rvc_graph",
    "prefix_graph",
    "prune_dead_nodes",
    "resolve_or_build_cached_onnx",
    "rewrite_fcpe_splits_to_slices",
    "rewrite_stft_nodes_to_conv1d",
    "should_use_boost_gpu_chain",
    "try_build_boost_fused_runner",
    "try_build_boost_gpu_chain_runner",
]
