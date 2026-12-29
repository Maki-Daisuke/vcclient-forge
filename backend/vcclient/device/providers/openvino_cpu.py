"""OpenVINO CPU graphs shared by Standard and Boost. Never calibrate on user audio."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from vcclient.logger import logger

from ..data_types import DeviceConfig
from ..rvc_boost import (
    optimize_static_onnx_basic,
    prune_dead_nodes,
    resolve_or_build_cached_onnx,
    rewrite_1d_conv_transpose_to_2d,
    rewrite_stft_nodes_to_conv1d,
)
from .openvino import OpenVinoCacheDir, _build_openvino_load_config, find_openvino_ep_device
from .openvino_bounds import BOUNDS

_RECIPE = 3


@functools.cache
def supports_int8_qdq() -> bool:
    """Probe whether OpenVINO CPU's u8xs8 QDQ MatMul avoids 16-bit VPMADDUBSW saturation."""
    cpu_dev = find_openvino_ep_device(preferred_ov_device="CPU")
    if cpu_dev is None or not hasattr(ort.SessionOptions, "add_provider_for_devices"):
        return False
    try:
        x = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2])
        y = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 1])
        inits = [
            onnx.numpy_helper.from_array(np.array(1.0, np.float32), "s"),
            onnx.numpy_helper.from_array(np.array(0, np.uint8), "zu"),
            onnx.numpy_helper.from_array(np.array([[127], [127]], np.int8), "wq"),
            onnx.numpy_helper.from_array(np.array([1.0], np.float32), "ws"),
            onnx.numpy_helper.from_array(np.array([0], np.int8), "zs"),
        ]
        nodes = [
            onnx.helper.make_node("QuantizeLinear", ["x", "s", "zu"], ["xq"]),
            onnx.helper.make_node("DequantizeLinear", ["xq", "s", "zu"], ["xd"]),
            onnx.helper.make_node("DequantizeLinear", ["wq", "ws", "zs"], ["wd"], axis=1),
            onnx.helper.make_node("MatMul", ["xd", "wd"], ["y"]),
        ]
        model = onnx.helper.make_model(
            onnx.helper.make_graph(nodes, "qdq_probe", [x], [y], inits),
            opset_imports=[onnx.helper.make_opsetid("", 17)],
            ir_version=9,
        )
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.intra_op_num_threads = 1
        so.log_severity_level = 3
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        so.add_provider_for_devices(
            [cpu_dev],
            {"load_config": _build_openvino_load_config("CPU", cache_dir=None)},
        )
        sess = ort.InferenceSession(model.SerializeToString(), sess_options=so)
        val = float(np.asarray(sess.run(None, {"x": np.array([[255.0, 255.0]], np.float32)})[0]).flat[0])
        supported = abs(val - 64770.0) < 1.0
        logger.info("OpenVINO CPU exact INT8 QDQ probe: value=%.1f -> supported=%s", val, supported)
        return supported
    except Exception as exc:
        logger.debug("OpenVINO CPU INT8 QDQ probe failed, disabling QDQ: %s", exc)
        return False


_TARGETS = {
    "embedder": ("MatMul", "/hubert/encoder/layers."),
    "rmvpe": ("Conv", "/rmvpe/model/unet/decoder/"),
    "fcpe": ("Conv", "/model/net/encoder_layers."),
}


def _quantize(model: onnx.ModelProto, stage: str, digest: str) -> onnx.ModelProto:
    """Build QDQ without importing ORT's calibration tools (which also load torch)."""
    graph = model.graph
    op, prefix = _TARGETS[stage]
    weights = {t.name: t for t in graph.initializer}
    nodes = [n for n in graph.node if n.op_type == op and n.name.startswith(prefix) and n.input[1] in weights]
    ranges: dict[str, tuple[float, float]] = {}
    for node, (lo, hi, out_lo, out_hi) in zip(nodes, BOUNDS[digest], strict=True):
        ranges[node.input[0]] = (lo, hi)
        ranges[node.output[0]] = (out_lo, out_hi)

    rewritten: list[onnx.NodeProto] = []
    scales: dict[str, np.float32] = {}
    replaced: set[str] = set()

    def constant(name: str, value: np.ndarray) -> str:
        graph.initializer.append(onnx.numpy_helper.from_array(value, name))
        return name

    def activation(name: str, source: str, dest: str) -> None:
        lo, hi = ranges[name]
        lo = min(0.0, lo)
        step = float(np.float32(max(hi, 0.0) - lo)) / 255 or 1.0
        scales[name] = np.float32(step)
        params = [
            constant(name + "_scale", np.array(step, np.float32)),
            constant(name + "_zero_point", np.array(round(-lo / step), np.uint8)),
        ]
        q = name + "_quantized"
        rewritten.append(onnx.helper.make_node("QuantizeLinear", [source, *params], [q], name=q))
        rewritten.append(onnx.helper.make_node("DequantizeLinear", [q, *params], [dest], name=name + "_dq"))

    def dequantize(name: str, data: np.ndarray, scale: np.ndarray, axis: int) -> None:
        replaced.add(name)
        inputs = [
            constant(name + "_quantized", data),
            constant(name + "_scale", scale),
            constant(name + "_zero_point", np.zeros(scale.shape, dtype=data.dtype)),
        ]
        rewritten.append(onnx.helper.make_node("DequantizeLinear", inputs, [name], name=name + "_dq", axis=axis))

    # Share one activation pair across Q/K/V and adjacent quantized convolutions.
    graph_inputs = {inp.name for inp in graph.input}
    for inp in graph.input:
        if inp.name in ranges:
            activation(inp.name, inp.name, inp.name + "_dq")
    for node in graph.node:
        if node.op_type == op and node.name.startswith(prefix) and node.input[1] in weights:
            name = node.input[1]
            w = onnx.numpy_helper.to_array(weights[name])
            axis = 1 if op == "MatMul" else 0
            axes = tuple(i for i in range(w.ndim) if i != axis)
            scale = np.max(np.abs(w), axis=axes, keepdims=True) / np.float32(127)
            scale[scale == 0] = 1
            dequantize(name, np.rint(w / scale).clip(-127, 127).astype(np.int8), scale.ravel(), axis)
            if len(node.input) > 2:
                bias = node.input[2]
                bias_scale = scales[node.input[0]] * scale.ravel()
                b = onnx.numpy_helper.to_array(weights[bias]).astype(np.float64)
                dequantize(bias, np.rint(b / bias_scale).clip(-2147483648, 2147483647).astype(np.int32), bias_scale, 0)
        for i, name in enumerate(node.input):
            if name in scales and name in graph_inputs:
                node.input[i] = name + "_dq"
        rewritten.append(node)
        for i, name in enumerate(node.output):
            if name in ranges:
                node.output[i] = name + "_fp32"
                activation(name, node.output[i], name)
    del graph.node[:]
    graph.node.extend(rewritten)
    remaining = [t for t in graph.initializer if t.name not in replaced]
    del graph.initializer[:]
    graph.initializer.extend(remaining)
    logger.info("OpenVINO CPU QDQ: %s (%d %s nodes)", stage, len(nodes))
    return model


def prepare_module(path: Path, stage: str, *, output: str | None = None, samples: int | None = None) -> Path:
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    use_qdq = digest in BOUNDS and supports_int8_qdq()
    key = dict(
        kind=stage,
        recipe=_RECIPE,
        ort=ort.__version__,
        sha256=digest,
        output=output,
        samples=samples,
        bounds=BOUNDS[digest] if use_qdq else None,
    )

    def build(dest: Path) -> None:
        model = onnx.load(path)
        if stage == "astraf0":
            rewrite_1d_conv_transpose_to_2d(model.graph)
            rewrite_stft_nodes_to_conv1d(model.graph)
            if samples is not None and model.graph.input:
                in_name = model.graph.input[0].name
                model = optimize_static_onnx_basic(
                    model,
                    [onnx.helper.make_tensor_value_info(in_name, onnx.TensorProto.FLOAT, [1, samples])],
                )
        elif samples is not None:
            model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = samples
        if use_qdq:
            model = _quantize(model, stage, digest)
        elif digest in BOUNDS:
            logger.info(
                "Skipping OpenVINO CPU QDQ for %s (exact INT8 accumulation unavailable), keeping FP32", path.name
            )
        else:
            logger.info("No OpenVINO CPU calibration for %s, keeping FP32", path.name)
        if output:
            kept = next(o for o in model.graph.output if o.name == output)
            del model.graph.output[:]
            model.graph.output.append(kept)
            prune_dead_nodes(model.graph)
        onnx.save(model, dest)

    try:
        # Keep two input sizes per pitch estimator without evicting the shared embedder.
        return resolve_or_build_cached_onnx(key, build, cache_dir=OpenVinoCacheDir / stage)
    except Exception as exc:
        logger.warning("OpenVINO CPU %s preparation failed, using original FP32: %s", stage, exc)
        return path


def prepare_model(
    device: DeviceConfig, payload: str | Path | bytes, stage: str | None, frames: int | None
) -> str | Path | bytes:
    if stage == "rvc":
        model = onnx.load_model_from_string(payload) if isinstance(payload, bytes) else onnx.load(payload)
        if frames:
            for inp in model.graph.input:
                if inp.name in ("feats", "pitch", "pitchf"):
                    inp.type.tensor_type.shape.dim[1].dim_value = frames
        rewrite_1d_conv_transpose_to_2d(model.graph)
        return model.SerializeToString()
    if stage in ("embedder", "rmvpe", "fcpe", "astraf0") and not isinstance(payload, bytes):
        if stage == "embedder":
            return prepare_module(Path(payload), stage, output=device.metadata.get("embedder_output"))
        return prepare_module(Path(payload), stage, samples=device.metadata.get("pitch_samples"))
    return payload
