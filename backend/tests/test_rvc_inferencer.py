from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer_onnx_f0 import RVCInferencerOnnxF0
from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer_onnx_nof0 import RVCInferencerOnnxNoF0


def _write_fixed_output_rvc_onnx(path: Path, *, is_f0: bool, output_values: np.ndarray) -> Path:
    """Build a real ORT RVC model whose `audio` output has the exact shape and values of `output_values`."""
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "T", 768])
    p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
    sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
    audio_out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, list(output_values.shape))

    const_out = helper.make_tensor(
        "const_out",
        TensorProto.FLOAT,
        list(output_values.shape),
        output_values.astype(np.float32).flatten().tolist(),
    )
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])

    nodes = [
        helper.make_node("ReduceSum", ["feats"], ["f_sum"], keepdims=0),
        helper.make_node("Cast", ["p_len"], ["plen_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["f_sum", "plen_f"], ["s1"]),
        helper.make_node("Add", ["s1", "sid_f"], ["s2"]),
    ]
    if is_f0:
        pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, "T"])
        pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "T"])
        inputs = [feats, p_len, pitch, pitchf, sid]
        nodes.extend(
            [
                helper.make_node("Cast", ["pitch"], ["p_f"], to=TensorProto.FLOAT),
                helper.make_node("ReduceSum", ["p_f"], ["p_sum"], keepdims=0),
                helper.make_node("ReduceSum", ["pitchf"], ["pf_sum"], keepdims=0),
                helper.make_node("Add", ["s2", "p_sum"], ["s3"]),
                helper.make_node("Add", ["s3", "pf_sum"], ["s4"]),
                helper.make_node("Mul", ["s4", "zero"], ["zero_dep"]),
            ]
        )
    else:
        inputs = [feats, p_len, sid]
        nodes.append(helper.make_node("Mul", ["s2", "zero"], ["zero_dep"]))

    nodes.append(helper.make_node("Add", ["const_out", "zero_dep"], ["audio"]))
    graph = helper.make_graph(nodes, "fixed_out_rvc", inputs, [audio_out], initializer=[const_out, zero])
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


@pytest.mark.parametrize(
    ("inferencer_cls", "is_f0"),
    [
        (RVCInferencerOnnxF0, True),
        (RVCInferencerOnnxNoF0, False),
    ],
)
@pytest.mark.parametrize(
    "raw_output",
    [
        np.array([1.5, -1.5, 0.25], dtype=np.float32),
        np.array([[1.5, -1.5, 0.25]], dtype=np.float32),
        np.array([[[1.5, -1.5, 0.25]]], dtype=np.float32),
    ],
    ids=["1d", "2d", "3d"],
)
def test_onnx_inferencers_normalize_audio_output_by_shape(
    tmp_path: Path,
    inferencer_cls: type[RVCInferencerOnnxF0] | type[RVCInferencerOnnxNoF0],
    is_f0: bool,
    raw_output: np.ndarray,
) -> None:
    """Verify ONNX inferencers return clipped 1D float32 audio via real ORT IOBinding."""
    model_path = _write_fixed_output_rvc_onnx(tmp_path / "norm.onnx", is_f0=is_f0, output_values=raw_output)
    inferencer = inferencer_cls().load_model(model_path, device=0, inferencer_type_version="v2.1")

    for _ in range(2):
        result = inferencer.infer(
            feats=np.zeros((1, 4, 768), dtype=np.float32),
            pitch_length=np.array([4], dtype=np.int64),
            pitch=np.zeros((1, 4), dtype=np.int64),
            pitchf=np.zeros((1, 4), dtype=np.float32),
            sid=np.array([0], dtype=np.int64),
        )
        assert result.shape == (3,)
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, np.array([1.0, -1.0, 0.25], dtype=np.float32))


@pytest.mark.parametrize(
    ("inferencer_cls", "is_f0"),
    [
        (RVCInferencerOnnxF0, True),
        (RVCInferencerOnnxNoF0, False),
    ],
)
def test_onnx_inferencers_reject_unexpected_output_shape(
    tmp_path: Path,
    inferencer_cls: type[RVCInferencerOnnxF0] | type[RVCInferencerOnnxNoF0],
    is_f0: bool,
) -> None:
    """Verify multi-batch `(2, 3)` ONNX audio outputs fail cleanly with RuntimeError."""
    model_path = _write_fixed_output_rvc_onnx(
        tmp_path / "bad_shape.onnx",
        is_f0=is_f0,
        output_values=np.zeros((2, 3), dtype=np.float32),
    )
    inferencer = inferencer_cls().load_model(model_path, device=0, inferencer_type_version="v2.1")

    with pytest.raises(RuntimeError, match="Unexpected ONNX audio output shape"):
        inferencer.infer(
            feats=np.zeros((1, 4, 768), dtype=np.float32),
            pitch_length=np.array([4], dtype=np.int64),
            pitch=np.zeros((1, 4), dtype=np.int64),
            pitchf=np.zeros((1, 4), dtype=np.float32),
            sid=np.array([0], dtype=np.int64),
        )
