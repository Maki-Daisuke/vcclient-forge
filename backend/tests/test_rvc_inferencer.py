from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from vcclient.voice_changer.voice_change_manager.inferencer.rvc_inferencer import (
    FLOAT32_DTYPE,
    INT64_DTYPE,
    ensure_c_contiguous,
)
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


def _write_input_sensitive_rvc_onnx(path: Path, *, is_f0: bool, channels: int = 16) -> Path:
    """Build an RVC ONNX graph whose output depends non-trivially on every input tensor."""
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "T", channels])
    p_len = helper.make_tensor_value_info("p_len", TensorProto.INT64, [1])
    sid = helper.make_tensor_value_info("sid", TensorProto.INT64, [1])
    audio_out = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "T"])

    axes_init = helper.make_tensor("reduce_axes", TensorProto.INT64, [1], [2])
    meta_scale = helper.make_tensor("meta_scale", TensorProto.FLOAT, [1], [0.01])

    nodes = [
        helper.make_node("ReduceMean", ["feats", "reduce_axes"], ["feat_mean"], keepdims=1),
        helper.make_node("Cast", ["p_len"], ["p_len_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["sid"], ["sid_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["p_len_f", "sid_f"], ["meta_sum"]),
        helper.make_node("Mul", ["meta_sum", "meta_scale"], ["meta_scaled"]),
    ]
    if is_f0:
        pitch = helper.make_tensor_value_info("pitch", TensorProto.INT64, [1, "T"])
        pitchf = helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "T"])
        pitch_scale = helper.make_tensor("pitch_scale", TensorProto.FLOAT, [1], [0.001])
        unsq_axes = helper.make_tensor("unsq_axes", TensorProto.INT64, [1], [2])
        initializers = [axes_init, meta_scale, pitch_scale, unsq_axes]
        inputs = [feats, p_len, pitch, pitchf, sid]
        nodes.extend(
            [
                helper.make_node("Cast", ["pitch"], ["pitch_f"], to=TensorProto.FLOAT),
                helper.make_node("Add", ["pitch_f", "pitchf"], ["pitch_combined"]),
                helper.make_node("Mul", ["pitch_combined", "pitch_scale"], ["pitch_scaled"]),
                helper.make_node("Unsqueeze", ["pitch_scaled", "unsq_axes"], ["pitch_3d"]),
                helper.make_node("Add", ["feat_mean", "pitch_3d"], ["with_pitch"]),
                helper.make_node("Add", ["with_pitch", "meta_scaled"], ["combined"]),
                helper.make_node("Transpose", ["combined"], ["audio"], perm=[0, 2, 1]),
            ]
        )
    else:
        initializers = [axes_init, meta_scale]
        inputs = [feats, p_len, sid]
        nodes.extend(
            [
                helper.make_node("Add", ["feat_mean", "meta_scaled"], ["combined"]),
                helper.make_node("Transpose", ["combined"], ["audio"], perm=[0, 2, 1]),
            ]
        )

    graph = helper.make_graph(nodes, "sensitive_rvc", inputs, [audio_out], initializer=initializers)
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, path)
    return path


@pytest.mark.parametrize(
    ("src_factory", "target_dtype", "expect_same_object"),
    [
        (lambda: np.array([1, 2, 3], dtype=np.int64), INT64_DTYPE, True),
        (lambda: np.array([0.25, -0.5], dtype=np.float32), FLOAT32_DTYPE, True),
        (lambda: np.array([1, 2, 3], dtype=np.int32), INT64_DTYPE, False),
        (lambda: np.array([0.25, -0.5], dtype=np.float64), FLOAT32_DTYPE, False),
        (lambda: np.arange(8, dtype=np.int64)[::2], INT64_DTYPE, False),
        (lambda: np.linspace(-1.0, 1.0, 10, dtype=np.float32).reshape(2, 5)[:, ::2], FLOAT32_DTYPE, False),
    ],
    ids=[
        "contiguous_int64_identity",
        "contiguous_float32_identity",
        "int32_to_int64_cast",
        "float64_to_float32_cast",
        "strided_int64_slice",
        "strided_float32_2d_slice",
    ],
)
def test_ensure_c_contiguous_identity_and_conversion(
    src_factory,
    target_dtype: np.dtype,
    expect_same_object: bool,
) -> None:
    src = src_factory()
    result = ensure_c_contiguous(src, target_dtype)
    assert result.dtype == target_dtype
    assert result.flags.c_contiguous
    if expect_same_object:
        assert result is src
    else:
        assert result is not src
    np.testing.assert_allclose(result, src.astype(target_dtype))


@pytest.mark.parametrize(
    ("inferencer_cls", "is_f0"),
    [
        (RVCInferencerOnnxF0, True),
        (RVCInferencerOnnxNoF0, False),
    ],
    ids=["f0", "nof0"],
)
def test_onnx_inferencers_handle_non_contiguous_and_mismatched_dtype_inputs_after_warm_mru(
    tmp_path: Path,
    inferencer_cls: type[RVCInferencerOnnxF0] | type[RVCInferencerOnnxNoF0],
    is_f0: bool,
) -> None:
    channels = 16
    frames = 8
    model_path = _write_input_sensitive_rvc_onnx(
        tmp_path / f"sensitive_{'f0' if is_f0 else 'nof0'}.onnx",
        is_f0=is_f0,
        channels=channels,
    )
    inferencer = inferencer_cls().load_model(model_path, device=0, inferencer_type_version="v2")

    rng = np.random.default_rng(2026)
    wide_feats = rng.uniform(-0.3, 0.3, (1, frames * 2, channels * 2)).astype(np.float32)
    wide_pitch = np.arange(10, 10 + frames * 2, dtype=np.int64).reshape(1, frames * 2)
    wide_pitchf = np.linspace(120.0, 260.0, frames * 2, dtype=np.float32).reshape(1, frames * 2)
    wide_plen = np.array([frames, 999], dtype=np.int64)
    wide_sid = np.array([2, 999], dtype=np.int64)

    base_feats = np.ascontiguousarray(wide_feats[:, ::2, ::2], dtype=np.float32)
    base_plen = np.ascontiguousarray(wide_plen[::2], dtype=np.int64)
    base_pitch = np.ascontiguousarray(wide_pitch[:, ::2], dtype=np.int64)
    base_pitchf = np.ascontiguousarray(wide_pitchf[:, ::2], dtype=np.float32)
    base_sid = np.ascontiguousarray(wide_sid[::2], dtype=np.int64)

    # Cold run + warm MRU run with C-contiguous target-dtype arrays
    _ = inferencer.infer(base_feats, base_plen, base_pitch, base_pitchf, base_sid).copy()
    expected = inferencer.infer(base_feats, base_plen, base_pitch, base_pitchf, base_sid).copy()

    cases = [
        (
            "non_contiguous_slices",
            wide_feats[:, ::2, ::2],
            wide_plen[::2],
            wide_pitch[:, ::2],
            wide_pitchf[:, ::2],
            wide_sid[::2],
        ),
        (
            "mismatched_dtypes",
            base_feats.astype(np.float64),
            base_plen.astype(np.int32),
            base_pitch.astype(np.int32),
            base_pitchf.astype(np.float64),
            base_sid.astype(np.int32),
        ),
        (
            "non_contiguous_and_mismatched_dtypes",
            wide_feats.astype(np.float64)[:, ::2, ::2],
            wide_plen.astype(np.int32)[::2],
            wide_pitch.astype(np.int32)[:, ::2],
            wide_pitchf.astype(np.float64)[:, ::2],
            wide_sid.astype(np.int32)[::2],
        ),
    ]

    for case_name, f_in, pl_in, p_in, pf_in, sid_in in cases:
        actual = inferencer.infer(f_in, pl_in, p_in, pf_in, sid_in).copy()
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5, err_msg=case_name)
