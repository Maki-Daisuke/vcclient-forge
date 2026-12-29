from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from tests.conftest import MinimalRvcOnnxModels
from tests.test_rvc_progressive_trim import _build_structured_rvc_onnx
from vcclient.device.fp16_patch import (
    convert_astraf0_to_selective_fp16,
    convert_embedder_to_selective_fp16,
    convert_fcpe_to_selective_fp16,
    convert_rvc_to_selective_fp16,
    resolve_or_build_trt_rtx_embedder_payload,
)
from vcclient.device.rvc_boost import _build_boost_fused_file
from vcclient.device.rvc_trim_patch import calculate_rvc_trim_plan


def _build_hubert_like_embedder(path: Path, *, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    fe_w = rng.standard_normal((4, 1, 3), dtype=np.float32) * 0.1
    mm_w = rng.standard_normal((4, 4), dtype=np.float32) * 0.2
    bias = rng.standard_normal((4,), dtype=np.float32) * 0.05
    in_scale = np.ones((4,), dtype=np.float32)
    in_bias = np.zeros((4,), dtype=np.float32)

    nodes = [
        helper.make_node("Unsqueeze", ["audio", "ax1"], ["aud_3d"], name="/hubert/feature_extractor/Unsqueeze"),
        helper.make_node(
            "Conv",
            ["aud_3d", "fe_w"],
            ["fe_conv"],
            name="/hubert/feature_extractor/conv_layers.0/conv/Conv",
            kernel_shape=[3],
            pads=[1, 1],
        ),
        helper.make_node(
            "InstanceNormalization",
            ["fe_conv", "in_scale", "in_bias"],
            ["fe_norm"],
            name="/hubert/feature_extractor/conv_layers.0/layer_norm/InstanceNorm",
        ),
        helper.make_node("Transpose", ["fe_norm"], ["enc_in"], name="/hubert/encoder/Transpose", perm=[0, 2, 1]),
        helper.make_node("MatMul", ["enc_in", "mm_w"], ["enc_mm"], name="/hubert/encoder/layers.0/MatMul"),
        helper.make_node("Add", ["enc_mm", "bias"], ["enc_add"], name="/hubert/encoder/layers.0/Add"),
        helper.make_node("Erf", ["enc_add"], ["unit12"], name="/hubert/encoder/layers.0/Erf"),
    ]
    inits = [
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="ax1"),
        numpy_helper.from_array(fe_w, name="fe_w"),
        numpy_helper.from_array(in_scale, name="in_scale"),
        numpy_helper.from_array(in_bias, name="in_bias"),
        numpy_helper.from_array(mm_w, name="mm_w"),
        numpy_helper.from_array(bias, name="bias"),
    ]
    graph = helper.make_graph(
        nodes,
        "hubert_like",
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples"])],
        [helper.make_tensor_value_info("unit12", TensorProto.FLOAT, [1, "frames", 4])],
        initializer=inits,
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _build_sin_model(path: Path) -> Path:
    graph = helper.make_graph(
        [helper.make_node("Sin", ["audio"], ["out"], name="sin_node")],
        "sin_only",
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples"])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, "samples"])],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _init_dtype_map(model: onnx.ModelProto) -> dict[str, int]:
    return {init.name: int(init.data_type) for init in model.graph.initializer}


def test_convert_embedder_selective_fp16_preserves_feature_extractor_and_io(tmp_path: Path) -> None:
    emb_path = _build_hubert_like_embedder(tmp_path / "hubert.onnx")
    orig = onnx.load(str(emb_path))
    converted, count = convert_embedder_to_selective_fp16(orig)

    assert count > 0
    onnx.checker.check_model(converted)
    assert converted.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert converted.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT

    init_dtypes = _init_dtype_map(converted)
    assert init_dtypes["fe_w"] == TensorProto.FLOAT
    assert init_dtypes["in_scale"] == TensorProto.FLOAT
    assert init_dtypes["in_bias"] == TensorProto.FLOAT
    assert init_dtypes["mm_w__fp16"] == TensorProto.FLOAT16
    assert init_dtypes["bias__fp16"] == TensorProto.FLOAT16

    audio = np.random.default_rng(11).uniform(-0.3, 0.3, (1, 160)).astype(np.float32)
    ref = ort.InferenceSession(str(emb_path), providers=["CPUExecutionProvider"]).run(None, {"audio": audio})[0]
    actual = ort.InferenceSession(converted.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"audio": audio}
    )[0]
    # x86-64 CPUExecutionProvider upcasts FP16 MatMul/Erf to FP32 (~4e-4 diff), whereas
    # ARM64 CPUExecutionProvider (e.g. GB10 / Apple Silicon) executes native float16 (~4.6e-3 diff).
    np.testing.assert_allclose(actual, ref, atol=1e-2, rtol=1e-2)


def test_convert_embedder_skips_non_hubert_model(tmp_path: Path) -> None:
    sin_path = _build_sin_model(tmp_path / "sin.onnx")
    orig = onnx.load(str(sin_path))
    converted, count = convert_embedder_to_selective_fp16(orig)
    assert count == 0
    assert converted is orig


def test_resolve_or_build_trt_rtx_embedder_payload_caches_and_evicts(tmp_path: Path) -> None:
    cache_dir = tmp_path / "trt_cache"
    e1 = _build_hubert_like_embedder(tmp_path / "e1.onnx", seed=1)
    e2 = _build_hubert_like_embedder(tmp_path / "e2.onnx", seed=2)
    e3 = _build_hubert_like_embedder(tmp_path / "e3.onnx", seed=3)
    sin_path = _build_sin_model(tmp_path / "sin.onnx")

    # Non-HuBERT models are returned untouched without creating cache entries.
    assert resolve_or_build_trt_rtx_embedder_payload(sin_path, cache_dir=cache_dir) == sin_path
    assert not cache_dir.exists()

    c1 = resolve_or_build_trt_rtx_embedder_payload(e1, cache_dir=cache_dir, max_entries=2)
    assert isinstance(c1, Path) and c1.is_file() and c1.parent == cache_dir
    c1_hit = resolve_or_build_trt_rtx_embedder_payload(e1, cache_dir=cache_dir, max_entries=2)
    assert c1_hit == c1

    time.sleep(0.02)
    c2 = resolve_or_build_trt_rtx_embedder_payload(e2, cache_dir=cache_dir, max_entries=2)
    assert isinstance(c2, Path) and c2.is_file()
    time.sleep(0.02)
    os.utime(c1, None)  # Keep c1 warm so c2 is evicted first.
    c3 = resolve_or_build_trt_rtx_embedder_payload(e3, cache_dir=cache_dir, max_entries=2)
    assert isinstance(c3, Path) and c3.is_file()

    remaining = sorted(p.name for p in cache_dir.glob("embedder_fp16_*.onnx"))
    assert len(remaining) == 2
    assert c1.exists() and c3.exists() and not c2.exists()


@pytest.mark.parametrize("is_f0", [True, False], ids=["f0", "nof0"])
def test_convert_rvc_selective_fp16_keeps_sensitive_ops_fp32(tmp_path: Path, is_f0: bool) -> None:
    rvc_path = _build_structured_rvc_onnx(
        tmp_path / f"rvc_{'f0' if is_f0 else 'nof0'}.onnx",
        is_f0=is_f0,
        channels=768,
        upsample_rate=400,
    )
    orig = onnx.load(str(rvc_path))
    converted, count = convert_rvc_to_selective_fp16(orig)
    assert count > 0
    onnx.checker.check_model(converted)

    for inp in converted.graph.input:
        if inp.type.tensor_type.elem_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
            assert inp.type.tensor_type.elem_type == TensorProto.FLOAT
    assert converted.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert any(dt == TensorProto.FLOAT16 for dt in _init_dtype_map(converted).values())


@pytest.mark.parametrize("is_f0", [True, False], ids=["f0", "nof0"])
def test_boost_builders_preserve_trimmed_length_with_selective_fp16(
    synthetic_rvc_modules: MinimalRvcOnnxModels,
    tmp_path: Path,
    is_f0: bool,
) -> None:
    rvc_path = _build_structured_rvc_onnx(
        tmp_path / f"boost_rvc_{'f0' if is_f0 else 'nof0'}.onnx",
        is_f0=is_f0,
        channels=768,
        upsample_rate=400,
    )
    trim_plan = calculate_rvc_trim_plan(0.08, 0.40, max_formant_shift=0.0)

    fused_fp32 = tmp_path / "fused_fp32.onnx"
    fused_fp16 = tmp_path / "fused_fp16.onnx"
    up32, out32 = _build_boost_fused_file(
        fused_fp32,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=synthetic_rvc_modules.rmvpe if is_f0 else None,
        pitch_estimator_type="rmvpe" if is_f0 else None,
        rvc_path=rvc_path,
        is_f0=is_f0,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cuda_graph_patch=True,
        apply_fp16_patch=False,
    )
    up16, out16 = _build_boost_fused_file(
        fused_fp16,
        embedder_path=synthetic_rvc_modules.embedder,
        embedder_output_name="unit12",
        emb_channels=768,
        pitch_path=synthetic_rvc_modules.rmvpe if is_f0 else None,
        pitch_estimator_type="rmvpe" if is_f0 else None,
        rvc_path=rvc_path,
        is_f0=is_f0,
        convert_size=8480,
        hop_frames=8,
        extra_frame_sec=0.40,
        trim_plan=trim_plan,
        formant_shift=0.0,
        apply_openvino_patch=False,
        apply_cuda_graph_patch=True,
        apply_fp16_patch=True,
    )
    assert (up16, out16) == (up32, out32)
    mf = onnx.load(str(fused_fp16))
    onnx.checker.check_model(mf)
    assert any(dt == TensorProto.FLOAT16 for dt in _init_dtype_map(mf).values())
    assert mf.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert mf.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT


def test_convert_rvc_selective_fp16_preserves_speaker_conditioning_convs(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    w_flow_cond = rng.standard_normal((4, 4, 1), dtype=np.float32) * 0.1
    w_dec_cond = rng.standard_normal((4, 4, 1), dtype=np.float32) * 0.1
    w_regular = rng.standard_normal((4, 4, 1), dtype=np.float32) * 0.1

    nodes = [
        helper.make_node("Conv", ["g", "w_flow_cond"], ["fc_out"], name="/flow/flows.0/enc/cond_layer/Conv"),
        helper.make_node("Conv", ["g", "w_dec_cond"], ["dc_out"], name="/dec/cond/Conv"),
        helper.make_node("Conv", ["x", "w_regular"], ["reg_out"], name="/dec/resblocks.0/convs1.0/Conv"),
        helper.make_node("Add", ["fc_out", "dc_out"], ["cond_sum"], name="/dec/Add_cond"),
        helper.make_node("Add", ["cond_sum", "reg_out"], ["audio"], name="/dec/Add_out"),
    ]
    graph = helper.make_graph(
        nodes,
        "rvc_cond_fp32_test",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8]),
            helper.make_tensor_value_info("g", TensorProto.FLOAT, [1, 4, 1]),
        ],
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 4, 8])],
        initializer=[
            numpy_helper.from_array(w_flow_cond, name="w_flow_cond"),
            numpy_helper.from_array(w_dec_cond, name="w_dec_cond"),
            numpy_helper.from_array(w_regular, name="w_regular"),
        ],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)

    converted, count = convert_rvc_to_selective_fp16(model)
    assert count > 0
    onnx.checker.check_model(converted)

    init_dtypes = _init_dtype_map(converted)
    assert init_dtypes["w_flow_cond"] == TensorProto.FLOAT
    assert init_dtypes["w_dec_cond"] == TensorProto.FLOAT
    assert "w_flow_cond__fp16" not in init_dtypes
    assert "w_dec_cond__fp16" not in init_dtypes
    assert init_dtypes["w_regular__fp16"] == TensorProto.FLOAT16

    feed = {
        "x": rng.uniform(-0.2, 0.2, (1, 4, 8)).astype(np.float32),
        "g": rng.uniform(-0.2, 0.2, (1, 4, 1)).astype(np.float32),
    }
    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    actual = ort.InferenceSession(converted.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    np.testing.assert_allclose(actual, ref, atol=1e-2, rtol=1e-2)


def test_convert_fcpe_selective_fp16_converts_backbone_only_and_preserves_decode() -> None:
    rng = np.random.default_rng(17)
    w_mel = rng.standard_normal((4, 4, 1), dtype=np.float32) * 0.1
    w_in = rng.standard_normal((4, 4, 3), dtype=np.float32) * 0.1
    w_net = rng.standard_normal((4, 4), dtype=np.float32) * 0.15
    w_out = rng.standard_normal((4, 4), dtype=np.float32) * 0.15
    w_dec = rng.standard_normal((4, 1), dtype=np.float32) * 0.1

    nodes = [
        helper.make_node("Conv", ["x", "w_mel"], ["mel"], name="/model/mel/Conv", kernel_shape=[1]),
        helper.make_node(
            "Conv",
            ["mel", "w_in"],
            ["in_h"],
            name="/model/input_stack/0/Conv",
            kernel_shape=[3],
            pads=[1, 1],
        ),
        helper.make_node("Transpose", ["in_h"], ["in_t"], name="/model/net/Transpose", perm=[0, 2, 1]),
        helper.make_node("MatMul", ["in_t", "w_net"], ["net_h"], name="/model/net/layers.0/MatMul"),
        helper.make_node("MatMul", ["net_h", "w_out"], ["logits"], name="/model/output_proj/MatMul"),
        helper.make_node("MatMul", ["logits", "w_dec"], ["f0_hz"], name="/model/Mul_decode"),
    ]
    graph = helper.make_graph(
        nodes,
        "fcpe_selective_fp16_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 10])],
        [helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, 10, 1])],
        initializer=[
            numpy_helper.from_array(w_mel, name="w_mel"),
            numpy_helper.from_array(w_in, name="w_in"),
            numpy_helper.from_array(w_net, name="w_net"),
            numpy_helper.from_array(w_out, name="w_out"),
            numpy_helper.from_array(w_dec, name="w_dec"),
        ],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)

    converted, count = convert_fcpe_to_selective_fp16(model)
    assert count == 4
    onnx.checker.check_model(converted)

    init_dtypes = _init_dtype_map(converted)
    assert init_dtypes["w_mel"] == TensorProto.FLOAT
    assert init_dtypes["w_dec"] == TensorProto.FLOAT
    assert "w_mel__fp16" not in init_dtypes
    assert "w_dec__fp16" not in init_dtypes
    assert init_dtypes["w_in__fp16"] == TensorProto.FLOAT16
    assert init_dtypes["w_net__fp16"] == TensorProto.FLOAT16
    assert init_dtypes["w_out__fp16"] == TensorProto.FLOAT16

    feed = {"x": rng.uniform(-0.2, 0.2, (1, 4, 10)).astype(np.float32)}
    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    actual = ort.InferenceSession(converted.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    np.testing.assert_allclose(actual, ref, atol=1e-2, rtol=1e-2)


def test_convert_astraf0_selective_fp16_keeps_rmsnorm_fp32() -> None:
    """Keep AstraF0 `/norm/` RMSNorm nodes in FP32 to preserve FP32 eps and avoid OpenVINO GPU miscompilation."""
    from vcclient.device import get_device_catalog

    rng = np.random.default_rng(23)
    w_mel = rng.standard_normal((8, 8, 1), dtype=np.float32) * 0.1
    norm_weight = rng.uniform(0.5, 1.5, (8,)).astype(np.float32)
    w_ffn = rng.standard_normal((8, 8), dtype=np.float32) * 0.15
    w_out = rng.standard_normal((8, 4), dtype=np.float32) * 0.15
    eps = np.array([float(np.finfo(np.float32).eps)], dtype=np.float32)

    nodes = [
        helper.make_node("Conv", ["x", "w_mel"], ["mel"], name="/mel/Conv", kernel_shape=[1]),
        helper.make_node("Transpose", ["mel"], ["h0"], name="/network/stem/Transpose", perm=[0, 2, 1]),
        helper.make_node("Pow", ["h0", "two"], ["n_pow"], name="/network/encoder/encoder.0/norm/Pow"),
        helper.make_node(
            "ReduceMean",
            ["n_pow", "ax_last"],
            ["n_mean"],
            name="/network/encoder/encoder.0/norm/ReduceMean",
            keepdims=1,
        ),
        helper.make_node("Add", ["n_mean", "eps"], ["n_add"], name="/network/encoder/encoder.0/norm/Add"),
        helper.make_node("Sqrt", ["n_add"], ["n_sqrt"], name="/network/encoder/encoder.0/norm/Sqrt"),
        helper.make_node("Div", ["one", "n_sqrt"], ["n_inv"], name="/network/encoder/encoder.0/norm/Div"),
        helper.make_node("Mul", ["h0", "n_inv"], ["n_mul"], name="/network/encoder/encoder.0/norm/Mul"),
        helper.make_node("Mul", ["n_mul", "norm_weight"], ["n_out"], name="/network/encoder/encoder.0/norm/Mul_1"),
        helper.make_node("MatMul", ["n_out", "w_ffn"], ["ffn_out"], name="/network/encoder/encoder.0/ffn/MatMul"),
        helper.make_node("MatMul", ["ffn_out", "w_out"], ["logits"], name="/output/MatMul"),
    ]
    graph = helper.make_graph(
        nodes,
        "astraf0_rmsnorm_fp32_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 12])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 12, 4])],
        initializer=[
            numpy_helper.from_array(w_mel, name="w_mel"),
            numpy_helper.from_array(np.array([2.0], dtype=np.float32), name="two"),
            numpy_helper.from_array(np.array([-1], dtype=np.int64), name="ax_last"),
            numpy_helper.from_array(eps, name="eps"),
            numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="one"),
            numpy_helper.from_array(norm_weight, name="norm_weight"),
            numpy_helper.from_array(w_ffn, name="w_ffn"),
            numpy_helper.from_array(w_out, name="w_out"),
        ],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)])
    onnx.checker.check_model(model)

    converted, count = convert_astraf0_to_selective_fp16(model)
    assert count > 0
    onnx.checker.check_model(converted)

    init_dtypes = _init_dtype_map(converted)
    for fp32_name in ("w_mel", "eps", "one", "norm_weight", "w_out"):
        assert init_dtypes[fp32_name] == TensorProto.FLOAT
        assert f"{fp32_name}__fp16" not in init_dtypes
    assert init_dtypes["w_ffn__fp16"] == TensorProto.FLOAT16

    cast_outputs = {
        n.output[0]: int(next(a.i for a in n.attribute if a.name == "to"))
        for n in converted.graph.node
        if n.op_type == "Cast"
    }
    for n in converted.graph.node:
        if "/norm/" in n.name:
            for inp in n.input:
                assert cast_outputs.get(inp) != TensorProto.FLOAT16, f"{n.name} received FP16 cast input {inp}"

    feed = {"x": rng.uniform(-0.02, 0.02, (1, 8, 12)).astype(np.float32)}
    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    converted_bytes = converted.SerializeToString()
    actual_cpu = ort.InferenceSession(converted_bytes, providers=["CPUExecutionProvider"]).run(None, feed)[0]
    np.testing.assert_allclose(actual_cpu, ref, atol=1e-2, rtol=1e-2)

    ov_gpu = next((d for d in get_device_catalog() if d.provider == "openvino" and d.device_type == "GPU"), None)
    if ov_gpu is not None:
        sess_ov, _, _ = ov_gpu.create_session(converted_bytes)
        actual_ov = sess_ov.run(None, feed)[0]
        np.testing.assert_allclose(actual_ov, ref, atol=2e-2, rtol=2e-2)
