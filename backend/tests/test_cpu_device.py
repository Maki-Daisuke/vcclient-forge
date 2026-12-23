from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from vcclient.device.data_types import DeviceConfig
from vcclient.device.providers import cpu as cpu_mod
from vcclient.device.providers.cpu import (
    MAX_CPU_INTRA_OP_THREADS,
    configure_cpu_session_options,
    get_default_cpu_intra_op_num_threads,
    resolve_cpu_provider,
    resolve_or_build_cpu_embedder_payload,
)


def _make_identity_model_bytes() -> bytes:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
    graph = helper.make_graph([node], "cpu_identity", [x], [y])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9).SerializeToString()


def test_resolve_cpu_provider() -> None:
    assert resolve_cpu_provider() == (["CPUExecutionProvider"], [{}])


@pytest.mark.parametrize(
    ("cpu_count", "expected_threads"),
    [
        (None, 1),
        (1, 1),
        (2, 1),
        (4, 2),
        (8, 4),
        (12, 6),
        (16, 8),
        (20, MAX_CPU_INTRA_OP_THREADS),
        (32, MAX_CPU_INTRA_OP_THREADS),
        (64, MAX_CPU_INTRA_OP_THREADS),
    ],
)
def test_get_default_cpu_intra_op_num_threads(
    monkeypatch: pytest.MonkeyPatch,
    cpu_count: int | None,
    expected_threads: int,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: cpu_count)
    assert get_default_cpu_intra_op_num_threads() == expected_threads


def test_configure_cpu_session_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 20)
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_PARALLEL
    so.intra_op_num_threads = 0

    configure_cpu_session_options(so)

    assert so.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert so.intra_op_num_threads == MAX_CPU_INTRA_OP_THREADS
    assert so.get_session_config_entry("session.intra_op.allow_spinning") == "0"

    so_spin = ort.SessionOptions()
    configure_cpu_session_options(so_spin, allow_spinning=True)
    assert so_spin.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert so_spin.intra_op_num_threads == MAX_CPU_INTRA_OP_THREADS
    assert so_spin.get_session_config_entry("session.intra_op.allow_spinning") == "1"


@pytest.mark.parametrize(
    ("device", "providers_list", "expect_cpu_opts"),
    [
        (
            DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU"),
            None,
            True,
        ),
        (
            DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU"),
            ["CPUExecutionProvider"],
            True,
        ),
        (
            DeviceConfig(
                id=1,
                canonical_id="dml:0",
                provider="directml",
                device_index=0,
                device_type="GPU",
                name="[DirectML] Test GPU",
            ),
            ["CPUExecutionProvider"],
            True,
        ),
        (
            DeviceConfig(
                id=2,
                canonical_id="openvino:gpu:0",
                provider="openvino",
                device_index=0,
                device_type="GPU",
                name="[OpenVINO] Test GPU",
                metadata={"ov_device": "GPU.0"},
            ),
            ["CPUExecutionProvider"],
            True,
        ),
        (
            DeviceConfig(
                id=1,
                canonical_id="cuda:0",
                provider="cuda",
                device_index=0,
                device_type="GPU",
                name="NVIDIA GPU",
            ),
            ["CUDAExecutionProvider"],
            False,
        ),
    ],
    ids=[
        "direct_cpu_default",
        "direct_cpu_explicit",
        "directml_fallback_to_cpu",
        "openvino_fallback_to_cpu",
        "active_cuda",
    ],
)
def test_device_config_configure_session_options_cpu_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceConfig,
    providers_list: list[str] | None,
    expect_cpu_opts: bool,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    so = device._configure_session_options(providers_list=providers_list)

    if expect_cpu_opts:
        assert so.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
        assert so.intra_op_num_threads == MAX_CPU_INTRA_OP_THREADS
        assert so.get_session_config_entry("session.intra_op.allow_spinning") == "0"
        if device.provider == "directml":
            assert so.enable_mem_pattern is True
        if device.provider == "openvino":
            assert so.graph_optimization_level != ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    else:
        assert so.intra_op_num_threads == 0


def test_create_session_cpu_fallback_applies_cpu_session_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])

    captured_so: list[ort.SessionOptions] = []
    real_inference_session = ort.InferenceSession

    def spy_inference_session(*args: Any, **kwargs: Any) -> ort.InferenceSession:
        sess_options = kwargs.get("sess_options")
        if sess_options is not None:
            captured_so.append(sess_options)
        return real_inference_session(*args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", spy_inference_session)

    dev_dml = DeviceConfig(
        id=1,
        canonical_id="dml:0",
        provider="directml",
        device_index=0,
        device_type="GPU",
        name="[DirectML] Test GPU",
    )
    model_bytes = _make_identity_model_bytes()
    onnx.checker.check_model(model_bytes)

    session, providers, opts = dev_dml.create_session(model_bytes)

    assert providers == ["CPUExecutionProvider"]
    assert opts == [{}]
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert session.get_provider_options() == {"CPUExecutionProvider": {}}
    assert len(captured_so) == 1
    assert captured_so[0].execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert captured_so[0].intra_op_num_threads == 6
    assert captured_so[0].get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert captured_so[0].enable_mem_pattern is True


@pytest.mark.parametrize(
    ("device", "providers_list"),
    [
        (
            DeviceConfig(
                id=0,
                canonical_id="tensorrt_rtx:0",
                provider="tensorrt_rtx",
                device_index=0,
                device_type="GPU",
                name="[TensorRT-RTX] Test GPU",
            ),
            ["NvTensorRTRTXExecutionProvider", "CPUExecutionProvider"],
        ),
        (
            DeviceConfig(
                id=0,
                canonical_id="dml:0",
                provider="directml",
                device_index=0,
                device_type="GPU",
                name="[DirectML] Test GPU",
            ),
            ["DmlExecutionProvider", "CPUExecutionProvider"],
        ),
    ],
    ids=["uncatalogued_tensorrt_rtx_id0", "uncatalogued_directml_id0"],
)
def test_uncatalogued_gpu_with_placeholder_id_zero_is_not_cpu(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceConfig,
    providers_list: list[str],
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    assert not device.is_cpu()

    so = device._configure_session_options(providers_list=providers_list)
    assert so.intra_op_num_threads == 0
    if device.provider == "directml":
        assert so.enable_mem_pattern is False
        assert so.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL


def _build_hubert_like_embedder(
    path: Path,
    *,
    seed: int = 0,
    zero_col: bool = False,
    shared_qkv: bool = False,
) -> Path:
    rng = np.random.default_rng(seed)
    fe_w = rng.standard_normal((4, 1, 3), dtype=np.float32) * 0.1
    mm0_w = rng.standard_normal((4, 4), dtype=np.float32) * 0.2
    mm1_w = rng.standard_normal((4, 4), dtype=np.float32) * 0.2
    if zero_col:
        mm0_w[:, 0] = 0.0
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
        helper.make_node("MatMul", ["enc_in", "mm0_w"], ["units9"], name="/hubert/encoder/layers.0/MatMul"),
        helper.make_node("MatMul", ["units9", "mm1_w"], ["unit12"], name="/hubert/encoder/layers.1/MatMul"),
    ]
    inits = [
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="ax1"),
        numpy_helper.from_array(fe_w, name="fe_w"),
        numpy_helper.from_array(in_scale, name="in_scale"),
        numpy_helper.from_array(in_bias, name="in_bias"),
        numpy_helper.from_array(mm0_w, name="mm0_w"),
        numpy_helper.from_array(mm1_w, name="mm1_w"),
    ]
    if shared_qkv:
        qkv_w = rng.standard_normal((4, 4), dtype=np.float32) * 0.2
        nodes.append(
            helper.make_node("MatMul", ["enc_in", "qkv_w"], ["qkv_out"], name="/hubert/encoder/layers.0/MatMul_qkv")
        )
        inits.append(numpy_helper.from_array(qkv_w, name="qkv_w"))
        outputs = [
            helper.make_tensor_value_info("units9", TensorProto.FLOAT, [1, "frames", 4]),
            helper.make_tensor_value_info("unit12", TensorProto.FLOAT, [1, "frames", 4]),
            helper.make_tensor_value_info("qkv_out", TensorProto.FLOAT, [1, "frames", 4]),
        ]
    else:
        outputs = [
            helper.make_tensor_value_info("units9", TensorProto.FLOAT, [1, "frames", 4]),
            helper.make_tensor_value_info("unit12", TensorProto.FLOAT, [1, "frames", 4]),
        ]
    graph = helper.make_graph(
        nodes,
        "hubert_like_cpu_q8",
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples"])],
        outputs,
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


def test_resolve_or_build_cpu_embedder_payload_skips_non_hubert(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cpu_cache"
    sin_path = _build_sin_model(tmp_path / "sin.onnx")
    assert resolve_or_build_cpu_embedder_payload(sin_path, cache_dir=cache_dir) == sin_path
    assert not cache_dir.exists()
    raw = sin_path.read_bytes()
    assert resolve_or_build_cpu_embedder_payload(raw, cache_dir=cache_dir) == raw


def test_resolve_or_build_cpu_embedder_payload_quantizes_caches_and_evicts(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cpu_cache"
    e1 = _build_hubert_like_embedder(tmp_path / "e1.onnx", seed=1)
    e2 = _build_hubert_like_embedder(tmp_path / "e2.onnx", seed=2)
    e3 = _build_hubert_like_embedder(tmp_path / "e3.onnx", seed=3)

    c1 = resolve_or_build_cpu_embedder_payload(e1, cache_dir=cache_dir, max_entries=2)
    assert "torch" not in sys.modules
    assert "onnxruntime.quantization" not in sys.modules
    assert isinstance(c1, Path) and c1.is_file() and c1.parent == cache_dir
    assert resolve_or_build_cpu_embedder_payload(e1, cache_dir=cache_dir, max_entries=2) == c1

    q_model = onnx.load(str(c1))
    onnx.checker.check_model(q_model)
    op_types = {n.op_type for n in q_model.graph.node}
    assert "DynamicQuantizeLinear" in op_types
    assert "MatMulInteger" in op_types
    assert q_model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert all(o.type.tensor_type.elem_type == TensorProto.FLOAT for o in q_model.graph.output)
    init_map = {init.name: init for init in q_model.graph.initializer}
    assert init_map["fe_w"].data_type == TensorProto.FLOAT
    zp_inits = [init for name, init in init_map.items() if "zero_point" in name and init.data_type == TensorProto.UINT8]
    assert zp_inits and all(list(init.dims) == [4] for init in zp_inits)

    audio = np.random.default_rng(19).uniform(-0.3, 0.3, (1, 160)).astype(np.float32)
    ref_out = ort.InferenceSession(str(e1), providers=["CPUExecutionProvider"]).run(["unit12"], {"audio": audio})[0]
    q_out = ort.InferenceSession(str(c1), providers=["CPUExecutionProvider"]).run(["unit12"], {"audio": audio})[0]
    np.testing.assert_allclose(q_out, ref_out, atol=5e-2, rtol=5e-2)

    q_bytes = resolve_or_build_cpu_embedder_payload(e1.read_bytes(), cache_dir=cache_dir, max_entries=2)
    assert isinstance(q_bytes, bytes)
    qb_out = ort.InferenceSession(q_bytes, providers=["CPUExecutionProvider"]).run(["unit12"], {"audio": audio})[0]
    np.testing.assert_allclose(qb_out, ref_out, atol=5e-2, rtol=5e-2)

    time.sleep(0.02)
    c2 = resolve_or_build_cpu_embedder_payload(e2, cache_dir=cache_dir, max_entries=2)
    assert isinstance(c2, Path) and c2.is_file()
    time.sleep(0.02)
    os.utime(c1, None)
    c3 = resolve_or_build_cpu_embedder_payload(e3, cache_dir=cache_dir, max_entries=2)
    assert isinstance(c3, Path) and c3.is_file()

    remaining = sorted(p.name for p in cache_dir.glob("embedder_quint8_*.onnx"))
    assert len(remaining) == 2
    assert c1.exists() and c3.exists() and not c2.exists()


@pytest.mark.parametrize(
    "device",
    [
        DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU"),
        DeviceConfig(
            id=1,
            canonical_id="dml:0",
            provider="directml",
            device_index=0,
            device_type="GPU",
            name="[DirectML] Test GPU",
        ),
    ],
    ids=["direct_cpu", "directml_fallback_to_cpu"],
)
def test_create_session_cpu_embedder_uses_quint8_cache_and_skips_rvc(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device: DeviceConfig,
) -> None:
    cache_dir = tmp_path / "cpu_sess_cache"
    monkeypatch.setattr(cpu_mod, "CpuOnnxCacheDir", cache_dir)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])

    emb_path = _build_hubert_like_embedder(tmp_path / "emb.onnx", seed=7)
    sess, providers, _ = device.create_session(emb_path, patch_type="embedder")
    assert providers == ["CPUExecutionProvider"]
    assert sess.get_providers() == ["CPUExecutionProvider"]
    cached_files = list(cache_dir.glob("embedder_quint8_*.onnx"))
    assert len(cached_files) == 1

    # Non-embedder patch types (e.g., "rvc") must not trigger embedder quantization.
    other_cache = tmp_path / "other_cache"
    monkeypatch.setattr(cpu_mod, "CpuOnnxCacheDir", other_cache)
    device.create_session(emb_path, patch_type="rvc")
    assert not other_cache.exists()


def test_resolve_or_build_cpu_embedder_payload_handles_shared_activation_and_zero_column(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cpu_edge_cache"
    emb_path = _build_hubert_like_embedder(tmp_path / "emb_edge.onnx", seed=11, zero_col=True, shared_qkv=True)

    q_path = resolve_or_build_cpu_embedder_payload(emb_path, cache_dir=cache_dir)
    assert "torch" not in sys.modules
    assert "onnxruntime.quantization" not in sys.modules
    assert isinstance(q_path, Path) and q_path.is_file()

    q_model = onnx.load(str(q_path))
    onnx.checker.check_model(q_model)

    dql_for_enc_in = [n for n in q_model.graph.node if n.op_type == "DynamicQuantizeLinear" and n.input[0] == "enc_in"]
    assert len(dql_for_enc_in) == 1

    init_map = {init.name: numpy_helper.to_array(init) for init in q_model.graph.initializer}
    mm0_scale = init_map["mm0_w_scale"]
    mm0_zp = init_map["mm0_w_zero_point"]
    assert np.isfinite(mm0_scale).all()
    assert mm0_scale[0] == np.float32(1.0)
    assert mm0_zp[0] == np.uint8(0)

    audio = np.random.default_rng(23).uniform(-0.3, 0.3, (1, 160)).astype(np.float32)
    ref_outs = ort.InferenceSession(str(emb_path), providers=["CPUExecutionProvider"]).run(
        ["units9", "unit12", "qkv_out"], {"audio": audio}
    )
    q_outs = ort.InferenceSession(str(q_path), providers=["CPUExecutionProvider"]).run(
        ["units9", "unit12", "qkv_out"], {"audio": audio}
    )
    for ref_out, q_out in zip(ref_outs, q_outs, strict=True):
        np.testing.assert_allclose(q_out, ref_out, atol=5e-2, rtol=5e-2)
