from __future__ import annotations

import os
from typing import Any

import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from vcclient.device.data_types import DeviceConfig
from vcclient.device.providers.cpu import (
    MAX_CPU_INTRA_OP_THREADS,
    configure_cpu_session_options,
    get_default_cpu_intra_op_num_threads,
    resolve_cpu_provider,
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
