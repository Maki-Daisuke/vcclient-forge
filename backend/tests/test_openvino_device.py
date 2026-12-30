import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from tests.conftest import SyntheticAstraF0ExportSuite
from vcclient.device import (
    DeviceConfig,
    find_openvino_ep_device,
    reload_device_catalog,
)
from vcclient.device import device_manager as dm_module
from vcclient.device.openvino_patch import (
    patch_astraf0_model_for_openvino,
    patch_rmvpe_model_for_openvino,
    patch_rvc_model_for_openvino,
)
from vcclient.device.providers.openvino import OpenVinoCacheDir


def test_patch_rvc_model_for_openvino_detects_and_patches():
    # Build a minimal synthetic ONNX model with a 3D linear Resize (simulating SineGen)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 10])
    scales = helper.make_tensor("scales", TensorProto.FLOAT, [3], [1.0, 1.0, 2.0])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 20])

    resize_node = helper.make_node(
        "Resize",
        inputs=["x", "", "scales"],
        outputs=["y"],
        mode="linear",
        coordinate_transformation_mode="align_corners",
    )

    graph = helper.make_graph([resize_node], "test_graph", [x], [y], [scales])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    model_bytes = model.SerializeToString()

    patched_bytes = patch_rvc_model_for_openvino(model_bytes)
    assert patched_bytes != model_bytes

    patched_model = onnx.load_model_from_string(patched_bytes)
    op_types = [node.op_type for node in patched_model.graph.node]
    assert "Unsqueeze" in op_types
    assert "Resize" in op_types
    assert "Squeeze" in op_types

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sample_input = np.linspace(-1.0, 1.0, 10, dtype=np.float32).reshape(1, 1, 10)
    out_orig = ort.InferenceSession(model_bytes, so, providers=["CPUExecutionProvider"]).run(None, {"x": sample_input})[
        0
    ]
    out_patched = ort.InferenceSession(patched_bytes, so, providers=["CPUExecutionProvider"]).run(
        None, {"x": sample_input}
    )[0]
    assert np.allclose(out_orig, out_patched, atol=1e-5)


def test_patch_rmvpe_model_for_openvino_supplies_min_bound():
    # Build a minimal synthetic ONNX model with a Clip node having empty min
    x = helper.make_tensor_value_info("x", TensorProto.INT64, [1, 5])
    max_val = helper.make_tensor("max_val", TensorProto.INT64, [], [360])
    y = helper.make_tensor_value_info("y", TensorProto.INT64, [1, 5])

    clip_node = helper.make_node(
        "Clip",
        inputs=["x", "", "max_val"],
        outputs=["y"],
        name="/rmvpe/Clip_1",
    )

    graph = helper.make_graph([clip_node], "test_graph", [x], [y], [max_val])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    model_bytes = model.SerializeToString()

    patched_bytes = patch_rmvpe_model_for_openvino(model_bytes)
    assert patched_bytes != model_bytes

    patched_model = onnx.load_model_from_string(patched_bytes)
    patched_clip = next(node for node in patched_model.graph.node if node.op_type == "Clip")
    assert patched_clip.input[1] != ""
    assert patched_clip.input[1] == "/rmvpe/Clip_1_min_zero"

    init_names = [init.name for init in patched_model.graph.initializer]
    assert "/rmvpe/Clip_1_min_zero" in init_names

    prepare = dm_module.providers.openvino.prepare_openvino_model
    gpu = DeviceConfig(id=1, canonical_id="openvino:gpu:0", provider="openvino", device_type="GPU")
    npu = DeviceConfig(id=2, canonical_id="openvino:npu:0", provider="openvino", device_type="NPU")
    assert prepare(gpu, model_bytes, "rmvpe")[1] == model_bytes
    assert prepare(npu, model_bytes, "rmvpe")[1] == patched_bytes


def test_openvino_gpu_gru_probe_and_rmvpe_cpu_fallback(monkeypatch: pytest.MonkeyPatch):
    import json
    from types import SimpleNamespace

    from vcclient.device.providers import openvino

    gpu_ep = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider",
        device=SimpleNamespace(type="GPU"),
        ep_metadata={"ov_device": "GPU"},
    )
    gpu_dev = DeviceConfig(
        id=1,
        canonical_id="openvino:gpu:0",
        provider="openvino",
        device_type="GPU",
        metadata={"ov_device": "GPU"},
    )
    captured: dict[str, Any] = {}

    class FakeSessionOptions:
        def __init__(self):
            self.graph_optimization_level = None
            self.log_severity_level = 0
            self.entries: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str):
            self.entries[key] = value

        def add_provider_for_devices(self, devs, opts):
            captured["devs"] = devs
            captured["opts"] = opts

    def make_session(exc: Exception | None = None):
        class FakeSession:
            def __init__(self, payload, sess_options):
                if exc is not None:
                    raise exc
                captured["options"] = sess_options

        return FakeSession

    try:
        monkeypatch.setattr(ort, "SessionOptions", FakeSessionOptions)
        monkeypatch.setattr(openvino, "find_openvino_ep_device", lambda preferred_ov_device=None: gpu_ep)

        openvino.supports_openvino_gpu_gru.cache_clear()
        monkeypatch.setattr(ort, "InferenceSession", make_session())
        assert openvino.supports_openvino_gpu_gru("GPU") is True
        cfg = json.loads(captured["opts"]["load_config"])
        assert set(cfg.keys()) == {"GPU"}
        assert "CACHE_DIR" not in cfg["GPU"]
        assert captured["options"].entries["session.disable_cpu_ep_fallback"] == "1"
        target, payload = openvino.prepare_openvino_model(gpu_dev, b"raw", "rmvpe")
        assert target is gpu_dev and payload == b"raw"

        openvino.supports_openvino_gpu_gru.cache_clear()
        monkeypatch.setattr(
            ort,
            "InferenceSession",
            make_session(RuntimeError("No layout format available for grusequence")),
        )
        assert openvino.supports_openvino_gpu_gru("GPU") is False
        target_fb, payload_fb = openvino.prepare_openvino_model(gpu_dev, b"raw", "rmvpe")
        assert target_fb.is_cpu() and not target_fb.is_openvino_cpu() and payload_fb == b"raw"

        openvino.supports_openvino_gpu_gru.cache_clear()
        monkeypatch.setattr(openvino, "find_openvino_ep_device", lambda preferred_ov_device=None: None)
        assert openvino.supports_openvino_gpu_gru("GPU") is True
    finally:
        openvino.supports_openvino_gpu_gru.cache_clear()


def test_verify_device_sessions_allows_openvino_gpu_rmvpe_cpu_fallback(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vcclient.device.device_selector import _verify_device_sessions
    from vcclient.device.providers import openvino

    gpu_dev = DeviceConfig(
        id=1,
        canonical_id="openvino:gpu:0",
        provider="openvino",
        device_type="GPU",
        metadata={"ov_device": "GPU"},
    )
    ov_sess = MagicMock()
    ov_sess.get_providers.return_value = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
    cpu_pitch_sess = MagicMock()
    cpu_pitch_sess.get_providers.return_value = ["CPUExecutionProvider"]
    pipeline = SimpleNamespace(
        _boost_fused_runner=None,
        pitch_estimator_type="rmvpe",
        pitch_estimator=SimpleNamespace(onnx_session=cpu_pitch_sess),
        get_onnx_sessions=lambda: [ov_sess, cpu_pitch_sess],
    )

    monkeypatch.setattr(openvino, "supports_openvino_gpu_gru", lambda _ov_dev: False)
    _verify_device_sessions(pipeline, gpu_dev)  # type: ignore[arg-type]
    ov_sess.disable_fallback.assert_called_once()
    cpu_pitch_sess.disable_fallback.assert_called_once()

    monkeypatch.setattr(openvino, "supports_openvino_gpu_gru", lambda _ov_dev: True)
    with pytest.raises(RuntimeError, match="Expected OpenVINOExecutionProvider"):
        _verify_device_sessions(pipeline, gpu_dev)  # type: ignore[arg-type]


def test_device_manager_openvino_provider_configuration(monkeypatch: pytest.MonkeyPatch):
    dev_ov = DeviceConfig(
        id=1,
        canonical_id="openvino:gpu:0",
        provider="openvino",
        device_index=0,
        device_type="GPU",
        name="[OpenVINO] Intel Arc",
        metadata={"ov_device": "GPU.0"},
    )

    # 1. When OpenVINO is available
    monkeypatch.setattr("vcclient.device.providers.openvino.is_openvino_available", lambda: True)
    providers, provider_options = dev_ov._resolve_provider()

    assert "OpenVINOExecutionProvider" in providers
    assert "CPUExecutionProvider" in providers
    assert len(provider_options) == 2
    assert provider_options[0]["device_type"] == "GPU.0"
    assert "EXECUTION_MODE_HINT" in provider_options[0]["load_config"]
    assert "cache_dir" not in provider_options[0]  # EP 1.9 reads CACHE_DIR from load_config.

    # 2. When OpenVINO is unavailable, fallback safely to CPU (even if DirectML is present)
    monkeypatch.setattr("vcclient.device.providers.openvino.is_openvino_available", lambda: False)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    providers_fallback, _ = dev_ov._resolve_provider()
    assert "OpenVINOExecutionProvider" not in providers_fallback
    assert "DmlExecutionProvider" not in providers_fallback
    assert "CPUExecutionProvider" in providers_fallback


def test_device_manager_find_openvino_ep_device_prioritizes_gpu(monkeypatch: pytest.MonkeyPatch):
    @dataclass
    class DummyDevice:
        type: str

    @dataclass
    class DummyEPDevice:
        ep_name: str
        device: DummyDevice
        ep_metadata: dict[str, Any]

    npu_dev = DummyEPDevice(
        ep_name="OpenVINOExecutionProvider", device=DummyDevice(type="NPU"), ep_metadata={"ov_device": "NPU"}
    )
    gpu_dev = DummyEPDevice(
        ep_name="OpenVINOExecutionProvider", device=DummyDevice(type="GPU"), ep_metadata={"ov_device": "GPU"}
    )
    cpu_dev = DummyEPDevice(
        ep_name="OpenVINOExecutionProvider", device=DummyDevice(type="CPU"), ep_metadata={"ov_device": "CPU"}
    )

    # Even if NPU is first in list (as on Lunar Lake), GPU must be selected
    monkeypatch.setattr(ort, "get_ep_devices", lambda: [npu_dev, gpu_dev, cpu_dev])
    selected = find_openvino_ep_device(preferred_type="GPU")
    assert selected is gpu_dev


def test_device_config_configure_session_options():
    dev_ov = DeviceConfig(
        id=1,
        canonical_id="openvino:gpu:0",
        provider="openvino",
        device_index=0,
        device_type="GPU",
        name="[OpenVINO] Intel Arc",
        metadata={"ov_device": "GPU.0"},
    )
    so = dev_ov._configure_session_options()
    assert so.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    # CPU or CUDA EP should not force ORT_DISABLE_ALL
    dev_cpu = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")
    so2 = dev_cpu._configure_session_options()
    assert so2.graph_optimization_level != ort.GraphOptimizationLevel.ORT_DISABLE_ALL


def test_device_catalog_openvino_device(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(dm_module, "_device_catalog", list(dm_module._device_catalog))
    monkeypatch.setattr(dm_module, "is_tensorrt_rtx_available", lambda: False)
    monkeypatch.setattr(dm_module, "is_cuda_available", lambda: False)
    monkeypatch.setattr(dm_module, "is_webgpu_available", lambda: False, raising=False)
    monkeypatch.setattr(dm_module.providers.directml, "detect_windows_gpus", lambda: [])
    monkeypatch.setattr(dm_module, "is_mlx_available", lambda: False, raising=False)

    # When OpenVINO is available
    mock_ov = [
        DeviceConfig(
            id=1,
            canonical_id="openvino:gpu:0",
            provider="openvino",
            device_index=0,
            device_type="GPU",
            name="[OpenVINO] Intel Arc",
            metadata={"ov_device": "GPU.0"},
        )
    ]
    monkeypatch.setattr(dm_module, "is_openvino_available", lambda: True)
    monkeypatch.setattr(dm_module.providers.openvino, "is_openvino_available", lambda: True)
    monkeypatch.setattr(dm_module.providers.openvino, "detect_openvino_devices", lambda: mock_ov)
    catalog = reload_device_catalog()
    canonical_ids = [d.canonical_id for d in catalog]
    assert "openvino:gpu:0" in canonical_ids
    openvino_dev = next(d for d in catalog if d.canonical_id == "openvino:gpu:0")
    assert openvino_dev.name.startswith("[OpenVINO]")

    # When OpenVINO is unavailable
    monkeypatch.setattr(dm_module, "is_openvino_available", lambda: False)
    monkeypatch.setattr(dm_module.providers.openvino, "is_openvino_available", lambda: False)
    catalog_no_ov = reload_device_catalog()
    canonical_ids_no_ov = [d.canonical_id for d in catalog_no_ov]
    assert "openvino:gpu:0" not in canonical_ids_no_ov


def test_device_config_create_session_avoids_provider_argument_collision(monkeypatch: pytest.MonkeyPatch):
    # Minimal dummy ONNX model bytes
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
    graph = helper.make_graph([node], "test", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    model_bytes = model.SerializeToString()

    dev_cpu = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")

    # Create session directly via DeviceConfig.create_session
    sess, providers, _ = dev_cpu.create_session(model_bytes)
    assert sess is not None
    assert "CPUExecutionProvider" in sess.get_providers()

    captured_kwargs: dict[str, Any] = {}

    class DummySession:
        def __init__(self, *args, **kwargs):
            captured_kwargs["args"] = args
            captured_kwargs["kwargs"] = kwargs

        def get_providers(self):
            return ["OpenVINOExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", DummySession)

    dev_ov = DeviceConfig(
        id=1,
        canonical_id="openvino:gpu:0",
        provider="openvino",
        device_index=0,
        device_type="GPU",
        name="[OpenVINO] Intel Arc",
        metadata={"ov_device": "GPU.0"},
    )
    monkeypatch.setattr("vcclient.device.providers.openvino.is_openvino_available", lambda: True)

    # 1. When so has providers (mocking add_provider_for_devices having run)
    monkeypatch.setattr(ort.SessionOptions, "has_providers", lambda self: True)
    session, _, _ = dev_ov.create_session(model_bytes)
    assert isinstance(session, DummySession)
    assert "providers" not in captured_kwargs["kwargs"]
    assert "provider_options" not in captured_kwargs["kwargs"]
    assert "sess_options" in captured_kwargs["kwargs"]

    # 2. When so does NOT have providers (standard CPU/CUDA EP path)
    monkeypatch.setattr(ort.SessionOptions, "has_providers", lambda self: False)
    session2, _, _ = dev_cpu.create_session(model_bytes)
    assert isinstance(session2, DummySession)
    assert captured_kwargs["kwargs"]["providers"] == ["CPUExecutionProvider"]
    assert "sess_options" in captured_kwargs["kwargs"]


def test_device_config_create_session_cpu_and_openvino_patching(monkeypatch):
    # Minimal ONNX model with a 3D linear Resize (simulating SineGen)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 10])
    scales = helper.make_tensor("scales", TensorProto.FLOAT, [3], [1.0, 1.0, 2.0])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 20])
    resize_node = helper.make_node(
        "Resize",
        inputs=["x", "", "scales"],
        outputs=["y"],
        mode="linear",
        coordinate_transformation_mode="align_corners",
    )
    graph = helper.make_graph([resize_node], "test_graph", [x], [y], [scales])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    model_bytes = model.SerializeToString()

    # 1. CPU execution: patch_type="rvc" does NOT patch if OpenVINO is not in providers
    dev_cpu = DeviceConfig(id=0, canonical_id="cpu", provider="cpu", device_type="CPU", name="CPU")
    session, providers, provider_opts = dev_cpu.create_session(model_bytes, patch_type="rvc")
    assert "CPUExecutionProvider" in session.get_providers()
    assert providers == ["CPUExecutionProvider"]

    # 2. OpenVINO execution: patch_type="rvc" applies SineGen patch
    received_payload: list[bytes] = []

    class DummySession:
        def get_providers(self):
            return ["OpenVINOExecutionProvider", "CPUExecutionProvider"]

    def mock_inference_session(payload, **kwargs):
        received_payload.append(payload if isinstance(payload, bytes) else str(payload).encode())
        return DummySession()

    monkeypatch.setattr(ort, "InferenceSession", mock_inference_session)
    monkeypatch.setattr("vcclient.device.providers.openvino.is_openvino_available", lambda: True)
    dev_ov = DeviceConfig(
        id=1,
        canonical_id="openvino:gpu:0",
        provider="openvino",
        device_index=0,
        device_type="GPU",
        name="[OpenVINO] Intel Arc",
        metadata={"ov_device": "GPU.0"},
    )

    session_ov, ov_providers, _ = dev_ov.create_session(model_bytes, patch_type="rvc")
    assert isinstance(session_ov, DummySession)
    assert ov_providers[0] == "OpenVINOExecutionProvider"
    assert len(received_payload) == 1
    assert received_payload[0] != model_bytes  # Patched!

    # Verify patched graph contains Unsqueeze & Squeeze
    patched_model = onnx.load_model_from_string(received_payload[0])
    op_types = [node.op_type for node in patched_model.graph.node]
    assert "Unsqueeze" in op_types
    assert "Squeeze" in op_types


@pytest.mark.parametrize(
    ("device_type", "device_index", "ov_device"),
    [
        ("GPU", 0, "GPU.0"),
        ("GPU", 1, "GPU.1"),
        ("NPU", 0, "NPU"),
    ],
)
def test_openvino_device_selection_and_load_config(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    device_index: int,
    ov_device: str,
):
    import json
    from types import SimpleNamespace

    from vcclient.device.providers.openvino import (
        configure_openvino_session_options,
        resolve_openvino_device_provider,
    )

    gpu0_ep = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider",
        device=SimpleNamespace(type="GPU"),
        ep_metadata={"ov_device": "GPU.0"},
    )
    gpu1_ep = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider",
        device=SimpleNamespace(type="GPU"),
        ep_metadata={"ov_device": "GPU.1"},
    )
    npu_ep = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider",
        device=SimpleNamespace(type="NPU"),
        ep_metadata={"ov_device": "NPU"},
    )
    cpu_ep = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider",
        device=SimpleNamespace(type="CPU"),
        ep_metadata={"ov_device": "CPU"},
    )
    ep_by_name = {"GPU.0": gpu0_ep, "GPU.1": gpu1_ep, "NPU": npu_ep}
    monkeypatch.setattr(ort, "get_ep_devices", lambda: [gpu0_ep, gpu1_ep, npu_ep, cpu_ep])

    # Exact type match without ov_device must also select NPU rather than breaking on first GPU
    assert find_openvino_ep_device(preferred_type="NPU") is npu_ep
    # Non-existent ov_device must return None instead of silently falling back to another device
    assert find_openvino_ep_device(preferred_ov_device="GPU.99") is None

    dev = DeviceConfig(
        id=1 + device_index,
        canonical_id=f"openvino:{device_type.lower()}:{device_index}",
        provider="openvino",
        device_index=device_index,
        device_type=device_type,  # type: ignore[arg-type]
        name=f"[OpenVINO] {ov_device}",
        metadata={"ov_device": ov_device},
    )

    # 1. Provider options path
    _, opts_list = resolve_openvino_device_provider(dev)
    assert opts_list[0]["device_type"] == ov_device
    load_cfg = json.loads(opts_list[0]["load_config"])
    assert set(load_cfg.keys()) == {ov_device}
    assert load_cfg[ov_device]["EXECUTION_MODE_HINT"] == "ACCURACY"
    assert load_cfg[ov_device]["CACHE_DIR"] == str(OpenVinoCacheDir.resolve())

    # 2. SessionOptions.add_provider_for_devices path binds the exact EP device and uses its ov_device key
    captured: dict[str, Any] = {}
    so = SimpleNamespace(
        graph_optimization_level=None,
        add_provider_for_devices=lambda devs, opts: captured.update({"devs": devs, "opts": opts}),
    )
    configure_openvino_session_options(so, device=dev)  # type: ignore[arg-type]
    assert captured["devs"] == [ep_by_name[ov_device]]
    so_load_cfg = json.loads(captured["opts"]["load_config"])
    assert set(so_load_cfg.keys()) == {ov_device}
    assert so_load_cfg[ov_device]["EXECUTION_MODE_HINT"] == "ACCURACY"
    assert so_load_cfg[ov_device]["CACHE_DIR"] == str(OpenVinoCacheDir.resolve())


def test_openvino_cpu_is_manual_and_distinct_from_cpu_ep(monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vcclient.device.device_selector import _initial_device_candidates
    from vcclient.device.providers import openvino, openvino_cpu

    ep = SimpleNamespace(
        ep_name="OpenVINOExecutionProvider",
        device=SimpleNamespace(type="CPU"),
        ep_metadata={"ov_device": "CPU", "FULL_DEVICE_NAME": "Intel CPU"},
    )
    monkeypatch.setattr(ort, "get_ep_devices", lambda: [ep])
    monkeypatch.setattr(openvino_cpu, "supports_int8_qdq", lambda: True)
    (dev,) = openvino.detect_openvino_devices()
    assert dev.name == "[OpenVINO] CPU (QDQ) Intel CPU"
    assert dev.is_cpu() and dev.is_openvino_cpu()
    assert dev.canonical_id == "openvino:cpu:0"
    assert not _initial_device_candidates([dev])
    monkeypatch.setattr(openvino_cpu, "supports_int8_qdq", lambda: False)
    assert openvino.detect_openvino_devices()[0].name == "[OpenVINO] CPU Intel CPU"
    providers, options = dev._resolve_provider()
    assert providers == ["OpenVINOExecutionProvider"]
    config = json.loads(options[0]["load_config"])["CPU"]
    assert config["NUM_STREAMS"] == "1" and config["PERFORMANCE_HINT"] == "LATENCY"
    so = MagicMock()
    dev._configure_session_options(so, providers_list=providers)
    so.add_provider_for_devices.assert_called_once_with(
        [ep], {k: v for k, v in options[0].items() if k != "device_type"}
    )
    so.add_session_config_entry.assert_called_once_with("session.disable_cpu_ep_fallback", "1")


def test_openvino_cpu_qdq_requires_matching_model_and_reuses_cache(tmp_path, monkeypatch):
    import hashlib

    from vcclient.device.providers import openvino_cpu as ov

    monkeypatch.setattr(ov, "OpenVinoCacheDir", tmp_path)
    inp = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 2])
    out = helper.make_tensor_value_info("unit12", TensorProto.FLOAT, [1, 2])
    weight = helper.make_tensor("w", TensorProto.FLOAT, [2, 2], [1, 0, 0, 1])
    node = helper.make_node("MatMul", ["audio", "w"], ["unit12"], name="/hubert/encoder/layers.0/test")
    model = helper.make_model(
        helper.make_graph([node], "test", [inp], [out], [weight]), opset_imports=[helper.make_opsetid("", 17)]
    )
    src = tmp_path / "embedder.onnx"
    onnx.save(model, src)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    monkeypatch.setattr(ov, "BOUNDS", {digest: [(-1.0, 1.0, -1.0, 1.0)]})
    monkeypatch.setattr(ov, "supports_int8_qdq", lambda: True)
    cached = ov.prepare_module(src, "embedder", output="unit12")
    graph = onnx.load(cached).graph
    assert sum(n.op_type == "QuantizeLinear" for n in graph.node) == 2
    assert {TensorProto.INT8, TensorProto.UINT8} <= {t.data_type for t in graph.initializer}
    assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
    monkeypatch.setattr(ov, "_quantize", lambda *_: pytest.fail("repeated quantization"))
    assert ov.prepare_module(src, "embedder", output="unit12") == cached
    monkeypatch.setattr(ov, "supports_int8_qdq", lambda: False)
    fp32_cached = ov.prepare_module(src, "embedder", output="unit12")
    assert fp32_cached != cached
    assert not any(n.op_type == "QuantizeLinear" for n in onnx.load(fp32_cached).graph.node)
    model.doc_string = "changed"
    onnx.save(model, src)
    other = ov.prepare_module(src, "embedder", output="unit12")
    assert other != cached
    assert not any(n.op_type == "QuantizeLinear" for n in onnx.load(other).graph.node)


def test_openvino_cpu_supports_int8_qdq_probe(monkeypatch):
    import json
    from types import SimpleNamespace

    from vcclient.device.providers import openvino_cpu as ov

    cpu_ep = SimpleNamespace(ep_name="OpenVINOExecutionProvider", device=SimpleNamespace(type="CPU"))
    captured: dict[str, Any] = {}

    class FakeSessionOptions:
        def __init__(self):
            self.graph_optimization_level = None
            self.intra_op_num_threads = 0
            self.log_severity_level = 0
            self.entries: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str):
            self.entries[key] = value

        def add_provider_for_devices(self, devs, opts):
            captured["devs"] = devs
            captured["opts"] = opts

    def make_session(value: float | Exception):
        class FakeSession:
            def __init__(self, payload, sess_options):
                if isinstance(value, Exception):
                    raise value
                captured["options"] = sess_options

            def run(self, outputs, feeds):
                return [np.array([[value]], dtype=np.float32)]

        return FakeSession

    try:
        monkeypatch.setattr(ort, "SessionOptions", FakeSessionOptions)
        monkeypatch.setattr(ov, "find_openvino_ep_device", lambda preferred_ov_device=None: cpu_ep)

        ov.supports_int8_qdq.cache_clear()
        monkeypatch.setattr(ort, "InferenceSession", make_session(64770.0))
        assert ov.supports_int8_qdq() is True
        cfg = json.loads(captured["opts"]["load_config"])
        assert set(cfg.keys()) == {"CPU"}
        assert "CACHE_DIR" not in cfg["CPU"]
        assert captured["options"].entries["session.disable_cpu_ep_fallback"] == "1"

        ov.supports_int8_qdq.cache_clear()
        monkeypatch.setattr(ort, "InferenceSession", make_session(32767.0))
        assert ov.supports_int8_qdq() is False

        ov.supports_int8_qdq.cache_clear()
        monkeypatch.setattr(ov, "find_openvino_ep_device", lambda preferred_ov_device=None: None)
        assert ov.supports_int8_qdq() is False

        ov.supports_int8_qdq.cache_clear()
        monkeypatch.setattr(ov, "find_openvino_ep_device", lambda preferred_ov_device=None: cpu_ep)
        monkeypatch.setattr(ort, "InferenceSession", make_session(RuntimeError("boom")))
        assert ov.supports_int8_qdq() is False
    finally:
        ov.supports_int8_qdq.cache_clear()


def test_openvino_cpu_conv_per_channel_bias(monkeypatch):
    from vcclient.device.providers import openvino_cpu as ov

    inp = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, 2])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 2, 2])
    weights = helper.make_tensor("weights", TensorProto.FLOAT, [2, 1, 1], [1, -2])
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [2], [0.5, -0.5])
    conv = helper.make_node("Conv", ["audio", "weights", "bias"], ["out"], name="/model/net/encoder_layers.0/Conv")
    model = helper.make_model(
        helper.make_graph([conv], "test", [inp], [out], [weights, bias]), opset_imports=[helper.make_opsetid("", 17)]
    )
    monkeypatch.setattr(ov, "BOUNDS", {"test": [(-1.0, 1.0, -2.5, 2.5)]})
    ov._quantize(model, "fcpe", "test")
    onnx.checker.check_model(model)
    params = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
    np.testing.assert_allclose(params["weights_scale"], [1 / 127, 2 / 127])
    np.testing.assert_allclose(params["bias_scale"], params["weights_scale"] * (2 / 255))
    assert params["bias_quantized"].dtype == np.int32
    np.testing.assert_allclose(params["bias_quantized"] * params["bias_scale"], [0.5, -0.5], atol=1e-4)


def test_patch_astraf0_model_for_openvino_promotes_1d_grouped_conv_transpose():
    rng = np.random.default_rng(0)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 32])
    w = helper.make_tensor("w", TensorProto.FLOAT, [4, 1, 4], rng.standard_normal((4, 1, 4), dtype=np.float32))
    b = helper.make_tensor("b", TensorProto.FLOAT, [4], rng.standard_normal((4,), dtype=np.float32))
    ct = helper.make_node(
        "ConvTranspose",
        ["x", "w", "b"],
        ["y"],
        name="/network/up/ConvTranspose",
        kernel_shape=[4],
        strides=[4],
        pads=[0, 0],
        group=4,
    )
    model = helper.make_model(
        helper.make_graph([ct], "astra_ct", [x], [y], [w, b]),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    orig_bytes = model.SerializeToString()

    patched_bytes = patch_astraf0_model_for_openvino(orig_bytes)
    assert patched_bytes != orig_bytes
    patched = onnx.load_model_from_string(patched_bytes)
    onnx.checker.check_model(patched)
    ct_node = next(n for n in patched.graph.node if n.op_type == "ConvTranspose")
    init_map = {t.name: t for t in patched.graph.initializer}
    assert len(init_map[ct_node.input[1]].dims) == 4
    assert [n.op_type for n in patched.graph.node] == ["Unsqueeze", "ConvTranspose", "Squeeze"]

    sample = rng.standard_normal((1, 4, 8), dtype=np.float32)
    ref = ort.InferenceSession(orig_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": sample})[0]
    actual = ort.InferenceSession(patched_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": sample})[0]
    np.testing.assert_allclose(actual, ref, atol=1e-6)

    # prepare_openvino_model routes astraf0 through the patch on GPU
    prepare = dm_module.providers.openvino.prepare_openvino_model
    gpu = DeviceConfig(id=1, canonical_id="openvino:gpu:0", provider="openvino", device_type="GPU")
    assert prepare(gpu, orig_bytes, "astraf0")[1] == patched_bytes

    # Model with no 1D ConvTranspose is returned unchanged
    assert patch_astraf0_model_for_openvino(patched_bytes) == patched_bytes


def test_openvino_cpu_prepare_module_astraf0_rewrites_folds_and_caches(tmp_path, monkeypatch):
    from vcclient.device.providers import openvino_cpu as ov

    monkeypatch.setattr(ov, "OpenVinoCacheDir", tmp_path)
    rng = np.random.default_rng(7)
    n_fft = 16
    hop = 4
    n_freq = n_fft // 2 + 1
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    w_ct = rng.standard_normal((4, 1, 4), dtype=np.float32)
    b_ct = np.zeros((4,), dtype=np.float32)

    nodes = [
        helper.make_node("Shape", ["waveform"], ["w_shape"], name="/mel/Shape"),
        helper.make_node("Gather", ["w_shape", "idx1"], ["w_len"], axis=0, name="/mel/Gather"),
        helper.make_node("STFT", ["waveform", "hop_t", "win_t", "nfft_t"], ["spec"], onesided=1, name="/mel/STFT"),
        helper.make_node("Slice", ["spec", "s0", "s1", "ax3"], ["real_4d"], name="/mel/Slice"),
        helper.make_node("Reshape", ["real_4d", "sh_ct"], ["ct_in"], name="/network/Reshape"),
        helper.make_node(
            "ConvTranspose",
            ["ct_in", "w_ct", "b_ct"],
            ["ct_out"],
            name="/network/up/ConvTranspose",
            kernel_shape=[4],
            strides=[4],
            pads=[0, 0],
            group=4,
        ),
        helper.make_node("ReduceMean", ["ct_out", "ax1"], ["f0_hz"], keepdims=0, name="/out/ReduceMean"),
    ]
    # Keep w_len reachable from output by adding a zero-scaled scalar? Simpler: check dynamic Shape fold on wave
    # via STFT + ConvTranspose + ReduceMean, and also check Shape node count drops when samples is fixed.
    inits = [
        onnx.numpy_helper.from_array(np.array(1, dtype=np.int64), "idx1"),
        onnx.numpy_helper.from_array(np.array(hop, dtype=np.int64), "hop_t"),
        onnx.numpy_helper.from_array(window, "win_t"),
        onnx.numpy_helper.from_array(np.array(n_fft, dtype=np.int64), "nfft_t"),
        onnx.numpy_helper.from_array(np.array([0], dtype=np.int64), "s0"),
        onnx.numpy_helper.from_array(np.array([1], dtype=np.int64), "s1"),
        onnx.numpy_helper.from_array(np.array([3], dtype=np.int64), "ax3"),
        onnx.numpy_helper.from_array(np.array([1, 4, -1], dtype=np.int64), "sh_ct"),
        onnx.numpy_helper.from_array(w_ct, "w_ct"),
        onnx.numpy_helper.from_array(b_ct, "b_ct"),
        onnx.numpy_helper.from_array(np.array([1], dtype=np.int64), "ax1"),
    ]
    graph = helper.make_graph(
        nodes,
        "astra_cpu_test",
        [helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, "samples"])],
        [helper.make_tensor_value_info("f0_hz", TensorProto.FLOAT, [1, "frames"])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    # Use a real shape-dependent node path: feed w_len into Add(0 * float(w_len)) so static fold eliminates Shape.
    model.graph.node.extend(
        [
            helper.make_node("Cast", ["w_len"], ["w_len_f"], to=TensorProto.FLOAT, name="/mel/CastLen"),
            helper.make_node("Mul", ["w_len_f", "zero_f"], ["w_zero"], name="/mel/MulZero"),
            helper.make_node("Add", ["f0_hz_raw", "w_zero"], ["f0_hz"], name="/out/AddZero"),
        ]
    )
    model.graph.initializer.append(onnx.numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero_f"))
    rm_node = next(n for n in model.graph.node if n.op_type == "ReduceMean")
    rm_node.output[0] = "f0_hz_raw"
    # Ensure sh_ct is valid for [1, T, n_freq, 1] with T=157, n_freq=9 -> 157*9=1413 not div by 4; slice [0:4] on axis 2
    model.graph.initializer.extend(
        [
            onnx.numpy_helper.from_array(np.array([0], dtype=np.int64), "s2_0"),
            onnx.numpy_helper.from_array(np.array([4], dtype=np.int64), "s2_4"),
            onnx.numpy_helper.from_array(np.array([2], dtype=np.int64), "ax2"),
        ]
    )
    sl_node = next(n for n in model.graph.node if n.name == "/mel/Slice")
    sl_node.output[0] = "real_4d_all"
    idx_rs = next(i for i, n in enumerate(model.graph.node) if n.name == "/network/Reshape")
    model.graph.node.insert(
        idx_rs,
        helper.make_node("Slice", ["real_4d_all", "s2_0", "s2_4", "ax2"], ["real_4d_4"], name="/mel/SliceFreq"),
    )
    model.graph.node[idx_rs + 1].input[0] = "real_4d_4"
    # Transpose [1, T, 4, 1] -> [1, 4, T, 1] before Reshape [1, 4, -1]
    model.graph.node.insert(
        idx_rs + 1,
        helper.make_node("Transpose", ["real_4d_4"], ["real_4d_t"], perm=[0, 2, 1, 3], name="/mel/Transpose"),
    )
    model.graph.node[idx_rs + 2].input[0] = "real_4d_t"

    src = tmp_path / "astraf0.onnx"
    onnx.checker.check_model(model)
    onnx.save(model, src)

    samples = 640
    assert n_freq == 9
    cached = ov.prepare_module(src, "astraf0", samples=samples)
    cached_model = onnx.load(cached)
    onnx.checker.check_model(cached_model)
    assert not any(n.op_type == "STFT" for n in cached_model.graph.node)
    assert not any(n.op_type == "Shape" for n in cached_model.graph.node)
    ct_node = next(n for n in cached_model.graph.node if n.op_type == "ConvTranspose")
    init_map = {t.name: t for t in cached_model.graph.initializer}
    assert len(init_map[ct_node.input[1]].dims) == 4
    assert not any(n.op_type == "QuantizeLinear" for n in cached_model.graph.node)

    # Cache hit skips rebuild
    monkeypatch.setattr(ov, "rewrite_stft_nodes_to_conv1d", lambda *_: pytest.fail("unexpected rebuild"))
    assert ov.prepare_module(src, "astraf0", samples=samples) == cached

    # Output parity against original ONNX
    wav = rng.standard_normal((1, samples), dtype=np.float32) * 0.1
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"waveform": wav})[0]
    actual = ort.InferenceSession(str(cached), providers=["CPUExecutionProvider"]).run(None, {"waveform": wav})[0]
    np.testing.assert_allclose(actual, ref, atol=1e-5)


def test_openvino_patches_apply_to_exporter_optimized_astraf0(
    tmp_path,
    monkeypatch,
    synthetic_astraf0_export_suite: SyntheticAstraF0ExportSuite,
):
    from vcclient.device.providers import openvino_cpu as ov

    assert "torch" not in sys.modules
    monkeypatch.setattr(ov, "OpenVinoCacheDir", tmp_path / "ov_cache")

    out_path = synthetic_astraf0_export_suite.onnx_path
    orig_bytes = out_path.read_bytes()
    samples = 1920
    wav = np.random.default_rng(3).standard_normal((1, samples), dtype=np.float32) * 0.2
    ref = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"]).run(None, {"waveform": wav})[0]

    # GPU Standard patch promotes /network/up/ConvTranspose to 4D weights
    patched_bytes = patch_astraf0_model_for_openvino(out_path)
    assert patched_bytes != orig_bytes
    patched_model = onnx.load_model_from_string(patched_bytes)
    init_gpu = {t.name: t for t in patched_model.graph.initializer}
    ct_gpu = next(n for n in patched_model.graph.node if n.name == "/network/up/ConvTranspose")
    assert len(init_gpu[ct_gpu.input[1]].dims) == 4
    actual_gpu = ort.InferenceSession(patched_bytes, providers=["CPUExecutionProvider"]).run(None, {"waveform": wav})[0]
    np.testing.assert_allclose(actual_gpu, ref, atol=1e-4)

    # OpenVINO CPU prep rewrites STFT to Conv1D, promotes ConvTranspose to 4D, and folds Shape ops
    cpu_path = ov.prepare_module(out_path, "astraf0", samples=samples)
    cpu_model = onnx.load(str(cpu_path))
    onnx.checker.check_model(cpu_model)
    assert not any(n.op_type == "STFT" for n in cpu_model.graph.node)
    assert not any(n.op_type == "Shape" for n in cpu_model.graph.node)
    init_cpu = {t.name: t for t in cpu_model.graph.initializer}
    ct_cpu = next(n for n in cpu_model.graph.node if n.op_type == "ConvTranspose")
    assert len(init_cpu[ct_cpu.input[1]].dims) == 4
    actual_cpu = ort.InferenceSession(str(cpu_path), providers=["CPUExecutionProvider"]).run(None, {"waveform": wav})[0]
    np.testing.assert_allclose(actual_cpu, ref, rtol=1e-5, atol=1e-4)
